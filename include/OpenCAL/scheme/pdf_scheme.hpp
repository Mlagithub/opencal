#pragma once
// ============================================================================
//  pdf_scheme.hpp — the PDF representation scheme (stages + pull engine)
// ============================================================================
//
//  One header per representation, mirroring moment_scheme.hpp:
//
//    PdfScheme        — assembly-level IStepScheme: the six logical stages,
//                       phase-registered sweeps, halo hooks and the stability
//                       commit check.
//    PullEngine<L>    — the per-distribution pull engine that the Update stage
//                       runs: fused collide-and-stream on a node batch.
//
//  A driver only ever sees PdfScheme through IStepScheme; the pull engine is
//  an implementation detail of the distribution update.

#include <OpenCAL/backend/executor.hpp>
#include <OpenCAL/core/enums.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/domain/force_field.hpp>
#include <OpenCAL/dynamics/channel.hpp>
#include <OpenCAL/dynamics/pdf_collision_operator.hpp>
#include <OpenCAL/dynamics/relaxation/relaxation_kernel.hpp>
#include <OpenCAL/interfaces/IPdfEngine.hpp>
#include <OpenCAL/interfaces/IStepScheme.hpp>
#include <OpenCAL/interfaces/IStabilitySweep.hpp>
#include <OpenCAL/interfaces/ISweep.hpp>
#include <OpenCAL/interfaces/ISweepHost.hpp>
#include <OpenCAL/pipeline/performance_timer.hpp>
#include <OpenCAL/pipeline/time_step_manager.hpp>
#include <OpenCAL/representation/pdf/view.hpp>

#include <configweave/config.h>

#ifdef OPENCAL_ENABLE_CUDA
#include <OpenCAL/backend/gpu_dynamics.hpp>
#endif

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace opencal::scheme {

class IPdfScheme : public core::IPdfEngine {
public:
    ~IPdfScheme() override = default;

    /// Apply physics parameters once after construction.
    virtual void configure(const cfg::View& /*cfg*/) {}

    /// Constant body force for diagnostics and GPU parameter upload.
    virtual core::Vector<core::real_t, 3> body_force() const { return {}; }

    /// Force field written by multiphase/thermal sources and read per node.
    virtual void set_force_field(const domain::ForceView* /*field*/) {}

    /// Per-node coupling data referenced through ChannelStorage handles.
    virtual void set_channels(const dynamics::ChannelStorage* /*channels*/) {}

    /// Handle of the macroscopic view a scalar collision advects with.
    virtual void set_advection_macro_handle(int /*handle*/) {}

    /// Mobility of a scalar source term (phase-field Cahn-Hilliard).
    virtual void set_source_mobility(core::real_t /*mobility*/) {}

    /// Node-local execution policy used by the collision batch.
    virtual void set_backend(BackendKind /*kind*/) {}

    /// 标志场：碰撞拉取要用它区分“可用邻居”和“物理面包络”。包络格点没有
    /// 发送方，读它等于读一块没人更新的内存，必须按壁面闭合处理。
    virtual void set_flag_field(const domain::FlagField* /*flags*/) {}
};

/**
 * @brief Distribution (PDF) update expressed as a logical stage schedule.
 *
 * This is the scheme a `pipeline::Driver` executes for the PDF representation.
 * It owns the phase-registered sweeps, the force fields cleared at step entry,
 * the halo hooks and the stability commit check.  It knows nothing about
 * observers, the run loop or a time-step budget: those belong to the driver.
 */
class PdfScheme : public IPdfScheme, public ISweepHost {
public:
    /// A sweep paired with an optional label, pre-resolved perf index and the
    /// stability interface resolved once at registration.
    struct LabeledSweep {
        std::shared_ptr<core::ISweep> sweep;
        std::string label;
        size_t perf_id = pipeline::PerformanceRegistry::kNoSweep;
        /// Cached IStabilitySweep view (null when the sweep has no mask), so
        /// the stability check does not downcast every step.
        core::IStabilitySweep* stability = nullptr;
    };

    explicit PdfScheme(pipeline::PerformanceRegistry& perf)
        : perf_registry_(perf) {}

    /// Override the logical stage order.  The default is the distribution
    /// order: pre-collision, halo, boundaries, fused update, post-collision,
    /// swap.
    void set_schedule(core::StepSchedule schedule) {
        schedule_ = std::move(schedule);
    }
    const core::StepSchedule& schedule() const override { return schedule_; }

    void execute(StepStage stage,
                 core::span<const core::Index> nodes,
                 int parity) override;

    bool step_completed() const override { return last_step_committed_; }
    core::Index step_index() const override { return time_step_.step(); }
    int current_parity() const override { return time_step_.parity(); }
    void set_clock(core::Index step, int parity) override {
        time_step_.set_step(step, parity);
    }
    void sync_host_state() override;
    std::uint64_t last_error_mask() const override { return last_error_mask_; }

    // =========================================================================
    // Registration — one entry point, phase-mapped
    // =========================================================================

    /// Map a representation-neutral phase onto the PDF bucket that runs it.
    /// Returns false for an unsupported phase or a null sweep.
    bool add_sweep(SweepPhase phase,
                   std::shared_ptr<core::ISweep> sweep,
                   std::string label = "") override {
        if (!sweep)
            return false;

        std::vector<LabeledSweep>* bucket = nullptr;
        switch (phase) {
        case SweepPhase::PreCollision:
            bucket = &pre_collision_sweeps_;
            break;
        case SweepPhase::Boundary:
            bucket = &boundary_sweeps_;
            break;
        case SweepPhase::InnerCollision:
            bucket = &inner_collision_sweeps_;
            break;
        case SweepPhase::OuterCollision:
            bucket = &outer_collision_sweeps_;
            break;
        case SweepPhase::PostCollision:
            bucket = &post_collision_sweeps_;
            break;
        default:
            return false;
        }

        size_t pid = perf_registry_.ensure_sweep(label);
        auto* stability = dynamic_cast<core::IStabilitySweep*>(sweep.get());
        bucket->push_back(
            {std::move(sweep), std::move(label), pid, stability});
        return true;
    }

    /// Register a per-component ForceView for automatic clearing each step.
    void add_force_field(domain::ForceView force_field) {
        force_fields_.push_back(force_field);
    }

    // =========================================================================
    // Halo exchange / crash / rollback callbacks
    // =========================================================================

    void set_halo_exchange(std::function<void(int)> begin_fn,
                           std::function<void()> end_fn) {
        halo_begin_ = std::move(begin_fn);
        halo_end_ = std::move(end_fn);
    }

    void set_crash_handler(std::function<void(uint64_t)> dump_fn) {
        crash_handler_ = std::move(dump_fn);
    }

    void set_rollback_handler(std::function<void()> rollback_fn) {
        rollback_handler_ = std::move(rollback_fn);
    }

    /// Set the interval (in steps) for cross-rank stability Allreduce.
    /// 1 = every step, 0 or negative = disabled.
    void set_stability_check_interval(core::Index interval) {
        stability_check_interval_ = interval;
    }

    /// Enable / disable MPI cross-rank stability reduction.
    void set_mpi_enabled(bool enabled) { mpi_enabled_ = enabled; }

    pipeline::PerformanceRegistry& perf_registry() { return perf_registry_; }
    const pipeline::PerformanceRegistry& perf_registry() const {
        return perf_registry_;
    }

private:
    void run_sweeps(const std::vector<LabeledSweep>& sweeps,
                    SweepPhase phase,
                    int parity,
                    core::Index step);

    /// Aggregates the per-sweep error masks (with the configured MPI
    /// reduction) and runs the crash/rollback handlers when one is set.
    bool stability_ok();

    std::vector<LabeledSweep> pre_collision_sweeps_;
    std::vector<LabeledSweep> boundary_sweeps_;
    std::vector<LabeledSweep> inner_collision_sweeps_;
    std::vector<LabeledSweep> outer_collision_sweeps_;
    std::vector<LabeledSweep> post_collision_sweeps_;

    std::vector<domain::ForceView> force_fields_;

    pipeline::PerformanceRegistry& perf_registry_;

    pipeline::TimeStepManager time_step_;

    core::StepSchedule schedule_{
        StepStage::Reconstruct,
        StepStage::ExchangeHalo,
        StepStage::ApplyBoundary,
        StepStage::Update,
        StepStage::EvaluateMoments,
        StepStage::Swap};

    std::function<void(int)> halo_begin_;
    std::function<void()> halo_end_;
    std::function<void(uint64_t)> crash_handler_;
    std::function<void()> rollback_handler_;

    core::Index stability_check_interval_ = 1;
    core::Index steps_since_stability_check_ = 0;
    bool mpi_enabled_ = false;

    bool last_step_committed_ = true;
    std::uint64_t last_error_mask_ = 0;
};

/**
 * @brief Per-distribution pull engine.
 *
 * This is the object PdfScheme's Update stage runs for one distribution: it
 * fuses streaming and collision into one node batch.  It is a scheme-shaped
 * unit because the GPU backend and the cold-path configuration surface already
 * speak IStepScheme/IPdfScheme, but it is owned by PdfScheme and never drives
 * the run loop.
 */
template <typename Lattice>
class PullEngine
    : public IPdfScheme
#ifdef OPENCAL_ENABLE_CUDA
    , public backend::IDeviceSyncable
#endif
{
public:
    using collision_operator_t =
        core::ICollisionOperator<opencal::representation::pdf::PdfView<Lattice>,
                                 dynamics::PdfCollisionContext<Lattice>>;

    PullEngine(opencal::representation::pdf::PdfView<Lattice>& pdfs,
               std::unique_ptr<collision_operator_t> collision)
        : pdfs_(pdfs), collision_op_(std::move(collision)) {
        if (!collision_op_) {
            throw std::invalid_argument(
                "PullEngine: collision operator must not be null");
        }
    }

    // ── IStepScheme ─────────────────────────────────────────────────────

    const core::StepSchedule& schedule() const override {
        static const core::StepSchedule schedule{StepStage::Update};
        return schedule;
    }

    void execute(StepStage stage,
                 core::span<const core::Index> nodes,
                 int parity) override {
        if (stage != StepStage::Update) {
            throw std::invalid_argument(
                "PullEngine executes only the Update stage");
        }
        collide_and_stream_batch(nodes, parity);
    }

    bool step_completed() const override { return err_mask_ == 0; }

    // ── Fused collide-and-stream ────────────────────────────────────────

    void collide_and_stream_batch(core::span<const core::Index> indices,
                                  int current_parity) {
        dynamics::PdfCollisionContext<Lattice> context;
        context.parity = current_parity;
        context.backend = backend_;
        context.body_force = body_force();
        context.force_field = force_field_;
        context.offsets = offsets_;
        context.channels = channels_;
        context.flag_field = flag_field_;
        collision_op_->relax(pdfs_, indices, context);
        // 一个 step 会跑 inner、outer 两批；累计而不是覆盖，否则后一批会把
        // 前一批发现的失败抹掉（mask 在 Reconstruct 阶段统一清零）。
        err_mask_ |= collision_op_->last_error_mask();
    }

    void reset_error_mask() override { err_mask_ = 0; }

    void collide_one(core::Index idx, int current_parity) {
        const core::Index arr[1] = {idx};
        collide_and_stream_batch(core::span<const core::Index>(arr, 1),
                                 current_parity);
    }

    uint64_t last_error_mask() const override { return err_mask_; }

    // ── Cold-path configuration ─────────────────────────────────────────

    void configure(const cfg::View& cfg) override {
        if (auto* config =
                dynamic_cast<dynamics::IPdfCollisionConfig*>(collision_op_.get()))
            config->configure(cfg);
    }

    core::Vector<core::real_t, 3> body_force() const override {
        if (auto* config = dynamic_cast<const dynamics::IPdfCollisionConfig*>(
                collision_op_.get()))
            return config->body_force();
        return {};
    }

    void set_advection_macro_handle(int handle) override {
        if (auto* config =
                dynamic_cast<dynamics::IPdfCollisionConfig*>(collision_op_.get()))
            config->set_advection_macro_handle(handle);
    }

    void set_flag_field(const domain::FlagField* flags) override {
        flag_field_ = flags;
    }

    void set_source_mobility(core::real_t mobility) override {
        if (auto* config =
                dynamic_cast<dynamics::IPdfCollisionConfig*>(collision_op_.get()))
            config->set_source_mobility(mobility);
    }

    void set_force_field(const domain::ForceView* fv) override {
        force_field_ = fv;
    }

    void set_channels(const dynamics::ChannelStorage* channels) override {
        channels_ = channels;
    }
    const dynamics::ChannelStorage* channels() const { return channels_; }

    void set_offsets(const domain::NeighborOffsets<Lattice>* off) {
        offsets_ = off;
    }
    void set_backend(BackendKind kind) override { backend_ = kind; }
    BackendKind backend() const { return backend_; }
    opencal::representation::pdf::PdfView<Lattice>& pdfs() { return pdfs_; }
    const domain::ForceView* force_field() const { return force_field_; }

    void set_collision_operator(std::unique_ptr<collision_operator_t> op) {
        if (!op)
            throw std::invalid_argument(
                "PullEngine: collision operator must not be null");
        collision_op_ = std::move(op);
    }
    const collision_operator_t& collision_operator() const {
        return *collision_op_;
    }

#ifdef OPENCAL_ENABLE_CUDA
    bool device_params_dirty() const override {
        if (auto* syncable =
                dynamic_cast<const backend::IDeviceSyncable*>(collision_op_.get()))
            return syncable->device_params_dirty();
        return false;
    }
    void clear_device_params_dirty() override {
        if (auto* syncable =
                dynamic_cast<backend::IDeviceSyncable*>(collision_op_.get()))
            syncable->clear_device_params_dirty();
    }
#endif

private:
    opencal::representation::pdf::PdfView<Lattice>& pdfs_;
    std::unique_ptr<core::ICollisionOperator<
        opencal::representation::pdf::PdfView<Lattice>,
        dynamics::PdfCollisionContext<Lattice>>>
        collision_op_;
    const domain::ForceView* force_field_ = nullptr;
    const domain::NeighborOffsets<Lattice>* offsets_ = nullptr;
    const dynamics::ChannelStorage* channels_ = nullptr;
    const domain::FlagField* flag_field_ = nullptr;
    BackendKind backend_ = BackendKind::CpuSerial;
    std::uint64_t err_mask_ = 0;
};

} // namespace opencal::scheme
