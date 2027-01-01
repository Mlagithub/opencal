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
#include <OpenCAL/backend/pdf_streaming.hpp>
#include <OpenCAL/core/enums.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/performance_timer.hpp>
#include <OpenCAL/core/time_step_manager.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/domain/force_field.hpp>
#include <OpenCAL/domain/link_table.hpp>
#include <OpenCAL/dynamics/channel.hpp>
#include <OpenCAL/dynamics/material_property.hpp>
#include <OpenCAL/dynamics/pdf_collision_operator.hpp>
#include <OpenCAL/dynamics/relaxation/relaxation_kernel.hpp>
#include <OpenCAL/interfaces/IPdfEngine.hpp>
#include <OpenCAL/interfaces/IStabilitySweep.hpp>
#include <OpenCAL/interfaces/IStepScheme.hpp>
#include <OpenCAL/interfaces/ISweep.hpp>
#include <OpenCAL/interfaces/ISweepHost.hpp>
#include <OpenCAL/representation/pdf/streaming.hpp>
#include <OpenCAL/representation/pdf/view.hpp>
#include <OpenCAL/scheme/sweep_scheduler.hpp>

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

namespace opencal::scheme
{

    class IPdfScheme : public core::IPdfEngine
    {
      public:
        ~IPdfScheme() override = default;

        /// Apply physics parameters once after construction.
        virtual void configure(const cfg::View & /*cfg*/)
        {
        }

        /// Constant body force for diagnostics and GPU parameter upload.
        virtual core::Vector<core::real_t, 3> body_force() const
        {
            return {};
        }

        /// Replace the lattice-unit body force (refined levels scale it with
        /// their spacing and time step).
        virtual void set_body_force(const core::Vector<core::real_t, 3> & /*force*/)
        {
        }

        /// Force field written by multiphase/thermal sources and read per node.
        virtual void set_force_field(const domain::ForceView * /*field*/)
        {
        }

        /// Per-node coupling data referenced through ChannelStorage handles.
        virtual void set_channels(const dynamics::ChannelStorage * /*channels*/)
        {
        }

        /// Handle of the macroscopic view a scalar collision advects with.
        virtual void set_advection_macro_handle(int /*handle*/)
        {
        }

        /// Mobility of a scalar source term (phase-field Cahn-Hilliard).
        virtual void set_source_mobility(core::real_t /*mobility*/)
        {
        }

        /// Node-local execution policy used by the collision batch.
        virtual void set_backend(BackendKind /*kind*/)
        {
        }

        /// 标志场：碰撞拉取要用它区分“可用邻居”和“物理面包络”。包络格点没有
        /// 发送方，读它等于读一块没人更新的内存，必须按壁面闭合处理。
        virtual void set_flag_field(const domain::FlagField * /*flags*/)
        {
        }

        /// 两阶段流式所需的节点划分；必须在执行第一步前绑定。
        virtual void set_stream_partition(
            std::shared_ptr<const opencal::representation::pdf::PdfStreamPartition> /*partition*/)
        {
        }

        /// 每块链接闭合表：流式阶段唯一的闭合语义来源，必须在执行第一步前绑定。
        virtual void set_link_table(const domain::LinkTable * /*links*/)
        {
        }

        /// 按材质编号解析的物性表；非空时流体碰撞按节点求值粘度。
        virtual void set_material_properties(const dynamics::MaterialPropertyTable * /*properties*/,
                                             const std::int16_t * /*material_ids*/)
        {
        }
    };

    /**
     * @brief Distribution (PDF) update expressed as a logical stage schedule.
     *
     * This is the scheme a `pipeline::Driver` executes for the PDF representation.
     * It owns the phase-registered sweeps, the force fields cleared at step entry,
     * the halo hooks and the stability commit check.  It knows nothing about
     * observers, the run loop or a time-step budget: those belong to the driver.
     */
    class PdfScheme : public IPdfScheme, public ISweepHost
    {
      public:
        using LabeledSweep = pipeline::SweepScheduler::LabeledSweep;

        explicit PdfScheme(pipeline::PerformanceRegistry &perf)
            : perf_registry_(perf), scheduler_(perf)
        {
            scheduler_.set_reconstruct_hook([this]() { clear_force_fields(); });
            scheduler_.set_swap_hook([this]() { time_step_.advance(); });
        }

        /// Override the logical stage order.  The default overlaps the inner
        /// collision batch with the posted halo transfers, then waits for the
        /// halo before applying boundaries and the outer collision batch.
        void set_schedule(core::StepSchedule schedule)
        {
            schedule_ = std::move(schedule);
        }
        const core::StepSchedule &schedule() const override
        {
            return schedule_;
        }

        void execute(StepStage stage, const core::StepContext &context) override;

        void stream(int /*current_parity*/, PdfStreamPhase /*phase*/) override
        {
            throw std::logic_error("PdfScheme: streaming is performed by each distribution engine");
        }

        void execute_nodes(core::span<const core::Index> /*nodes*/,
                           const core::StepContext & /*context*/) override
        {
            throw std::logic_error(
                "PdfScheme: node-batch execution is performed by each distribution engine");
        }

        bool step_completed() const override
        {
            return scheduler_.step_completed();
        }
        core::Index step_index() const override
        {
            return time_step_.step();
        }
        int current_parity() const override
        {
            return time_step_.parity();
        }
        void set_clock(core::Index step, int parity) override
        {
            time_step_.set_step(step, parity);
            // 恢复后的检查节拍从零开始：恢复前累计的错误掩码与步计数属于旧
            // 时间线，若带入新时间线会让下一次集合判定提前触发并误报旧错误。
            scheduler_.clear_pending_stability();
        }
        void sync_host_state() override;
        std::uint64_t last_error_mask() const override
        {
            return scheduler_.last_error_mask();
        }
        bool flush_pending_stability() override
        {
            return scheduler_.flush_pending_stability();
        }
        bool stability_failed() const override
        {
            return scheduler_.stability_failed();
        }

        // =========================================================================
        // Registration — one entry point, phase-mapped
        // =========================================================================

        /// Map a representation-neutral phase onto the PDF bucket that runs it.
        /// Returns false for an unsupported phase or a null sweep.
        bool add_sweep(SweepPhase phase, std::shared_ptr<core::ISweep> sweep,
                       std::string label = "") override
        {
            return scheduler_.add_sweep(phase, std::move(sweep), std::move(label));
        }

        /// Read-only view of the sweeps registered in one phase bucket.
        const std::vector<LabeledSweep> &sweeps_for(SweepPhase phase) const
        {
            return scheduler_.sweeps_for(phase);
        }

        /// Register a per-component ForceView for automatic clearing each step.
        void add_force_field(domain::ForceView force_field)
        {
            force_fields_.push_back(force_field);
        }

        // =========================================================================
        // Halo exchange / crash / rollback callbacks
        // =========================================================================

        void set_halo_exchange(std::function<void(int)> begin_fn, std::function<void()> end_fn)
        {
            scheduler_.set_halo_exchange(std::move(begin_fn), std::move(end_fn));
        }

        void set_crash_handler(std::function<void(uint64_t)> dump_fn)
        {
            scheduler_.set_crash_handler(std::move(dump_fn));
        }

        void set_rollback_handler(std::function<void()> rollback_fn)
        {
            scheduler_.set_rollback_handler(std::move(rollback_fn));
        }

        /// Set the interval (in steps) between cross-rank stability reductions.
        /// Values of 1 or less reduce every step; larger values accumulate local
        /// masks and reduce only on check steps so non-check steps stay free of
        /// collective communication.
        void set_stability_check_interval(core::Index interval)
        {
            scheduler_.set_stability_check_interval(interval);
        }

        /// Enable / disable MPI cross-rank stability reduction.
        void set_mpi_enabled(bool enabled)
        {
            scheduler_.set_mpi_enabled(enabled);
        }

        pipeline::PerformanceRegistry &perf_registry()
        {
            return perf_registry_;
        }
        const pipeline::PerformanceRegistry &perf_registry() const
        {
            return perf_registry_;
        }

      private:
        void clear_force_fields();

        std::vector<domain::ForceView> force_fields_;

        pipeline::PerformanceRegistry &perf_registry_;

        pipeline::SweepScheduler scheduler_;

        pipeline::TimeStepManager time_step_;

        core::StepSchedule schedule_{StepStage::Reconstruct,     StepStage::BeginHalo,
                                     StepStage::InnerCollision,  StepStage::EndHalo,
                                     StepStage::ApplyBoundary,   StepStage::OuterCollision,
                                     StepStage::EvaluateMoments, StepStage::Swap};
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
    class PullEngine : public IPdfScheme
#ifdef OPENCAL_ENABLE_CUDA
        ,
                       public backend::IDeviceSyncable
#endif
    {
      public:
        using collision_operator_t =
            core::ICollisionOperator<opencal::representation::pdf::PdfView<Lattice>,
                                     dynamics::PdfCollisionContext<Lattice>>;

        PullEngine(opencal::representation::pdf::PdfView<Lattice> &pdfs,
                   std::unique_ptr<collision_operator_t> collision)
            : pdfs_(pdfs), collision_op_(std::move(collision))
        {
            if (!collision_op_)
            {
                throw std::invalid_argument("PullEngine: collision operator must not be null");
            }
        }

        // ── IStepScheme ─────────────────────────────────────────────────────

        const core::StepSchedule &schedule() const override
        {
            static const core::StepSchedule schedule{StepStage::Update};
            return schedule;
        }

        void execute(StepStage stage, const core::StepContext &context) override
        {
            if (stage != StepStage::Update)
            {
                throw std::invalid_argument("PullEngine executes only the Update stage");
            }
            execute_nodes(core::span<const core::Index>{}, context);
        }

        void execute_nodes(core::span<const core::Index> nodes,
                           const core::StepContext &context) override
        {
            collide_and_stream_batch(context.tile.slice(nodes), context.parity);
        }

        bool step_completed() const override
        {
            return err_mask_ == 0;
        }

        /// Stream one phase of the distribution before the collision batch that
        /// consumes its streamed slots.
        void stream(int current_parity, PdfStreamPhase phase) override
        {
            if (link_table_ == nullptr)
                throw std::logic_error("PullEngine: link table is not bound");
            backend::stream_pdf_in_place<Lattice>(pdfs_, current_parity, *link_table_,
                                                  stream_partition_.get(), phase, backend_);
        }

        void set_stream_partition(
            std::shared_ptr<const opencal::representation::pdf::PdfStreamPartition> partition)
            override
        {
            stream_partition_ = std::move(partition);
        }

        bool supports_fused_inner_brick() const override
        {
            if (!stream_partition_ || !link_table_ || force_field_ != nullptr ||
                material_properties_ != nullptr)
                return false;
            const auto force = body_force();
            if (force[0] != core::real_t(0) || force[1] != core::real_t(0) ||
                force[2] != core::real_t(0))
                return false;
            using PureBgk = dynamics::PdfCollisionOperator<
                Lattice, dynamics::ComposedCollision<Lattice, dynamics::BgkCollision<Lattice>>>;
            using GuoBgk = dynamics::PdfCollisionOperator<
                Lattice, dynamics::ComposedCollision<
                             Lattice, dynamics::AddSource<dynamics::BgkCollision<Lattice>,
                                                          dynamics::GuoForce<Lattice>, Lattice>>>;
            return dynamic_cast<const PureBgk *>(collision_op_.get()) != nullptr ||
                   dynamic_cast<const GuoBgk *>(collision_op_.get()) != nullptr;
        }

        void execute_fused_inner(const core::StepContext &context) override
        {
            if (!stream_partition_ || !link_table_)
                throw std::logic_error("PullEngine: stream partition or link table is not bound");
            // A force field or a body force can be bound after compile (e.g. an
            // immersed body attached through Simulation).  The fused brick kernel
            // only knows the collision body force, so fall back to the general
            // node path whenever a per-node force exists.
            {
                const auto body = body_force();
                const bool has_body = body[0] != core::real_t(0) || body[1] != core::real_t(0) ||
                                      body[2] != core::real_t(0);
                if (force_field_ != nullptr || material_properties_ != nullptr || has_body)
                {
                    stream(context.parity, PdfStreamPhase::InnerEdges);
                    execute_nodes(
                        core::span<const core::Index>(stream_partition_->deep_inner_nodes.data(),
                                                      stream_partition_->deep_inner_nodes.size()),
                        context);
                    return;
                }
            }
            using PureBgk = dynamics::PdfCollisionOperator<
                Lattice, dynamics::ComposedCollision<Lattice, dynamics::BgkCollision<Lattice>>>;
            using GuoBgk = dynamics::PdfCollisionOperator<
                Lattice, dynamics::ComposedCollision<
                             Lattice, dynamics::AddSource<dynamics::BgkCollision<Lattice>,
                                                          dynamics::GuoForce<Lattice>, Lattice>>>;
            auto *pure_bgk = dynamic_cast<PureBgk *>(collision_op_.get());
            auto *guo_bgk = pure_bgk ? nullptr : dynamic_cast<GuoBgk *>(collision_op_.get());
            if (!pure_bgk && !guo_bgk)
            {
                stream(context.parity, PdfStreamPhase::InnerEdges);
                execute_nodes(
                    core::span<const core::Index>(stream_partition_->deep_inner_nodes.data(),
                                                  stream_partition_->deep_inner_nodes.size()),
                    context);
                return;
            }

            if (context.tile.empty())
                backend::stream_pdf_inner_cross_brick<Lattice>(pdfs_, context.parity, *link_table_,
                                                               *stream_partition_, backend_);

            const core::span<const representation::pdf::PdfBrick> all_bricks(
                stream_partition_->full_deep_bricks.data(),
                stream_partition_->full_deep_bricks.size());
            const auto selected_bricks = context.tile.slice(all_bricks);
            const core::span<const representation::pdf::NodeRun> tail_runs =
                context.tile.empty() ? core::span<const representation::pdf::NodeRun>(
                                           stream_partition_->non_brick_deep_inner_runs.data(),
                                           stream_partition_->non_brick_deep_inner_runs.size())
                                     : core::span<const representation::pdf::NodeRun>{};
            if (pure_bgk)
            {
                pure_bgk->relax_fused_bricks(pdfs_, selected_bricks, tail_runs, context.parity,
                                             backend_);
                err_mask_ |= pure_bgk->last_error_mask();
            }
            else
            {
                guo_bgk->relax_fused_bricks(pdfs_, selected_bricks, tail_runs, context.parity,
                                            backend_);
                err_mask_ |= guo_bgk->last_error_mask();
            }
        }

        void execute_late_runs(const core::StepContext &context) override
        {
            if (!stream_partition_)
                return;
            // Same guard as execute_fused_inner: late-run kernels apply only the
            // collision body force, so a per-node force field must take the
            // general node path.
            {
                const auto body = body_force();
                const bool has_body = body[0] != core::real_t(0) || body[1] != core::real_t(0) ||
                                      body[2] != core::real_t(0);
                if (force_field_ != nullptr || material_properties_ != nullptr || has_body)
                {
                    execute_nodes(
                        core::span<const core::Index>(stream_partition_->late_nodes.data(),
                                                      stream_partition_->late_nodes.size()),
                        context);
                    return;
                }
            }
            using PureBgk = dynamics::PdfCollisionOperator<
                Lattice, dynamics::ComposedCollision<Lattice, dynamics::BgkCollision<Lattice>>>;
            using GuoBgk = dynamics::PdfCollisionOperator<
                Lattice, dynamics::ComposedCollision<
                             Lattice, dynamics::AddSource<dynamics::BgkCollision<Lattice>,
                                                          dynamics::GuoForce<Lattice>, Lattice>>>;
            auto *pure_bgk = dynamic_cast<PureBgk *>(collision_op_.get());
            auto *guo_bgk = pure_bgk ? nullptr : dynamic_cast<GuoBgk *>(collision_op_.get());
            if (!pure_bgk && !guo_bgk)
            {
                execute_nodes(core::span<const core::Index>(stream_partition_->late_nodes.data(),
                                                            stream_partition_->late_nodes.size()),
                              context);
                return;
            }
            const core::span<const representation::pdf::NodeRun> all_runs(
                stream_partition_->late_runs.data(), stream_partition_->late_runs.size());
            if (pure_bgk)
            {
                pure_bgk->relax_runs(pdfs_, context.tile.slice(all_runs), context.parity, backend_);
                err_mask_ |= pure_bgk->last_error_mask();
            }
            else
            {
                guo_bgk->relax_runs(pdfs_, context.tile.slice(all_runs), context.parity, backend_);
                err_mask_ |= guo_bgk->last_error_mask();
            }
        }

        // ── Fused collide-and-stream ────────────────────────────────────────

        void collide_and_stream_batch(core::span<const core::Index> indices, int current_parity)
        {
            dynamics::PdfCollisionContext<Lattice> context;
            context.parity = current_parity;
            context.backend = backend_;
            context.body_force = body_force();
            context.force_field = force_field_;
            context.offsets = offsets_;
            context.channels = channels_;
            context.flag_field = flag_field_;
            context.material_properties = material_properties_;
            context.material_ids = material_ids_;
            collision_op_->relax(pdfs_, indices, context);
            // 一个 step 会跑 inner、outer 两批；累计而不是覆盖，否则后一批会把
            // 前一批发现的失败抹掉（mask 在 Reconstruct 阶段统一清零）。
            err_mask_ |= collision_op_->last_error_mask();
        }

        void reset_error_mask() override
        {
            err_mask_ = 0;
        }

        void collide_one(core::Index idx, int current_parity)
        {
            const core::Index arr[1] = {idx};
            collide_and_stream_batch(core::span<const core::Index>(arr, 1), current_parity);
        }

        uint64_t last_error_mask() const override
        {
            return err_mask_;
        }

        // ── Cold-path configuration ─────────────────────────────────────────

        void configure(const cfg::View &cfg) override
        {
            if (auto *config = dynamic_cast<dynamics::IPdfCollisionConfig *>(collision_op_.get()))
                config->configure(cfg);
        }

        core::Vector<core::real_t, 3> body_force() const override
        {
            if (auto *config =
                    dynamic_cast<const dynamics::IPdfCollisionConfig *>(collision_op_.get()))
                return config->body_force();
            return {};
        }

        void set_body_force(const core::Vector<core::real_t, 3> &force) override
        {
            if (auto *config = dynamic_cast<dynamics::IPdfCollisionConfig *>(collision_op_.get()))
                config->set_body_force(force);
        }

        void set_advection_macro_handle(int handle) override
        {
            if (auto *config = dynamic_cast<dynamics::IPdfCollisionConfig *>(collision_op_.get()))
                config->set_advection_macro_handle(handle);
        }

        void set_flag_field(const domain::FlagField *flags) override
        {
            flag_field_ = flags;
        }

        void set_link_table(const domain::LinkTable *links) override
        {
            link_table_ = links;
        }

        void set_source_mobility(core::real_t mobility) override
        {
            if (auto *config = dynamic_cast<dynamics::IPdfCollisionConfig *>(collision_op_.get()))
                config->set_source_mobility(mobility);
        }

        void set_force_field(const domain::ForceView *fv) override
        {
            force_field_ = fv;
        }

        void set_channels(const dynamics::ChannelStorage *channels) override
        {
            channels_ = channels;
        }
        const dynamics::ChannelStorage *channels() const
        {
            return channels_;
        }

        void set_material_properties(const dynamics::MaterialPropertyTable *properties,
                                     const std::int16_t *material_ids) override
        {
            material_properties_ = properties;
            material_ids_ = material_ids;
        }

        void set_offsets(const domain::NeighborOffsets<Lattice> *off)
        {
            offsets_ = off;
        }
        void set_backend(BackendKind kind) override
        {
            backend_ = kind;
        }
        BackendKind backend() const
        {
            return backend_;
        }
        opencal::representation::pdf::PdfView<Lattice> &pdfs()
        {
            return pdfs_;
        }
        const domain::ForceView *force_field() const
        {
            return force_field_;
        }

        void set_collision_operator(std::unique_ptr<collision_operator_t> op)
        {
            if (!op)
                throw std::invalid_argument("PullEngine: collision operator must not be null");
            collision_op_ = std::move(op);
        }
        const collision_operator_t &collision_operator() const
        {
            return *collision_op_;
        }

#ifdef OPENCAL_ENABLE_CUDA
        bool device_params_dirty() const override
        {
            if (auto *syncable =
                    dynamic_cast<const backend::IDeviceSyncable *>(collision_op_.get()))
                return syncable->device_params_dirty();
            return false;
        }
        void clear_device_params_dirty() override
        {
            if (auto *syncable = dynamic_cast<backend::IDeviceSyncable *>(collision_op_.get()))
                syncable->clear_device_params_dirty();
        }
#endif

      private:
        opencal::representation::pdf::PdfView<Lattice> &pdfs_;
        std::unique_ptr<core::ICollisionOperator<opencal::representation::pdf::PdfView<Lattice>,
                                                 dynamics::PdfCollisionContext<Lattice>>>
            collision_op_;
        const domain::ForceView *force_field_ = nullptr;
        const domain::NeighborOffsets<Lattice> *offsets_ = nullptr;
        const dynamics::ChannelStorage *channels_ = nullptr;
        const domain::FlagField *flag_field_ = nullptr;
        const domain::LinkTable *link_table_ = nullptr;
        const dynamics::MaterialPropertyTable *material_properties_ = nullptr;
        const std::int16_t *material_ids_ = nullptr;
        std::shared_ptr<const opencal::representation::pdf::PdfStreamPartition> stream_partition_;
        BackendKind backend_ = BackendKind::CpuSerial;
        std::uint64_t err_mask_ = 0;
    };

} // namespace opencal::scheme
