#include <OpenCAL/scheme/pdf_scheme.hpp>

#include <OpenCAL/io/logger.hpp>

#include <algorithm>
#include <cstddef>
#include <stdexcept>

#ifdef OPENCAL_ENABLE_MPI
#include <compi/compi.h>
#endif

namespace opencal::scheme {

void PdfScheme::run_sweeps(const std::vector<LabeledSweep>& sweeps,
                           SweepPhase phase,
                           int parity,
                           core::Index step)
{
    pipeline::ScopedPhaseTimer timer(perf_registry_, phase);
    for (auto& ls : sweeps) {
        pipeline::ScopedSweepTimer sweep_timer(perf_registry_, ls.perf_id);
        ls.sweep->execute(parity, step);
    }
}

void PdfScheme::sync_host_state()
{
    // 设备碰撞扫部按脏标记取回宿主副本，宿主扫部是空操作；遍历全部阶段桶
    // 是为了覆盖内区与外侧等不同批次注册的扫部。
    auto sync_bucket = [](const std::vector<LabeledSweep>& sweeps) {
        for (const auto& ls : sweeps)
            if (ls.sweep) ls.sweep->sync_host_state();
    };
    sync_bucket(pre_collision_sweeps_);
    sync_bucket(boundary_sweeps_);
    sync_bucket(inner_collision_sweeps_);
    sync_bucket(outer_collision_sweeps_);
    sync_bucket(post_collision_sweeps_);
}

void PdfScheme::execute(StepStage stage,
                        core::span<const core::Index> /*nodes*/,
                        int parity)
{
    const core::Index step = time_step_.step();
    switch (stage) {
    case StepStage::Reconstruct:
        // A step starts committed; Swap is the only stage that can withdraw it.
        last_step_committed_ = true;
        // 稳定性 mask 按步归零：Update 阶段会跑多个节点批次，各批次只做累计。
        for (auto& ls : inner_collision_sweeps_)
            if (ls.stability) ls.stability->reset_error_mask();
        for (auto& ls : outer_collision_sweeps_)
            if (ls.stability) ls.stability->reset_error_mask();
        // Clear per-component force fields before any sweep can accumulate.
        for (auto& ff : force_fields_) {
            std::fill_n(ff.fx_data(), ff.num_nodes(), 0.0);
            std::fill_n(ff.fy_data(), ff.num_nodes(), 0.0);
            std::fill_n(ff.fz_data(), ff.num_nodes(), 0.0);
        }
        // Pre-collision hooks rebuild per-node inputs for the update.
        run_sweeps(pre_collision_sweeps_, SweepPhase::PreCollision, parity, step);
        break;
    case StepStage::ExchangeHalo:
        if (halo_begin_) halo_begin_(parity);
        if (halo_end_) halo_end_();
        break;
    case StepStage::ApplyBoundary:
        run_sweeps(boundary_sweeps_, SweepPhase::Boundary, parity, step);
        break;
    case StepStage::Update:
        run_sweeps(inner_collision_sweeps_, SweepPhase::InnerCollision, parity, step);
        run_sweeps(outer_collision_sweeps_, SweepPhase::OuterCollision, parity, step);
        break;
    case StepStage::EvaluateMoments:
        run_sweeps(post_collision_sweeps_, SweepPhase::PostCollision, parity, step);
        break;
    case StepStage::Swap:
        // Commit point: the step advances only when it is stable, so a
        // rejected step never publishes a half-written state.
        last_step_committed_ = stability_ok();
        if (last_step_committed_)
            time_step_.advance();
        break;
    default:
        throw std::invalid_argument(
            "PdfScheme: stage is not supported by the registered sweeps");
    }
}

bool PdfScheme::stability_ok()
{
    last_error_mask_ = 0;
    // The collision sweeps are the only phase that can report a failure; the
    // cached stability view avoids a per-step downcast.
    for (auto& ls : inner_collision_sweeps_)
        if (ls.stability)
            last_error_mask_ |= ls.stability->last_error_mask();
    for (auto& ls : outer_collision_sweeps_)
        if (ls.stability)
            last_error_mask_ |= ls.stability->last_error_mask();

    uint64_t global_err_mask = last_error_mask_;

    // MPI: cross-rank reduction at a configurable interval.  Every-step
    // Allreduce is a global barrier that defeats B2 compute/comm overlap.
    if (mpi_enabled_ && stability_check_interval_ > 0) {
        ++steps_since_stability_check_;
        if (steps_since_stability_check_ >= stability_check_interval_) {
#ifdef OPENCAL_ENABLE_MPI
            auto& ctx = compi::Context::for_comm(MPI_COMM_WORLD);
            MPI_Allreduce(MPI_IN_PLACE, &global_err_mask, 1, MPI_UINT64_T,
                          MPI_BOR, ctx.comm());
#endif
            steps_since_stability_check_ = 0;
        }
    }

    if (global_err_mask) {
        if (crash_handler_) crash_handler_(global_err_mask);
        if (rollback_handler_) rollback_handler_();
        return false;
    }
    return true;
}

} // namespace opencal::scheme
