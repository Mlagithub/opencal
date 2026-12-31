#include <OpenCAL/pipeline/sweep_scheduler.hpp>

#include <stdexcept>
#include <utility>

#ifdef OPENCAL_ENABLE_MPI
#include <compi/compi.h>
#endif

namespace opencal::pipeline
{

    namespace
    {

        std::size_t bucket_index(SweepPhase phase)
        {
            return static_cast<std::size_t>(phase);
        }

    } // namespace

    SweepScheduler::SweepScheduler(PerformanceRegistry &perf_registry)
        : perf_registry_(perf_registry)
    {
    }

    bool SweepScheduler::add_sweep(SweepPhase phase, std::shared_ptr<core::ISweep> sweep,
                                   std::string label, std::uint32_t dependency_group)
    {
        if (!sweep)
            return false;
        const std::size_t index = bucket_index(phase);
        if (index >= buckets_.size())
            return false;

        const std::size_t perf_id = perf_registry_.ensure_sweep(label);
        auto *stability = dynamic_cast<core::IStabilitySweep *>(sweep.get());
        buckets_[index].push_back(
            {std::move(sweep), std::move(label), perf_id, stability, dependency_group});
        return true;
    }

    const std::vector<SweepScheduler::LabeledSweep> &SweepScheduler::sweeps_for(
        SweepPhase phase) const
    {
        static const std::vector<LabeledSweep> empty;
        const std::size_t index = bucket_index(phase);
        if (index >= buckets_.size())
            return empty;
        return buckets_[index];
    }

    void SweepScheduler::set_halo_exchange(std::function<void(int)> begin_fn,
                                           std::function<void()> end_fn)
    {
        halo_begin_ = std::move(begin_fn);
        halo_end_ = std::move(end_fn);
    }

    void SweepScheduler::set_crash_handler(std::function<void(std::uint64_t)> dump_fn)
    {
        crash_handler_ = std::move(dump_fn);
    }

    void SweepScheduler::set_rollback_handler(std::function<void()> rollback_fn)
    {
        rollback_handler_ = std::move(rollback_fn);
    }

    void SweepScheduler::set_stability_check_interval(core::Index interval)
    {
        stability_check_interval_ = interval;
    }

    void SweepScheduler::set_mpi_enabled(bool enabled)
    {
        mpi_enabled_ = enabled;
    }

    void SweepScheduler::set_reconstruct_hook(std::function<void()> hook)
    {
        reconstruct_hook_ = std::move(hook);
    }

    void SweepScheduler::set_boundary_done_hook(std::function<void()> hook)
    {
        boundary_done_hook_ = std::move(hook);
    }

    void SweepScheduler::set_swap_hook(std::function<void()> hook)
    {
        swap_hook_ = std::move(hook);
    }

    void SweepScheduler::set_update_hook(std::function<void(const core::StepContext &)> hook)
    {
        update_hook_ = std::move(hook);
    }

    void SweepScheduler::run_sweeps(const std::vector<LabeledSweep> &sweeps, SweepPhase phase,
                                    const core::StepContext &context)
    {
        ScopedPhaseTimer timer(perf_registry_, phase);
#ifdef OPENCAL_ENABLE_PERFORMANCE
        bool has_parallel_group = false;
        for (std::size_t i = 1; i < sweeps.size(); ++i)
        {
            if (sweeps[i].dependency_group != 0 &&
                sweeps[i].dependency_group == sweeps[i - 1].dependency_group)
            {
                has_parallel_group = true;
                break;
            }
        }
        if (has_parallel_group)
        {
            // Parallel workers write durations into disjoint slots so
            // PerformanceRegistry updates stay single-threaded after the barrier.
            std::vector<std::uint64_t> elapsed_ns(sweeps.size(), 0);
            TileScheduler::execute_dependency_groups(
                sweeps, context,
                [&](std::size_t index, const LabeledSweep &entry, const core::StepContext &ctx)
                {
                    core::Timer sweep_timer;
                    entry.sweep->execute(ctx);
                    elapsed_ns[index] = sweep_timer.elapsed_ns();
                });
            for (std::size_t index = 0; index < sweeps.size(); ++index)
            {
                const std::size_t perf_id = sweeps[index].perf_id;
                if (perf_id != PerformanceRegistry::kNoSweep)
                {
                    perf_registry_.sweep_at(perf_id).total_ns += elapsed_ns[index];
                    perf_registry_.sweep_at(perf_id).call_count++;
                }
            }
            return;
        }
#endif
        TileScheduler::execute_dependency_groups(
            sweeps, context,
            [&](std::size_t /*index*/, const LabeledSweep &entry, const core::StepContext &ctx)
            {
                ScopedSweepTimer sweep_timer(perf_registry_, entry.perf_id);
                entry.sweep->execute(ctx);
            });
    }

    void SweepScheduler::reset_error_masks()
    {
        for (auto &bucket : buckets_)
        {
            for (auto &entry : bucket)
            {
                if (entry.stability)
                    entry.stability->reset_error_mask();
            }
        }
    }

    void SweepScheduler::sync_host_state()
    {
        for (auto &bucket : buckets_)
        {
            for (const auto &entry : bucket)
            {
                if (entry.sweep)
                    entry.sweep->sync_host_state();
            }
        }
    }

    void SweepScheduler::clear_pending_stability()
    {
        pending_error_mask_ = 0;
        steps_since_stability_check_ = 0;
        stability_failed_ = false;
    }

    bool SweepScheduler::flush_pending_stability()
    {
        // Single-rank execution already resolved every step's mask at Swap.
        if (!mpi_enabled_)
            return true;
        // The step counter advances once per attempted step on every rank, so
        // a zero counter means every rank has just reduced: no collective is
        // needed and skipping it cannot make ranks disagree.
        if (steps_since_stability_check_ == 0)
            return true;

        std::uint64_t global_error_mask = pending_error_mask_;
#ifdef OPENCAL_ENABLE_MPI
        auto &ctx = compi::Context::for_comm(MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &global_error_mask, 1, MPI_UINT64_T, MPI_BOR, ctx.comm());
#endif
        pending_error_mask_ = 0;
        steps_since_stability_check_ = 0;

        if (global_error_mask)
        {
            stability_failed_ = true;
            if (crash_handler_)
                crash_handler_(global_error_mask);
            if (rollback_handler_)
                rollback_handler_();
            return false;
        }
        stability_failed_ = false;
        return true;
    }

    void SweepScheduler::execute(StepStage stage, const core::StepContext &context)
    {
        switch (stage)
        {
        case StepStage::Reconstruct:
            // A step starts committed; Swap is the only stage that can withdraw it.
            last_step_committed_ = true;
            stability_failed_ = false;
            reset_error_masks();
            if (reconstruct_hook_)
                reconstruct_hook_();
            run_sweeps(sweeps_for(SweepPhase::PreCollision), SweepPhase::PreCollision, context);
            break;
        case StepStage::BeginHalo:
            if (halo_begin_)
                halo_begin_(context.parity);
            break;
        case StepStage::InnerCollision:
        case StepStage::Collide:
            run_sweeps(sweeps_for(SweepPhase::InnerCollision), SweepPhase::InnerCollision, context);
            break;
        case StepStage::StreamInterior:
            run_sweeps(sweeps_for(SweepPhase::InteriorStream), SweepPhase::InteriorStream, context);
            break;
        case StepStage::EndHalo:
            if (halo_end_)
                halo_end_();
            break;
        case StepStage::Stream:
        case StepStage::OuterCollision:
            run_sweeps(sweeps_for(SweepPhase::OuterCollision), SweepPhase::OuterCollision, context);
            break;
        case StepStage::ApplyBoundary:
            run_sweeps(sweeps_for(SweepPhase::Boundary), SweepPhase::Boundary, context);
            if (boundary_done_hook_)
                boundary_done_hook_();
            break;
        case StepStage::EvaluateMoments:
            run_sweeps(sweeps_for(SweepPhase::PostCollision), SweepPhase::PostCollision, context);
            break;
        case StepStage::Update:
            if (update_hook_)
            {
                update_hook_(context);
            }
            else
            {
                run_sweeps(sweeps_for(SweepPhase::InnerCollision), SweepPhase::InnerCollision,
                           context);
                run_sweeps(sweeps_for(SweepPhase::OuterCollision), SweepPhase::OuterCollision,
                           context);
            }
            break;
        case StepStage::Swap:
            // Commit point: the step advances only when it is stable, so a
            // rejected step never publishes a half-written state.
            last_step_committed_ = stability_ok();
            if (last_step_committed_ && swap_hook_)
                swap_hook_();
            break;
        default:
            throw std::invalid_argument(
                "SweepScheduler: stage is not supported by the registered sweeps");
        }
    }

    bool SweepScheduler::stability_ok()
    {
        last_error_mask_ = 0;
        stability_failed_ = false;
        for (const auto &bucket : buckets_)
        {
            for (const auto &entry : bucket)
            {
                if (entry.stability)
                    last_error_mask_ |= entry.stability->last_error_mask();
            }
        }

        // Single-rank execution has no peer to agree with, so the local mask
        // decides immediately regardless of the configured check interval.
        if (!mpi_enabled_)
        {
            pending_error_mask_ = 0;
            steps_since_stability_check_ = 0;
            if (last_error_mask_)
            {
                stability_failed_ = true;
                if (crash_handler_)
                    crash_handler_(last_error_mask_);
                if (rollback_handler_)
                    rollback_handler_();
                return false;
            }
            return true;
        }

        // Local failures stay pending between check steps: returning early here
        // would let one rank stop while the others keep entering collectives.
        pending_error_mask_ |= last_error_mask_;

        const core::Index interval = stability_check_interval_ > 1 ? stability_check_interval_ : 1;
        ++steps_since_stability_check_;
        if (steps_since_stability_check_ < interval)
            return true;

        // Every rank advances this counter once per attempted step, so all ranks
        // enter the reduction on the same step and receive the same verdict.
        std::uint64_t global_error_mask = pending_error_mask_;
#ifdef OPENCAL_ENABLE_MPI
        auto &ctx = compi::Context::for_comm(MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &global_error_mask, 1, MPI_UINT64_T, MPI_BOR, ctx.comm());
#endif
        pending_error_mask_ = 0;
        steps_since_stability_check_ = 0;

        if (global_error_mask)
        {
            stability_failed_ = true;
            if (crash_handler_)
                crash_handler_(global_error_mask);
            if (rollback_handler_)
                rollback_handler_();
            return false;
        }
        stability_failed_ = false;
        return true;
    }

} // namespace opencal::pipeline
