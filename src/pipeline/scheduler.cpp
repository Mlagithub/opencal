#include <OpenCAL/pipeline/scheduler.hpp>
#include <OpenCAL/io/logger.hpp>

#ifdef OPENCAL_ENABLE_MPI
#include <compi/compi.h>
#endif

namespace opencal::pipeline {

bool Scheduler::execute_step() {
    const int parity = time_step_.parity();
    const core::Index step = time_step_.step();

    {
        ScopedStepTimer step_timer(perf_registry_);

    // ---- Clear all per-component force fields at the start of each step ----
    for (auto& ff : force_fields_) {
        std::fill_n(ff.fx_data(), ff.num_nodes(), 0.0);
        std::fill_n(ff.fy_data(), ff.num_nodes(), 0.0);
        std::fill_n(ff.fz_data(), ff.num_nodes(), 0.0);
    }

    // ---- Phase A: Pre-collision ----
    {
        ScopedPhaseTimer timer(perf_registry_, PhaseId::A);
        for (auto& ls : pre_collision_sweeps_) {
            ScopedSweepTimer sweep_timer(perf_registry_, ls.perf_id);
            ls.sweep->execute(parity, step);
        }
    }

    // ---- Phase B1: Boundaries (MUST execute before collision) ----
    {
        ScopedPhaseTimer timer(perf_registry_, PhaseId::B1);
        for (auto& ls : boundary_sweeps_) {
            ScopedSweepTimer sweep_timer(perf_registry_, ls.perf_id);
            ls.sweep->execute(parity, step);
        }
    }

    if (halo_begin_) halo_begin_(parity);

    // ---- Phase B2: Inner collision ----
    {
        ScopedPhaseTimer timer(perf_registry_, PhaseId::B2);
        for (auto& ls : inner_collision_sweeps_) {
            ScopedSweepTimer sweep_timer(perf_registry_, ls.perf_id);
            ls.sweep->execute(parity, step);
        }
    }

    if (halo_end_) halo_end_();

    // ---- Phase B3: Outer collision ----
    {
        ScopedPhaseTimer timer(perf_registry_, PhaseId::B3);
        for (auto& ls : outer_collision_sweeps_) {
            ScopedSweepTimer sweep_timer(perf_registry_, ls.perf_id);
            ls.sweep->execute(parity, step);
        }
    }

    // ---- Phase C: Post-collision ----
    {
        ScopedPhaseTimer timer(perf_registry_, PhaseId::C);
        for (auto& ls : post_collision_sweeps_) {
            ScopedSweepTimer sweep_timer(perf_registry_, ls.perf_id);
            ls.sweep->execute(parity, step);
        }
    }

    // ---- Stability reduction ----
    // Aggregate error masks from all collision dynamics sweeps.
    uint64_t global_err_mask = 0;
    for (auto& ls : inner_dynamics_sweeps_)
        global_err_mask |= ls.sweep->last_error_mask();
    for (auto& ls : outer_collision_sweeps_)
        global_err_mask |= ls.sweep->last_error_mask();

    // MPI: cross-rank reduction at configurable interval.
    // Every-step Allreduce is a global barrier that defeats B2 compute/comm
    // overlap.  Raising the interval (e.g. 100) amortises the cost while
    // still catching diverging ranks within a few dozen timesteps.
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

    } // End of ScopedStepTimer block

    // ---- Parity flip + step increment ----
    time_step_.advance();

    // ---- Periodic observers (post-advance parity) ----
    const core::Index new_step = time_step_.step();
    const int new_parity = time_step_.parity();

    // Pre-observer callback: GPU backend uses this to trigger on-demand
    // D2H transfers (GpuDataFetchPolicy) before observers read host fields.
    if (pre_observer_cb_) {
        OPENCAL_TRACE("Scheduler: invoking pre-observer D2H callback (step=",
                     static_cast<long long>(new_step), ")");
        pre_observer_cb_();
    }

    for (auto& obs : observers_) {
        if (obs->should_execute(new_step)) {
            obs->process(new_step, new_parity);
        }
    }

    return true;
}

} // namespace opencal::pipeline
