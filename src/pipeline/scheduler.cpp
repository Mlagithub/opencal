#include <OpenCAL/pipeline/scheduler.hpp>

#ifdef OPENCAL_ENABLE_MPI
#include <compi/compi.h>
#endif

namespace opencal::pipeline {

bool Scheduler::execute_step() {
    const int parity = time_step_.parity();
    const core::Index step = time_step_.step();

    OPENCAL_PERF_STEP_BEGIN(perf_registry_);

    // ---- Clear all per-component force fields at the start of each step ----
    for (auto& ff : force_fields_) {
        std::fill_n(ff.fx_data(), ff.num_nodes(), 0.0);
        std::fill_n(ff.fy_data(), ff.num_nodes(), 0.0);
        std::fill_n(ff.fz_data(), ff.num_nodes(), 0.0);
    }

    // ---- Phase A: Pre-collision ----
    {
        OPENCAL_PERF_PHASE_BEGIN(perf_registry_, PhaseId::A);
        for (auto& ls : pre_collision_sweeps_) {
            if (ls.perf_id != PerformanceRegistry::kNoSweep)
                OPENCAL_PERF_SWEEP(perf_registry_, ls.perf_id,
                                   ls.sweep->execute(parity, step));
            else
                ls.sweep->execute(parity, step);
        }
        OPENCAL_PERF_PHASE_END(perf_registry_, PhaseId::A);
    }

    // ---- Phase B1: Boundaries (MUST execute before collision) ----
    {
        OPENCAL_PERF_PHASE_BEGIN(perf_registry_, PhaseId::B1);
        for (auto& ls : boundary_sweeps_) {
            if (ls.perf_id != PerformanceRegistry::kNoSweep)
                OPENCAL_PERF_SWEEP(perf_registry_, ls.perf_id,
                                   ls.sweep->execute(parity, step));
            else
                ls.sweep->execute(parity, step);
        }
        OPENCAL_PERF_PHASE_END(perf_registry_, PhaseId::B1);
    }

    if (halo_begin_) halo_begin_(parity);

    // ---- Phase B2: Inner collision ----
    {
        OPENCAL_PERF_PHASE_BEGIN(perf_registry_, PhaseId::B2);
        for (auto& ls : inner_collision_sweeps_) {
            if (ls.perf_id != PerformanceRegistry::kNoSweep)
                OPENCAL_PERF_SWEEP(perf_registry_, ls.perf_id,
                                   ls.sweep->execute(parity, step));
            else
                ls.sweep->execute(parity, step);
        }
        OPENCAL_PERF_PHASE_END(perf_registry_, PhaseId::B2);
    }

    if (halo_end_) halo_end_();

    // ---- Phase B3: Outer collision ----
    {
        OPENCAL_PERF_PHASE_BEGIN(perf_registry_, PhaseId::B3);
        for (auto& ls : outer_collision_sweeps_) {
            if (ls.perf_id != PerformanceRegistry::kNoSweep)
                OPENCAL_PERF_SWEEP(perf_registry_, ls.perf_id,
                                   ls.sweep->execute(parity, step));
            else
                ls.sweep->execute(parity, step);
        }
        OPENCAL_PERF_PHASE_END(perf_registry_, PhaseId::B3);
    }

    // ---- Phase C: Post-collision ----
    {
        OPENCAL_PERF_PHASE_BEGIN(perf_registry_, PhaseId::C);
        for (auto& ls : post_collision_sweeps_) {
            if (ls.perf_id != PerformanceRegistry::kNoSweep)
                OPENCAL_PERF_SWEEP(perf_registry_, ls.perf_id,
                                   ls.sweep->execute(parity, step));
            else
                ls.sweep->execute(parity, step);
        }
        OPENCAL_PERF_PHASE_END(perf_registry_, PhaseId::C);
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
        OPENCAL_PERF_STEP_END(perf_registry_);  // record even on divergence
        return false;
    }

    OPENCAL_PERF_STEP_END(perf_registry_);

    // ---- Parity flip + step increment ----
    time_step_.advance();

    // ---- Periodic observers (post-advance parity) ----
    const core::Index new_step = time_step_.step();
    const int new_parity = time_step_.parity();

    // Pre-observer callback: GPU backend uses this to trigger on-demand
    // D2H transfers (GpuDataFetchPolicy) before observers read host fields.
    if (pre_observer_cb_) pre_observer_cb_();

    for (auto& obs : observers_) {
        obs->process(new_step, new_parity);
    }

    for (auto& [obs, interval] : periodic_observers_) {
        if (new_step % interval == 0) {
            obs->process(new_step, new_parity);
        }
    }

    return true;
}

} // namespace opencal::pipeline
