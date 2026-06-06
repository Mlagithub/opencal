#include <OpenCAL/pipeline/scheduler.hpp>

namespace opencal::pipeline {

bool Scheduler::execute_step() {
    const int parity = time_step_.parity();
    const core::Index step = time_step_.step();

    // ---- Clear force field at the start of each step ----
    if (force_field_) {
        std::fill_n(force_field_->fx_data(), force_field_->num_nodes(), 0.0);
        std::fill_n(force_field_->fy_data(), force_field_->num_nodes(), 0.0);
        std::fill_n(force_field_->fz_data(), force_field_->num_nodes(), 0.0);
    }

    // ---- Phase A: Pre-collision ----
    for (auto& sweep : pre_collision_sweeps_) {
        sweep->execute(parity, step);
    }

    // ---- Phase B1: Boundaries (MUST execute before collision) ----
    for (auto& sweep : boundary_sweeps_) {
        sweep->execute(parity, step);
    }

    if (halo_begin_) halo_begin_(parity);

    // ---- Phase B2: Inner collision ----
    for (auto& sweep : inner_collision_sweeps_) {
        sweep->execute(parity, step);
    }

    if (halo_end_) halo_end_();

    // ---- Phase B3: Outer collision ----
    for (auto& sweep : outer_collision_sweeps_) {
        sweep->execute(parity, step);
    }

    // ---- Phase C: Post-collision ----
    for (auto& sweep : post_collision_sweeps_) {
        sweep->execute(parity, step);
    }

    // ---- Stability reduction ----
    // Aggregate error masks from all collision dynamics sweeps.
    uint64_t global_err_mask = 0;
    for (auto& sweep : inner_dynamics_sweeps_)
        global_err_mask |= sweep->last_error_mask();
    for (auto& sweep : outer_collision_sweeps_)
        global_err_mask |= sweep->last_error_mask();
    if (global_err_mask) {
        if (crash_handler_) crash_handler_(global_err_mask);
        if (rollback_handler_) rollback_handler_();
        return false;
    }

    // ---- Parity flip + step increment ----
    time_step_.advance();

    // ---- Periodic observers (post-advance parity) ----
    const core::Index new_step = time_step_.step();
    const int new_parity = time_step_.parity();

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
