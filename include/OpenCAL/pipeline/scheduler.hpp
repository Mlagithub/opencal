#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/interfaces/ISweep.hpp>
#include <OpenCAL/core/interfaces/IDynamics.hpp>
#include <OpenCAL/core/interfaces/IObserver.hpp>
#include <OpenCAL/domain/force_field.hpp>
#include <OpenCAL/pipeline/time_step_manager.hpp>
#include <vector>
#include <memory>
#include <cstdint>
#include <functional>

namespace opencal::pipeline {

/**
 * @brief Coordinates the main LBM iteration loop with a three-phase schedule.
 *
 * The Pull-scheme requires BOUNDARIES BEFORE COLLISION so that fluid nodes
 * can pull valid data from neighbors.  The Scheduler enforces this via
 * separate phase registries:
 *
 *   Phase A:  Pre-collision  (e.g. Shan-Chen interaction force)
 *   Phase B1: Boundaries     (Pull constraint: must execute first)
 *   Phase B2: Inner collision (all Q neighbors guaranteed in-bounds)
 *   Phase B3: Outer collision (some neighbors may be out-of-bounds)
 *   Phase C:  Post-collision (e.g. IBM body-force correction)
 *
 * After collision phases, stability guards (err_mask from each IDynamics)
 * are aggregated.  If any violation is detected, the scheduler can dump
 * a checkpoint and either roll back or abort.
 *
 * Periodic observers (convergence, probes, export) run every N steps
 * AFTER parity advance.
 */
class Scheduler {
public:
    Scheduler() = default;

    // =========================================================================
    // Registration — one method per phase
    // =========================================================================

    /// Register a sweep for Phase A (pre-collision).
    void add_pre_collision_sweep(std::shared_ptr<core::ISweep> sweep) {
        pre_collision_sweeps_.push_back(std::move(sweep));
    }

    /// Register a sweep for Phase B1 (boundaries).
    void add_boundary_sweep(std::shared_ptr<core::ISweep> sweep) {
        boundary_sweeps_.push_back(std::move(sweep));
    }

    /// Register a sweep for Phase B2 (inner collision).
    void add_inner_collision(std::shared_ptr<core::ISweep> sweep) {
        // Track the IDynamics for stability mask aggregation BEFORE moving
        // (The DynamicsSweep holds a reference; we store the sweep itself)
        inner_dynamics_sweeps_.push_back(sweep);
        inner_collision_sweeps_.push_back(std::move(sweep));
    }

    /// Register a sweep for Phase B3 (outer collision).
    void add_outer_collision(std::shared_ptr<core::ISweep> sweep) {
        outer_collision_sweeps_.push_back(std::move(sweep));
    }

    /// Register a sweep for Phase C (post-collision).
    void add_post_collision_sweep(std::shared_ptr<core::ISweep> sweep) {
        post_collision_sweeps_.push_back(std::move(sweep));
    }

    /// Register an observer that runs every step.
    void add_observer(std::shared_ptr<core::IObserver> observer) {
        observers_.push_back(std::move(observer));
    }

    /// Register an observer that runs every N steps.
    void add_periodic_observer(std::shared_ptr<core::IObserver> observer,
                               core::Index interval) {
        periodic_observers_.push_back({std::move(observer), interval});
    }

    /// Set the optional ForceView reference (cleared each step before Phase A).
    void set_force_field(domain::ForceView* force_field) {
        force_field_ = force_field;
    }

    // =========================================================================
    // Halo exchange / crash / rollback callbacks
    // =========================================================================

    /**
     * @brief Register halo exchange callbacks for distributed-memory operation.
     *
     * @param begin_fn  Called after Phase B1 (boundaries) to initiate halo send/recv.
     *                  Takes the current parity (int).
     * @param end_fn    Called after Phase B2 (inner collision) to finalize halo.
     */
    void set_halo_exchange(std::function<void(int)> begin_fn,
                           std::function<void()> end_fn) {
        halo_begin_ = std::move(begin_fn);
        halo_end_   = std::move(end_fn);
    }

    /**
     * @brief Register a crash handler that receives the global error mask.
     *
     * Called when any collision dynamics sweep reports a stability violation.
     * The handler should write a checkpoint / dump for post-mortem analysis.
     */
    void set_crash_handler(std::function<void(uint64_t)> dump_fn) {
        crash_handler_ = std::move(dump_fn);
    }

    /**
     * @brief Register a rollback handler invoked after a crash.
     *
     * Typically resets the distribution field to the last known-good state.
     */
    void set_rollback_handler(std::function<void()> rollback_fn) {
        rollback_handler_ = std::move(rollback_fn);
    }

    // =========================================================================
    // Execution — one time step
    // =========================================================================

    /**
     * @brief Execute one complete time step.
     *
     * @return true if the step completed normally, false if a stability
     *         violation was detected and the step should be rolled back.
     */
    bool execute_step() {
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

    // =========================================================================
    // State queries
    // =========================================================================

    core::Index current_step() const { return time_step_.step(); }
    int current_parity() const { return time_step_.parity(); }

private:
    // Phase-registered sweeps
    std::vector<std::shared_ptr<core::ISweep>> pre_collision_sweeps_;
    std::vector<std::shared_ptr<core::ISweep>> boundary_sweeps_;
    std::vector<std::shared_ptr<core::ISweep>> inner_collision_sweeps_;
    std::vector<std::shared_ptr<core::ISweep>> outer_collision_sweeps_;
    std::vector<std::shared_ptr<core::ISweep>> post_collision_sweeps_;

    // References to dynamics sweeps for stability mask aggregation
    std::vector<std::shared_ptr<core::ISweep>> inner_dynamics_sweeps_;

    // Observers
    struct PeriodicObserver {
        std::shared_ptr<core::IObserver> observer;
        core::Index interval;
    };
    std::vector<std::shared_ptr<core::IObserver>> observers_;
    std::vector<PeriodicObserver> periodic_observers_;

    // Force field (owned by SimulationAssembly, referenced here)
    domain::ForceView* force_field_ = nullptr;

    // Time state
    TimeStepManager time_step_;

    // Halo / crash / rollback callbacks
    std::function<void(int)>      halo_begin_;
    std::function<void()>         halo_end_;
    std::function<void(uint64_t)> crash_handler_;
    std::function<void()>         rollback_handler_;
};

} // namespace opencal::pipeline
