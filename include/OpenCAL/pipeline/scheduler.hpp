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

namespace opencal::lbm::pipeline {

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
        inner_collision_sweeps_.push_back(std::move(sweep));

        // Track the IDynamics for stability mask aggregation
        // (The DynamicsSweep holds a reference; we store the sweep itself)
        inner_dynamics_sweeps_.push_back(sweep);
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

    /// Set the optional ForceField reference (cleared each step before Phase A).
    void set_force_field(domain::ForceField* force_field) {
        force_field_ = force_field;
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
        if (force_field_ && force_field_->active()) {
            force_field_->clear();
        }

        // ---- Phase A: Pre-collision ----
        for (auto& sweep : pre_collision_sweeps_) {
            sweep->execute(parity, step);
        }

        // ---- Phase B1: Boundaries (MUST execute before collision) ----
        for (auto& sweep : boundary_sweeps_) {
            sweep->execute(parity, step);
        }

        // (Halo exchange would be initiated here in MPI mode)

        // ---- Phase B2: Inner collision ----
        for (auto& sweep : inner_collision_sweeps_) {
            sweep->execute(parity, step);
        }

        // (Halo exchange would be completed here in MPI mode)

        // ---- Phase B3: Outer collision ----
        for (auto& sweep : outer_collision_sweeps_) {
            sweep->execute(parity, step);
        }

        // ---- Phase C: Post-collision ----
        for (auto& sweep : post_collision_sweeps_) {
            sweep->execute(parity, step);
        }

        // ---- Stability reduction ----
        // Aggregate error masks from all registered collision sweeps.
        // In the current architecture, stability checks are embedded in
        // gather_then_collapse<> and the mask is per-BgkDynamics instance.
        // For now, this is a placeholder — the mask is per-instance and
        // we report it if non-zero, but don't yet have rollback.
        #ifdef OPENCAL_ENABLE_HOT_SAFETY_GUARDS
        uint64_t global_err_mask = 0;
        // (Aggregation would go here when IDynamics exposes its mask)
        if (global_err_mask) {
            // TODO: dump checkpoint + rollback / abort
            return false;
        }
        #else
        (void)0; // suppress unused-variable warnings
        #endif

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
    domain::ForceField* force_field_ = nullptr;

    // Time state
    TimeStepManager time_step_;
};

} // namespace opencal::lbm::pipeline
