#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/interfaces/ISweep.hpp>
#include <OpenCAL/core/interfaces/IDynamics.hpp>
#include <OpenCAL/core/interfaces/IObserver.hpp>
#include <OpenCAL/domain/force_field.hpp>
#include <OpenCAL/pipeline/time_step_manager.hpp>
#include <OpenCAL/pipeline/performance_timer.hpp>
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
    /// A sweep paired with an optional label and pre-resolved perf index.
    struct LabeledSweep {
        std::shared_ptr<core::ISweep> sweep;
        std::string label;   // human-readable name for performance reports
        size_t perf_id = PerformanceRegistry::kNoSweep;  // O(1) hot-path access
    };

    Scheduler() = default;

    // =========================================================================
    // Registration — one method per phase
    // =========================================================================

    /// Register a sweep for Phase A (pre-collision).
    void add_pre_collision_sweep(std::shared_ptr<core::ISweep> sweep,
                                 std::string label = "") {
        size_t pid = perf_registry_.ensure_sweep(label);
        pre_collision_sweeps_.push_back({std::move(sweep), std::move(label), pid});
    }

    /// Register a sweep for Phase B1 (boundaries).
    void add_boundary_sweep(std::shared_ptr<core::ISweep> sweep,
                            std::string label = "") {
        size_t pid = perf_registry_.ensure_sweep(label);
        boundary_sweeps_.push_back({std::move(sweep), std::move(label), pid});
    }

    /// Register a sweep for Phase B2 (inner collision).
    void add_inner_collision(std::shared_ptr<core::ISweep> sweep,
                             std::string label = "") {
        size_t pid = perf_registry_.ensure_sweep(label);
        inner_dynamics_sweeps_.push_back({sweep, label, pid});
        inner_collision_sweeps_.push_back({std::move(sweep), std::move(label), pid});
    }

    /// Register a sweep for Phase B3 (outer collision).
    void add_outer_collision(std::shared_ptr<core::ISweep> sweep,
                             std::string label = "") {
        size_t pid = perf_registry_.ensure_sweep(label);
        outer_collision_sweeps_.push_back({std::move(sweep), std::move(label), pid});
    }

    /// Register a sweep for Phase C (post-collision).
    void add_post_collision_sweep(std::shared_ptr<core::ISweep> sweep,
                                  std::string label = "") {
        size_t pid = perf_registry_.ensure_sweep(label);
        post_collision_sweeps_.push_back({std::move(sweep), std::move(label), pid});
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

    /// Register a per-component ForceView for automatic clearing each step.
    void add_force_field(domain::ForceView force_field) {
        force_fields_.push_back(force_field);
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

    /**
     * @brief Register a callback invoked before observer processing each step.
     *
     * Used by the GPU backend to trigger on-demand D2H transfers
     * (GpuDataFetchPolicy) before observers read host-side fields.
     */
    void set_pre_observer_callback(std::function<void()> cb) {
        pre_observer_cb_ = std::move(cb);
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
    bool execute_step();

    // =========================================================================
    // State queries
    // =========================================================================

    core::Index current_step() const { return time_step_.step(); }
    int current_parity() const { return time_step_.parity(); }
    void set_step(core::Index step, int parity) { time_step_.set_step(step, parity); }

    /// Set the interval (in steps) for cross-rank stability Allreduce.
    /// 1 = every step, 0 or negative = disabled.
    void set_stability_check_interval(core::Index interval) {
        stability_check_interval_ = interval;
    }

    /// Enable / disable MPI cross-rank stability reduction.
    void set_mpi_enabled(bool enabled) { mpi_enabled_ = enabled; }

    /// Read-only access to the performance registry (for PerformanceObserver).
    const PerformanceRegistry& perf_registry() const { return perf_registry_; }

    /// Mutable access for setting node count and registration.
    PerformanceRegistry& perf_registry() { return perf_registry_; }

private:
    // Phase-registered sweeps
    std::vector<LabeledSweep> pre_collision_sweeps_;
    std::vector<LabeledSweep> boundary_sweeps_;
    std::vector<LabeledSweep> inner_collision_sweeps_;
    std::vector<LabeledSweep> outer_collision_sweeps_;
    std::vector<LabeledSweep> post_collision_sweeps_;

    // References to dynamics sweeps for stability mask aggregation
    std::vector<LabeledSweep> inner_dynamics_sweeps_;

    // Observers
    struct PeriodicObserver {
        std::shared_ptr<core::IObserver> observer;
        core::Index interval;
    };
    std::vector<std::shared_ptr<core::IObserver>> observers_;
    std::vector<PeriodicObserver> periodic_observers_;

    // Force fields (one per component, owned by SimulationAssembly)
    std::vector<domain::ForceView> force_fields_;

    // Performance monitoring (always present; macros gate the actual timing)
    PerformanceRegistry perf_registry_;

    // Time state
    TimeStepManager time_step_;

    // Halo / crash / rollback / pre-observer callbacks
    std::function<void(int)>      halo_begin_;
    std::function<void()>         halo_end_;
    std::function<void(uint64_t)> crash_handler_;
    std::function<void()>         rollback_handler_;
    std::function<void()>         pre_observer_cb_;

    // MPI stability reduction
    core::Index stability_check_interval_ = 1;   ///< Allreduce every N steps
    core::Index steps_since_stability_check_ = 0; ///< Counter since last Allreduce
    bool mpi_enabled_ = false;                    ///< Set by compile() when MPI active
};

} // namespace opencal::pipeline
