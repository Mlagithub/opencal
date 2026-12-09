#pragma once
// ============================================================================
//  driver.hpp — representation-agnostic time-step driver
// ============================================================================
//
//  The driver owns everything that is independent of how a step is executed:
//  the periodic observers, the step/parity it mirrors from the scheme, the
//  performance registry, the pre-observer hook, and the termination decision.
//  It advances the run by asking an IStepScheme to execute its own schedule.
//
//  A scheme owns the stage work (and, for a distribution scheme, the sweeps).
//  The driver never looks at a representation, a sweep or a collision operator.

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/interfaces/IObserver.hpp>
#include <OpenCAL/interfaces/IStepScheme.hpp>
#include <OpenCAL/pipeline/performance_timer.hpp>
#include <OpenCAL/pipeline/termination.hpp>

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace opencal::pipeline {

struct StepOutcome
{
    /// The scheme committed a step (and observers were notified).
    bool advanced = false;
    StopReason reason = StopReason::None;
};

class Driver {
public:
    Driver() = default;

    /// Observers run after the scheme commits a step.
    void add_observer(std::shared_ptr<core::IObserver> observer,
                      core::Index interval = 0) {
        if (!observer)
            return;
        if (interval > 0)
            observer->set_interval(interval);
        observers_.push_back(std::move(observer));
    }

    /// Stop predicates evaluated after each step attempt.  Kept as a thin
    /// adapter for callers that only have callbacks.
    void set_stop_conditions(std::function<bool()> converged,
                             std::function<bool()> diverged) {
        termination_.set_predicates(std::move(converged), std::move(diverged));
    }

    /// Installs a plain divergence predicate (used by representations that
    /// have no convergence monitor).
    void set_divergence_probe(std::function<bool()> probe) {
        termination_.set_divergence_probe(std::move(probe));
    }

    /// Registers the convergence monitors the termination decision reads.
    /// The monitors also run as periodic observers.
    void set_convergence_monitor(
        std::shared_ptr<observers::ConvergenceMonitor> monitor) {
        termination_.set_convergence_monitor(std::move(monitor));
    }
    void set_statistics_monitor(
        std::shared_ptr<observers::StatisticsConvergenceMonitor> monitor) {
        termination_.set_statistics_monitor(std::move(monitor));
    }

    const TerminationStrategy& termination() const { return termination_; }

    /// Publish the committed initial state so interval observers record step 0
    /// exactly once before the first step runs.
    void observe_initial(core::Index step, int parity) {
        notify_observers(step, parity);
    }

    /// GPU backends install a copy here and the driver calls it before an
    /// observer reads host state, so on-demand D2H transfers happen in one
    /// place instead of inside each observer.
    void set_pre_observer_callback(std::function<void()> cb) {
        pre_observer_cb_ = std::move(cb);
    }

    /// Executes one step of `scheme`, publishes the committed result and
    /// evaluates the termination decision.
    StepOutcome execute_step(core::IStepScheme& scheme);

    PerformanceRegistry& perf_registry() { return perf_registry_; }
    const PerformanceRegistry& perf_registry() const { return perf_registry_; }

    /// Committed step count — the single source of truth for "where are we".
    core::Index current_step() const { return step_; }
    int current_parity() const { return parity_; }

    bool has_converged() const { return termination_.converged(); }
    bool has_diverged() const { return termination_.diverged(); }

private:
    void notify_observers(core::Index step, int parity);

    TerminationStrategy termination_;

    std::vector<std::shared_ptr<core::IObserver>> observers_;
    PerformanceRegistry perf_registry_;
    std::function<void()> pre_observer_cb_;
    core::Index step_ = 0;
    int parity_ = 0;
};

} // namespace opencal::pipeline
