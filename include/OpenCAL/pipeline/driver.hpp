#pragma once
// ============================================================================
//  driver.hpp — representation-agnostic time-step driver
// ============================================================================
//
//  The driver owns everything that is independent of how a step is executed:
//  the periodic observers, the step/parity it mirrors from the scheme, the
//  performance registry, and the pre-observer hook.  It advances the run by
//  asking an IStepScheme to execute its own schedule.
//
//  A scheme owns the stage work (and, for a distribution scheme, the sweeps).
//  The driver never looks at a representation, a sweep or a collision operator.

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/interfaces/IObserver.hpp>
#include <OpenCAL/interfaces/IStepScheme.hpp>
#include <OpenCAL/pipeline/performance_timer.hpp>

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace opencal::pipeline {

/// Why the step loop should stop.  The driver owns this decision so every
/// representation terminates through the same contract.
enum class StopReason
{
    None,
    Diverged,
    Converged
};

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

    /// Stop predicates evaluated after each step attempt.  Both are supplied
    /// by the assembly, which owns the convergence monitor and divergence
    /// policy; the driver only sequences them.
    void set_stop_conditions(std::function<bool()> converged,
                             std::function<bool()> diverged) {
        converged_ = std::move(converged);
        diverged_ = std::move(diverged);
    }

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
    /// evaluates the stop conditions.
    StepOutcome execute_step(core::IStepScheme& scheme);

    PerformanceRegistry& perf_registry() { return perf_registry_; }
    const PerformanceRegistry& perf_registry() const { return perf_registry_; }

    core::Index current_step() const { return step_; }
    int current_parity() const { return parity_; }

private:
    void notify_observers(core::Index step, int parity);

    std::vector<std::shared_ptr<core::IObserver>> observers_;
    PerformanceRegistry perf_registry_;
    std::function<void()> pre_observer_cb_;
    std::function<bool()> converged_;
    std::function<bool()> diverged_;
    core::Index step_ = 0;
    int parity_ = 0;
};

} // namespace opencal::pipeline
