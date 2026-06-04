#pragma once

#include <OpenCAL/core/types.hpp>

namespace opencal::lbm::pipeline {

/**
 * @brief Manages time-step state — parity toggle and monotonic step counter.
 *
 * Extracted from Scheduler to separate time-state management from sweep
 * orchestration.  The Scheduler holds a reference to a TimeStepManager
 * and calls advance() once per completed time step.
 */
class TimeStepManager {
public:
    TimeStepManager() : current_parity_(0), step_(0) {}

    /// Current time-step parity (0 or 1).
    int parity() const { return current_parity_; }

    /// Monotonic step counter.
    core::Index step() const { return step_; }

    /// Flip parity and increment the step counter.
    void advance() {
        current_parity_ = 1 - current_parity_;
        ++step_;
    }

private:
    int current_parity_;
    core::Index step_;
};

} // namespace opencal::lbm::pipeline
