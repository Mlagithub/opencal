#pragma once

#include <OpenCAL/core/types.hpp>

namespace opencal::pipeline {

/**
 * @brief Shared time loop for every representation.
 *
 * `step` performs one complete step and returns false to stop the run, either
 * because the state diverged or because a convergence criterion was met.  The
 * per-step work is the only difference between backends, so the control flow
 * lives here instead of being copied into each runner.
 */
template <class StepFn>
bool run_steps(core::Index max_steps, StepFn &&step)
{
    for (core::Index i = 0; i < max_steps; ++i) {
        if (!step())
            return false;
    }
    return true;
}

} // namespace opencal::pipeline
