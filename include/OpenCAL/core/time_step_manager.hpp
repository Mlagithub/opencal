#pragma once

#include <OpenCAL/core/types.hpp>

namespace opencal::pipeline
{

    /**
     * @brief Manages time-step state — parity toggle and monotonic step counter.
     *
     * Extracted from Scheduler to separate time-state management from sweep
     * orchestration.  The Scheduler holds a reference to a TimeStepManager
     * and calls advance() once per completed time step.
     */
    class TimeStepManager
    {
      public:
        TimeStepManager() : current_parity_(0), step_(0)
        {
        }

        /// Current time-step parity (0 or 1).
        int parity() const
        {
            return current_parity_;
        }

        /// Monotonic step counter.
        core::Index step() const
        {
            return step_;
        }

        /// Flip parity and increment the step counter.
        void advance()
        {
            current_parity_ = 1 - current_parity_;
            ++step_;
        }

        /// O(1) restore from checkpoint (avoids O(step) advance loop).
        void set_step(core::Index step, int parity)
        {
            step_ = step;
            current_parity_ = parity;
        }

      private:
        int current_parity_;
        core::Index step_;
    };

} // namespace opencal::pipeline
