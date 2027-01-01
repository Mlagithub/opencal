#pragma once
// ============================================================================
//  IConvergenceMonitor.hpp — termination inputs read by the driver
// ============================================================================
//
//  The driver owns the converged/diverged decision but must not know the
//  concrete observer implementations that produce it.  Observers implement
//  this small contract; the pipeline registers them on the driver through the
//  interface so the assembly layer stays below observers/.

namespace opencal::core
{

    class IConvergenceMonitor
    {
      public:
        virtual ~IConvergenceMonitor() = default;

        /// Whether the monitor's convergence criterion has been met.
        virtual bool has_converged() const = 0;

        /// Whether numerical blowup was detected.  Monitors that only track a
        /// convergence metric keep the default (never diverged).
        virtual bool has_diverged() const
        {
            return false;
        }
    };

} // namespace opencal::core
