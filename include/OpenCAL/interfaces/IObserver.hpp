#pragma once

#include <OpenCAL/core/sampling_domain.hpp>
#include <OpenCAL/core/types.hpp>

namespace opencal::pipeline
{
    struct ObserverFactoryArgs;
}

namespace opencal::core
{

    /**
     * @brief Base interface for all read-only in-situ observers and analysis probes.
     *
     * Observers are executed periodically during the simulation to sample data,
     * calculate macroscopic integrals (like drag/lift), or record time series.
     *
     * @note The `const` qualifier on process() enforces read-only semantics at
     *       compile time — an Observer that modifies simulation state will not
     *       compile.  I/O side-effects (e.g. writing to std::ofstream) are
     *       accommodated via `mutable` members.
     *
     * @note The `parity` parameter is provided by the Scheduler so that
     *       subclasses never need to guess the active parity from `step`.
     *
     * ## Two-phase initialization
     *
     * Observers are constructed via `core::Registry` (default constructor) and
     * then configured by calling `configure(args)`.  Concrete observers derive
     * from `observers::ObserverBase`, which owns the generic scheduling state
     * (interval, output path) and forwards `configure()` to
     * `configure_impl()` so each subclass only extracts its private parameters.
     */
    class IObserver
    {
      public:
        virtual ~IObserver() = default;

        /// Get the execution interval.
        virtual Index interval() const = 0;

        /// Set the execution interval.
        virtual void set_interval(Index inv) = 0;

        /// Determine if the observer should execute at the given step.
        /// The default implementation in ObserverBase executes when `step` is a
        /// multiple of `interval()`; subclasses can override for arbitrary
        /// condition-based execution.
        virtual bool should_execute(Index step) const = 0;

        /**
         * @brief Execute the observation logic.
         *
         * @param step  The current simulation step number (monotonic counter).
         * @param parity The parity AFTER the step completed (post-advance).
         *               Valid values: 0 or 1.
         */
        virtual void process(Index step, int parity) const = 0;

        /// Two-phase initialization: called after default construction to
        /// supply compilation-context parameters (interval, output_path,
        /// macro/pdfs pointers, grid dimensions, etc.).
        /// Default no-op — concrete observers derive from ObserverBase, whose
        /// final implementation parses the generic keys and calls
        /// `configure_impl()`.
        virtual void configure(const pipeline::ObserverFactoryArgs & /*args*/)
        {
        }

        /// Return true if this observer needs host-side macro fields (rho, u)
        /// to be up-to-date before process() is called.
        /// The driver evaluates this for the observers scheduled on a step and
        /// runs the pre-observer host fetch only if one of them asks for it.
        /// Default: true (conservative — works with CPU and GPU backends).
        virtual bool needs_host_macro() const
        {
            return true;
        }

        /// Return true if this observer needs host-side PDF fields to be
        /// up-to-date before process() is called.
        /// Default: false (most observers only read macro fields).
        virtual bool needs_host_pdf() const
        {
            return false;
        }

        /// Declare the minimal host-side data footprint this observer reads.
        ///
        /// Defaults to FullField whenever `needs_host_macro()` is true so
        /// existing observers remain correct without overriding this method.
        virtual SamplingRequest sampling_request() const
        {
            return SamplingRequest{
                needs_host_macro() ? SamplingKind::FullField : SamplingKind::None, {}, 0, 0, 0, 0};
        }

        /// End-of-run hook for observers that accumulate across steps.
        ///
        /// Called once by the Simulation before the I/O queue is drained, never
        /// from a destructor: a destructor cannot report failures and may run
        /// after the output directory or the queue is gone.  Implementations must
        /// be idempotent, and must not touch simulation state.
        virtual void finalize()
        {
        }
    };

} // namespace opencal::core
