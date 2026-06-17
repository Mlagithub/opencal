#pragma once

#include <OpenCAL/core/types.hpp>

namespace opencal::pipeline {
struct ObserverFactoryArgs;
}

namespace opencal::core {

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
 * Observers are constructed via `ComponentFactory<IObserver>` (default
 * constructor) and then configured by calling `configure(args)`.  Each
 * subclass overrides `configure()` to extract the parameters it needs
 * from the bundled `ObserverFactoryArgs` struct.  This eliminates the
 * per-observer config struct hierarchy and the corresponding if-else
 * chain in `compile_observers()`.
 */
class IObserver {
protected:
    Index interval_ = 1;

public:
    virtual ~IObserver() = default;

    /// Get the execution interval.
    virtual Index interval() const { return interval_; }

    /// Set the execution interval.
    virtual void set_interval(Index inv) { interval_ = inv; }

    /// Determine if the observer should execute at the given step.
    /// Default implementation: executes if step is a multiple of interval().
    /// Subclasses can override this for arbitrary condition-based execution.
    virtual bool should_execute(Index step) const {
        return interval_ > 0 && (step % interval_ == 0);
    }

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
    /// Default no-op — subclasses override to extract what they need.
    virtual void configure(const pipeline::ObserverFactoryArgs& /*args*/) {}

    /// Return true if this observer needs host-side macro fields (rho, u)
    /// to be up-to-date before process() is called.
    /// Default: true (conservative — works with CPU and GPU backends).
    virtual bool needs_host_macro() const { return true; }

    /// Return true if this observer needs host-side PDF fields to be
    /// up-to-date before process() is called.
    /// Default: false (most observers only read macro fields).
    virtual bool needs_host_pdf() const { return false; }
};

} // namespace opencal::core
