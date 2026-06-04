#pragma once

#include <OpenCAL/core/types.hpp>

namespace opencal::lbm::core {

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
 */
class IObserver {
public:
    virtual ~IObserver() = default;

    /**
     * @brief Execute the observation logic.
     *
     * @param step  The current simulation step number (monotonic counter).
     * @param parity The parity AFTER the step completed (post-advance).
     *               Valid values: 0 or 1.
     */
    virtual void process(Index step, int parity) const = 0;
};

} // namespace opencal::lbm::core
