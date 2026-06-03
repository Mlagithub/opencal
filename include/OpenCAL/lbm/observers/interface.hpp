#pragma once

#include <OpenCAL/lbm/core/types.hpp>

namespace opencal::lbm::observers {

/**
 * @brief Base interface for all in-situ observers and analysis probes.
 * 
 * Observers are executed periodically during the simulation to sample data,
 * calculate macroscopic integrals (like drag/lift), or record time series.
 */
class IObserver {
public:
    virtual ~IObserver() = default;

    /**
     * @brief Execute the observation logic.
     * 
     * @param step The current simulation step.
     */
    virtual void process(core::Index step) = 0;
};

} // namespace opencal::lbm::observers
