#pragma once

#include <OpenCAL/lbm/core/types.hpp>

namespace opencal::lbm::core {

/**
 * @brief Base interface for all execution units (Sweeps) in the LBM pipeline.
 */
class ISweep {
public:
    virtual ~ISweep() = default;

    /**
     * @brief Execute the sweep.
     * 
     * @param current_parity The parity of the current time step (0 or 1). 
     *                       Read from this parity, write to (1 - current_parity).
     * @param step The current simulation step number.
     */
    virtual void execute(int current_parity, Index step) = 0;
};

} // namespace opencal::lbm::core
