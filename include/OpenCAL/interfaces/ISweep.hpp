#pragma once

#include <OpenCAL/core/types.hpp>
#include <cstdint>

namespace opencal::core {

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

    /// Stability error mask from the underlying dynamics (0 if not a collision sweep).
    virtual uint64_t last_error_mask() const { return 0; }
};

} // namespace opencal::core
