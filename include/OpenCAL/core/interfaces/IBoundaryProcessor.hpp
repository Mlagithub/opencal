#pragma once

#include <OpenCAL/core/types.hpp>

namespace opencal::lbm::core {

/**
 * @brief Base interface for all LBM boundary conditions.
 */
class IBoundaryProcessor {
public:
    virtual ~IBoundaryProcessor() = default;

    /**
     * @brief Apply the boundary conditions.
     *
     * In the Pull scheme, boundaries pre-fill the current parity in-place
     * before fluid nodes pull data from their neighbors.  The parity
     * parameter is the current time-step parity.
     *
     * @param parity The current time-step parity (0 or 1).
     */
    virtual void apply(int parity) = 0;
};

} // namespace opencal::lbm::core
