#pragma once

#include <OpenCAL/lbm/core/types.hpp>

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
     * @param next_parity The parity of the target step being computed (where post-stream populations are written).
     */
    virtual void apply(int next_parity) = 0;
};

} // namespace opencal::lbm::core
