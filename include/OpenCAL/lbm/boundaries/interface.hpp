#pragma once

#include <OpenCAL/lbm/core/types.hpp>
#include <span>

namespace opencal::lbm::boundaries {

/**
 * @brief Base interface for all LBM boundary conditions.
 */
class IBoundaryProcessor {
public:
    virtual ~IBoundaryProcessor() = default;

    /**
     * @brief Process boundary conditions on a batch of nodes.
     * 
     * @param indices The nodes belonging to this boundary (e.g. from IndexLists).
     * @param current_parity The parity of the current time step (0 or 1).
     */
    virtual void process_batch(std::span<const core::Index> indices, int current_parity) = 0;
};

} // namespace opencal::lbm::boundaries
