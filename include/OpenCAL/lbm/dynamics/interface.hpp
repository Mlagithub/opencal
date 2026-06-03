#pragma once

#include <OpenCAL/lbm/core/types.hpp>
#include <span>

namespace opencal::lbm::dynamics {

/**
 * @brief Base interface for all LBM collision models.
 * 
 * To ensure maximum performance and avoid virtual function overhead in the hot path,
 * the interface operates on a batch of indices rather than a single cell.
 */
class IDynamics {
public:
    virtual ~IDynamics() = default;

    /**
     * @brief Execute the collision and stream operator on a batch of nodes.
     * 
     * @param indices The active nodes to process (e.g. from IndexLists::fluid()).
     * @param current_parity The parity of the current time step (0 or 1) for reading.
     *                       The operator must write to (1 - current_parity).
     */
    virtual void collide_and_stream_batch(std::span<const core::Index> indices, int current_parity) = 0;
};

} // namespace opencal::lbm::dynamics
