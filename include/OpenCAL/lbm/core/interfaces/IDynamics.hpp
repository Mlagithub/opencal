#pragma once

#include <OpenCAL/lbm/core/types.hpp>
#include <span>

namespace opencal::lbm::core {

/**
 * @brief Base interface for all LBM collision models (dynamics).
 */
class IDynamics {
public:
    virtual ~IDynamics() = default;

    /**
     * @brief Execute the collision and streaming operator on a batch of nodes.
     * 
     * @param indices The active nodes to process.
     * @param current_parity The parity of the current time step (0 or 1) for reading.
     *                       The operator must write to (1 - current_parity).
     */
    virtual void collide_and_stream_batch(std::span<const Index> indices, int current_parity) = 0;
};

} // namespace opencal::lbm::core
