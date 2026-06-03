#pragma once

#include <OpenCAL/lbm/domain/block.hpp>
#include <vector>
#include <memory>

namespace opencal::lbm::domain {

/**
 * @brief Manages structured block decomposition topologies.
 * 
 * Supports multi-block / Octree grid management abstractions.
 */
class BlockForest {
public:
    BlockForest() = default;

    /**
     * @brief Adds a block to the forest hierarchy.
     */
    void add_block(core::Index id, core::Index nx, core::Index ny, core::Index nz = 1) {
        blocks_.push_back(std::make_shared<BlockDomain>(id, nx, ny, nz));
    }

    /**
     * @brief Retrieves all active grid blocks.
     */
    const std::vector<std::shared_ptr<BlockDomain>>& blocks() const {
        return blocks_;
    }

private:
    std::vector<std::shared_ptr<BlockDomain>> blocks_;
};

} // namespace opencal::lbm::domain
