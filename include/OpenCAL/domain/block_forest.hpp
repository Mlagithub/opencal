#pragma once

#include <OpenCAL/domain/block.hpp>
#include <vector>
#include <memory>
#include <unordered_map>
#include <map>
#include <utility>

namespace opencal::domain {

class BlockForest {
public:
    BlockForest() = default;

    void add_block(core::Index id, core::Index nx, core::Index ny, core::Index nz = 1,
                   int halo_radius = 1) {
        blocks_.push_back(std::make_shared<BlockDomain>(id, nx, ny, nz, halo_radius));
    }
    void add_block(std::shared_ptr<BlockDomain> block) {
        blocks_.push_back(std::move(block));
    }

    const std::vector<std::shared_ptr<BlockDomain>>& blocks() const { return blocks_; }
    size_t num_blocks() const { return blocks_.size(); }

    // --- Global offsets (set by DomainDecomposer, consumed by HaloTopologyBuilder) ---

    void set_global_offset(core::Index block_id,
                           core::Index ox, core::Index oy, core::Index oz) {
        global_offsets_[block_id] = {ox, oy, oz};
    }

    struct Offset { core::Index x = 0, y = 0, z = 0; };
    Offset global_offset(core::Index block_id) const {
        auto it = global_offsets_.find(block_id);
        return (it != global_offsets_.end()) ? it->second : Offset{};
    }

    // --- Inter-block adjacency (for communication) ---
    /// Set neighbor block in a given lattice direction.
    /// direction: lattice velocity index (0..Q-1)
    void set_neighbor(core::Index block_id, int direction, core::Index neighbor_id) {
        adjacency_[{block_id, direction}] = neighbor_id;
    }

    /// Get neighbor block in a given direction, or -1 if none (domain boundary).
    core::Index get_neighbor_block(core::Index block_id, int direction) const {
        auto it = adjacency_.find({block_id, direction});
        return (it != adjacency_.end()) ? it->second : static_cast<core::Index>(-1);
    }

    // --- Octree hierarchy (reserved for AMR) ---
    void set_parent(core::Index child_id, core::Index parent_id) {
        parent_[child_id] = parent_id;
    }
    core::Index parent(core::Index child_id) const {
        auto it = parent_.find(child_id);
        return (it != parent_.end()) ? it->second : static_cast<core::Index>(-1);
    }

    void add_child(core::Index parent_id, core::Index child_id) {
        children_[parent_id].push_back(child_id);
    }
    const std::vector<core::Index>& children(core::Index parent_id) const {
        static const std::vector<core::Index> empty;
        auto it = children_.find(parent_id);
        return (it != children_.end()) ? it->second : empty;
    }

private:
    std::vector<std::shared_ptr<BlockDomain>> blocks_;

    // direction -> neighbor block id
    std::map<std::pair<core::Index, int>, core::Index> adjacency_;

    // Octree relationships
    std::unordered_map<core::Index, core::Index> parent_;
    std::unordered_map<core::Index, std::vector<core::Index>> children_;

    // Per-block global origin (inner-grid offset within the full domain)
    std::unordered_map<core::Index, Offset> global_offsets_;
};

} // namespace opencal::domain
