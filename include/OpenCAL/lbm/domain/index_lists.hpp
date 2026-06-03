#pragma once

#include <OpenCAL/lbm/core/types.hpp>
#include <OpenCAL/lbm/domain/node_flags.hpp>
#include <vector>
#include <span>

namespace opencal::lbm::domain {

/**
 * @brief Organizes lattice node indices into contiguous lists based on their physics type.
 * 
 * This enables the engine to process physics using purely data-driven, branchless loops
 * over homogeneous index sets. 
 * E.g., `for(Index idx : lists.fluid()) { dynamics.collide(idx); }`
 */
class IndexLists {
public:
    void add_node(core::Index idx, NodeFlag flag) {
        switch (flag) {
            case NodeFlag::FLUID:
                fluid_indices_.push_back(idx);
                break;
            case NodeFlag::SOLID_BOUNCE_BACK:
                solid_bb_indices_.push_back(idx);
                break;
            case NodeFlag::INLET_ZOUHE:
                inlet_zouhe_indices_.push_back(idx);
                break;
            case NodeFlag::OUTLET_CONVECTIVE:
                outlet_indices_.push_back(idx);
                break;
        }
    }

    std::span<const core::Index> fluid() const { return fluid_indices_; }
    std::span<const core::Index> solid_bounce_back() const { return solid_bb_indices_; }
    std::span<const core::Index> inlet_zouhe() const { return inlet_zouhe_indices_; }
    std::span<const core::Index> outlet_convective() const { return outlet_indices_; }

    void clear() {
        fluid_indices_.clear();
        solid_bb_indices_.clear();
        inlet_zouhe_indices_.clear();
        outlet_indices_.clear();
    }

private:
    std::vector<core::Index> fluid_indices_;
    std::vector<core::Index> solid_bb_indices_;
    std::vector<core::Index> inlet_zouhe_indices_;
    std::vector<core::Index> outlet_indices_;
};

} // namespace opencal::lbm::domain
