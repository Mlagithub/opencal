#pragma once

#include <OpenCAL/lbm/core/types.hpp>
#include <OpenCAL/lbm/core/geometry_data/node_flags.hpp>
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
    void add_node(core::Index idx, core::NodeFlag flag) {
        switch (flag) {
            case core::NodeFlag::FLUID:
                add_node_material(idx, 1);
                break;
            case core::NodeFlag::SOLID_BOUNCE_BACK:
                add_node_material(idx, 2);
                break;
            case core::NodeFlag::INLET_ZOUHE:
                add_node_material(idx, 3);
                break;
            case core::NodeFlag::OUTLET_CONVECTIVE:
                add_node_material(idx, 4);
                break;
        }
    }

    void add_node_material(core::Index idx, uint8_t material_id) {
        if (material_indices_.size() <= material_id) {
            material_indices_.resize(material_id + 1);
        }
        material_indices_[material_id].push_back(idx);
    }

    // For backwards compatibility
    std::span<const core::Index> fluid() const { return get_material(1); }
    std::span<const core::Index> solid_bounce_back() const { return get_material(2); }
    std::span<const core::Index> inlet_zouhe() const { return get_material(3); }
    std::span<const core::Index> outlet_convective() const { return get_material(4); }

    std::span<const core::Index> get_material(uint8_t material_id) const {
        if (material_id < material_indices_.size()) {
            return material_indices_[material_id];
        }
        return {};
    }

    void clear() {
        material_indices_.clear();
    }

private:
    std::vector<std::vector<core::Index>> material_indices_;
};

} // namespace opencal::lbm::domain
