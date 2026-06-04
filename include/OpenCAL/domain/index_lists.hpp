#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <vector>
#include <array>
#include <span>
#include <cassert>

namespace opencal::lbm::domain {

/**
 * @brief Organizes lattice node indices into contiguous lists grouped by
 *        NodeFlag, enabling data-driven branchless execution.
 *
 * FLUID nodes are further split into inner (all Q neighbors in-bounds)
 * and outer (some neighbors out-of-bounds) lists so the Scheduler can
 * route them to the fast (NeighborOffsets) and safe (neighbor_index)
 * collision paths respectively.
 *
 * The internal storage is std::array<vector<Index>, NodeFlag::COUNT>,
 * automatically sized at compile time via the COUNT sentinel.
 */
class IndexLists {
public:
    static constexpr size_t NUM_FLAGS = static_cast<size_t>(core::NodeFlag::COUNT);

    IndexLists() {
        for (auto& list : lists_by_flag_) {
            list.clear();
        }
    }

    // =========================================================================
    // Population
    // =========================================================================

    /**
     * @brief Register a node under a specific flag type.
     *
     * A node may appear in multiple lists (e.g. a corner node that is
     * both FLUID and adjacent to a boundary).  Callers should add it
     * to each relevant list.
     */
    void add_node(core::Index idx, core::NodeFlag flag) {
        auto id = static_cast<size_t>(flag);
        assert(id < NUM_FLAGS && "NodeFlag value out of range");
        lists_by_flag_[id].push_back(idx);
    }

    // =========================================================================
    // Query
    // =========================================================================

    /// Get the list of all nodes with the given flag.
    std::span<const core::Index> get_nodes(core::NodeFlag flag) const {
        auto id = static_cast<size_t>(flag);
        assert(id < NUM_FLAGS);
        return lists_by_flag_[id];
    }

    /// Convenience: all FLUID nodes (inner + outer).
    std::span<const core::Index> fluid() const {
        return get_nodes(core::NodeFlag::FLUID);
    }

    /// Convenience: all solid bounce-back nodes.
    std::span<const core::Index> solid_bounce_back() const {
        return get_nodes(core::NodeFlag::SOLID_BOUNCE_BACK);
    }

    /// Convenience: velocity inlet nodes.
    std::span<const core::Index> inlet_velocity() const {
        return get_nodes(core::NodeFlag::INLET_VELOCITY);
    }

    /// Convenience: outlet nodes.
    std::span<const core::Index> outlet() const {
        return get_nodes(core::NodeFlag::OUTLET);
    }

    // =========================================================================
    // Inner / outer fluid split
    // =========================================================================

    /**
     * @brief Split the FLUID list into inner (all Q neighbors in-bounds)
     *        and outer (some neighbors out-of-bounds) sub-lists.
     *
     * Must be called once after all nodes have been added, and before
     * the Scheduler starts consuming the lists.  Requires grid dimensions.
     *
     * Complexity: O(|FLUID| × Q).  For typical 3D blocks, |FLUID| is
     * ~90% of N³ and this is a cold-path initialization cost.
     */
    void build_inner_outer(core::Index Nx, core::Index Ny, core::Index Nz) {
        inner_list_.clear();
        outer_list_.clear();

        // We need Lattice direction info.  Since this is a non-template class,
        // we use a helper that the caller invokes per Lattice type.
        // For now, reserve space and provide a template build method.
        inner_list_.reserve(lists_by_flag_[static_cast<size_t>(core::NodeFlag::FLUID)].size());
        outer_list_.reserve(lists_by_flag_[static_cast<size_t>(core::NodeFlag::FLUID)].size() / 10);
    }

    /**
     * @brief Template method: split FLUID nodes using lattice direction info.
     *
     * Call as: index_lists.build_inner_outer<D2Q9>(Nx, Ny);
     */
    template <typename Lattice>
    void build_inner_outer_lattice(core::Index Nx, core::Index Ny,
                                   core::Index Nz = 1) {
        inner_list_.clear();
        outer_list_.clear();

        const auto& fluid = lists_by_flag_[static_cast<size_t>(core::NodeFlag::FLUID)];
        inner_list_.reserve(fluid.size());
        outer_list_.reserve(fluid.size() / 10);

        for (core::Index idx : fluid) {
            bool all_in_bounds = true;

            // Compute coordinates once
            core::Index x, y, z = 0;
            if constexpr (Lattice::D == 2) {
                x = idx % Nx;
                y = idx / Nx;
            } else {
                core::Index plane = Nx * Ny;
                z = idx / plane;
                core::Index rem = idx % plane;
                y = rem / Nx;
                x = rem % Nx;
            }

            for (int i = 0; i < Lattice::Q; ++i) {
                int nx = static_cast<int>(x) + Lattice::cx[i];
                int ny = static_cast<int>(y) + Lattice::cy[i];

                if (nx < 0 || nx >= static_cast<int>(Nx) ||
                    ny < 0 || ny >= static_cast<int>(Ny)) {
                    all_in_bounds = false;
                    break;
                }

                if constexpr (Lattice::D >= 3) {
                    int nz = static_cast<int>(z) + Lattice::cz[i];
                    if (nz < 0 || nz >= static_cast<int>(Nz)) {
                        all_in_bounds = false;
                        break;
                    }
                }
            }

            if (all_in_bounds) {
                inner_list_.push_back(idx);
            } else {
                outer_list_.push_back(idx);
            }
        }
    }

    /// Inner FLUID nodes: all Q neighbors guaranteed in-bounds.
    std::span<const core::Index> inner_nodes() const { return inner_list_; }

    /// Outer FLUID nodes: at least one neighbor out of bounds.
    std::span<const core::Index> outer_nodes() const { return outer_list_; }

    // =========================================================================
    // Management
    // =========================================================================

    /// Clear all lists.
    void clear() {
        for (auto& list : lists_by_flag_) {
            list.clear();
        }
        inner_list_.clear();
        outer_list_.clear();
    }

private:
    /// Per-NodeFlag index lists.  Size fixed at compile time via COUNT.
    std::array<std::vector<core::Index>, NUM_FLAGS> lists_by_flag_;

    /// Inner / outer FLUID split (populated by build_inner_outer_lattice).
    std::vector<core::Index> inner_list_;
    std::vector<core::Index> outer_list_;
};

} // namespace opencal::lbm::domain
