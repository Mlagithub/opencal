#pragma once

#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/flag_field.hpp>

#include <array>
#include <vector>

namespace opencal::domain
{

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
    class IndexLists
    {
      public:
        static constexpr size_t NUM_FLAGS = static_cast<size_t>(NodeFlag::COUNT);

        IndexLists()
        {
            for (auto &list : lists_by_flag_)
            {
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
        void add_node(core::Index idx, NodeFlag flag)
        {
            auto id = static_cast<size_t>(flag);
            ASSERT_INDEX_IN(id, NUM_FLAGS);
            lists_by_flag_[id].push_back(idx);
        }

        // =========================================================================
        // Query
        // =========================================================================

        /// Get the list of all nodes with the given flag.
        core::span<const core::Index> get_nodes(NodeFlag flag) const
        {
            auto id = static_cast<size_t>(flag);
            ASSERT_INDEX_IN(id, NUM_FLAGS);
            const auto &vec = lists_by_flag_[id];
            return {vec.data(), vec.size()};
        }

        /// Convenience: all FLUID nodes (inner + outer).
        core::span<const core::Index> fluid() const
        {
            return get_nodes(NodeFlag::FLUID);
        }

        /// Convenience: all solid bounce-back nodes.
        core::span<const core::Index> solid_bounce_back() const
        {
            return get_nodes(NodeFlag::SOLID_BOUNCE_BACK);
        }

        /// Convenience: velocity inlet nodes.
        core::span<const core::Index> inlet_velocity() const
        {
            return get_nodes(NodeFlag::INLET_VELOCITY);
        }

        /// Convenience: outlet nodes.
        core::span<const core::Index> outlet() const
        {
            return get_nodes(NodeFlag::OUTLET);
        }

        // =========================================================================
        // Inner / outer fluid split
        // =========================================================================
        //
        // Inner / outer splitting is performed by GridClassifier::build_inner_outer
        // (src/domain/grid_classifier.cpp).  The result is pushed into IndexLists via
        // set_inner_outer().

        /// Inner FLUID nodes: all Q neighbors guaranteed in-bounds.
        core::span<const core::Index> inner_nodes() const
        {
            return {inner_list_.data(), inner_list_.size()};
        }

        /// Outer FLUID nodes: at least one neighbor out of bounds.
        core::span<const core::Index> outer_nodes() const
        {
            return {outer_list_.data(), outer_list_.size()};
        }

        // =========================================================================
        // Management
        // =========================================================================

        /// Directly set the inner / outer lists (used by GridClassifier::build_inner_outer).
        void set_inner_outer(std::vector<core::Index> inner, std::vector<core::Index> outer)
        {
            inner_list_ = std::move(inner);
            outer_list_ = std::move(outer);
        }

        /// Clear all lists.
        void clear()
        {
            for (auto &list : lists_by_flag_)
            {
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

} // namespace opencal::domain
