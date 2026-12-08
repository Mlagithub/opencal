#pragma once
// ============================================================================
//  cut_link_index.hpp — CSR view of cut links grouped by fluid node
// ============================================================================
//
//  Wall correction walks every cut link once per step.  A flat list is enough
//  for that, but kernels that process one fluid node (GPU threads, MPI ghost
//  rows, per-node force accumulation) need the subset of links that end on
//  that node without scanning the whole list.
//
//  Grouping the link indices by fluid node gives that lookup in O(1) with two
//  arrays: `offsets` marks where a node's links start and `link_ids` holds
//  indices into the original link list.  Solid nodes simply have an empty
//  range, so no node -> fluid compact mapping is required and the structure
//  stays index-compatible with the flag field.
//
//  The source link list is not copied.  Keep it alive while the index is in
//  use, and rebuild the index whenever the link list changes.

#include <OpenCAL/core/geometry_data/surface_data.hpp>
#include <OpenCAL/core/types.hpp>

#include <stdexcept>
#include <vector>

namespace opencal::core
{

    struct CutLinkIndex
    {
        /// offsets[n] .. offsets[n + 1] select the links ending on node n.
        std::vector<Index> offsets;
        /// Indices into the source link list, grouped by target fluid node.
        std::vector<Index> link_ids;

        /// Links ending on node n.
        span<const Index> links_of(Index n) const
        {
            return span<const Index>(link_ids.data() + offsets[n],
                                     offsets[n + 1] - offsets[n]);
        }

        Index num_nodes() const { return offsets.empty() ? 0 : offsets.size() - 1; }
        Index num_links() const { return link_ids.size(); }
    };

    /// Build the CSR index for `links`, which must reference fluid nodes in
    /// [0, num_nodes).
    inline CutLinkIndex build_cut_link_index(Index num_nodes,
                                             span<const SurfaceData> links)
    {
        CutLinkIndex index;
        index.offsets.assign(num_nodes + 1, Index{0});

        for (const SurfaceData &link : links)
        {
            if (link.fluid_idx >= num_nodes)
                throw std::out_of_range("cut link fluid_idx outside the grid");
            ++index.offsets[link.fluid_idx + 1];
        }

        // Prefix sum turns per-node counts into start offsets.
        for (Index n = 0; n < num_nodes; ++n)
            index.offsets[n + 1] += index.offsets[n];

        index.link_ids.resize(links.size());
        std::vector<Index> cursor(index.offsets.begin(), index.offsets.end() - 1);
        for (Index l = 0; l < links.size(); ++l)
            index.link_ids[cursor[links[l].fluid_idx]++] = l;

        return index;
    }

} // namespace opencal::core
