#pragma once
// ============================================================================
//  block_halo_plan.hpp — representation-independent halo exchange plan
// ============================================================================
//
//  A block decomposition describes halos per lattice direction.  Many
//  directions share the same neighbour block and the same node lists when an
//  axis is not decomposed or when several directions cross the same face.
//  Sending one message per direction repeats identical work; the plan merges
//  those entries into one patch per (neighbour, source nodes, destination
//  nodes) group while keeping the original direction indices for diagnostics.
//
//  The plan is independent of the exchanged payload: the PDF and moment
//  representations only supply codecs that serialise their own state.

#include <OpenCAL/communication/mpi_block_info.hpp>
#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/domain/block_id.hpp>
#include <OpenCAL/domain/decomposition_topology.hpp>

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace opencal::communication
{
    /// One merged transfer unit between a source node list and a destination
    /// node list.  Cross-rank patches use the same local block on both sides;
    /// same-rank patches copy from the source block into the destination block.
    struct BlockHaloPatch
    {
        std::size_t source_block = 0;
        std::size_t destination_block = 0;
        domain::BlockId neighbor_block{};
        int neighbor_rank = -1;
        bool local = false;
        /// Lattice directions that collapsed into this patch, in ascending
        /// direction order.  Kept for diagnostics and tag selection.
        std::vector<int> directions;
        std::vector<core::Index> source_nodes;
        std::vector<core::Index> destination_nodes;
        /// Flow offset projected onto the local block's halo axes; only the
        /// cross-rank tag key uses it.
        core::LatticeIndex flow{};
    };

    /// Generate face-layer send and receive node lists for one lattice
    /// direction.  Row-major traversal order (z outer, y middle, x inner) is
    /// preserved because node list order is part of the wire payload layout.
    void append_halo_face_nodes(const domain::BlockDomain &block, LatticeTag lattice_tag,
                                int direction, std::vector<core::Index> &send_nodes,
                                std::vector<core::Index> &recv_nodes);

    /// Variant with the axes that actually cross into the neighbour block.
    /// A block can carry a halo on an axis without having a same-level
    /// neighbour on that axis (coarse/fine interface); diagonal directions
    /// must then keep the full extent on that axis instead of shrinking to a
    /// corner.
    void append_halo_face_nodes(const domain::BlockDomain &block, LatticeTag lattice_tag,
                                int direction, std::vector<core::Index> &send_nodes,
                                std::vector<core::Index> &recv_nodes,
                                const core::LatticeIndex &active_delta);

    class BlockHaloPlan
    {
      public:
        BlockHaloPlan() = default;

        /// Build a plan from per-block communication metadata.  Directional
        /// entries are validated against their block sizes, merged by
        /// neighbour and node lists, and split into cross-rank and same-rank
        /// patches.
        static BlockHaloPlan from_block_infos(const std::vector<MpiBlockInfo> &infos);

        /// Build a plan directly from the decomposition topology.  Neighbours
        /// are resolved by shifting a representative inner cell across every
        /// decomposed axis and looking up the owning block, which also covers
        /// edge and corner neighbours.
        static BlockHaloPlan from_topology(const domain::DecompositionTopology &topology,
                                           LatticeTag lattice_tag);

        const std::vector<BlockHaloPatch> &cross_rank_patches() const noexcept
        {
            return cross_rank_patches_;
        }

        const std::vector<BlockHaloPatch> &local_copy_patches() const noexcept
        {
            return local_copy_patches_;
        }

        const std::vector<domain::BlockId> &local_block_ids() const noexcept
        {
            return local_block_ids_;
        }

        std::size_t local_block_count() const noexcept
        {
            return local_block_ids_.size();
        }

        std::size_t message_count() const noexcept
        {
            return cross_rank_patches_.size();
        }

        std::size_t local_copy_count() const noexcept
        {
            return local_copy_patches_.size();
        }

        std::size_t deduplicated_directions() const noexcept
        {
            return deduplicated_directions_;
        }

        std::size_t skipped_self_halos() const noexcept
        {
            return skipped_self_halos_;
        }

        /// Verify that every same-rank patch references blocks owned by this
        /// rank and that its source block matches the declared neighbour.
        void validate_local_ownership(
            const std::vector<MpiBlockInfo> &infos,
            const std::unordered_map<domain::BlockId, std::size_t, domain::BlockIdHash>
                &id_to_local) const;

      private:
        friend class BlockHaloPlanBuilder;

        std::vector<domain::BlockId> local_block_ids_;
        std::vector<BlockHaloPatch> cross_rank_patches_;
        std::vector<BlockHaloPatch> local_copy_patches_;
        std::size_t deduplicated_directions_ = 0;
        std::size_t skipped_self_halos_ = 0;
    };

} // namespace opencal::communication
