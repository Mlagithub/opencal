#pragma once
// ============================================================================
//  halo_topology_builder.hpp — Analyse BlockForest adjacency -> MpiBlockInfo
// ============================================================================
//
//  HaloTopologyBuilder walks the BlockForest adjacency table and produces a
//  vector of MpiBlockInfo, one per block.  For every adjacency entry that
//  crosses a rank boundary, it constructs a DirectionalHalo containing the
//  local send/recv node-index lists.
//
//  Face nodes are identified by examining the layer of interior nodes
//  adjacent to the ghost layer in the given lattice direction.  The send
//  nodes are the ones whose data must be packed; the recv nodes are the
//  ghost-layer slots that will be filled from the neighbour's data.

#include <OpenCAL/communication/mpi_block_info.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/domain/block_forest.hpp>

#include <optional>
#include <vector>

namespace opencal::communication
{

    // ============================================================================
    //  HaloTopologyBuilder
    // ============================================================================

    class HaloTopologyBuilder
    {
      public:
        /// Build MpiBlockInfo for all blocks.
        ///
        /// @param forest          BlockForest with full adjacency.
        /// @param rank_to_blocks  rank -> list of block_ids owned by that rank.
        /// @param lattice_tag     Specific lattice tag of the simulation (e.g. LatticeTag::D2Q9).
        /// @param local_rank      When set, only the blocks owned by this rank get
        ///                        halo node lists; every other block keeps its
        ///                        geometry and owner rank but no send/recv lists.
        ///                        The lists are proportional to the global block
        ///                        count otherwise, which puts the whole domain's
        ///                        halo tables into every rank's memory.  Consumers
        ///                        that need remote geometry (snapshot layout, naming)
        ///                        read only the block fields.  Unset means every
        ///                        block is enumerated, which is what single-process
        ///                        callers and tests of the adjacency logic want.
        /// @return                One MpiBlockInfo per block, with communication_halos
        ///                        populated for cross-rank neighbours only.
        static std::vector<MpiBlockInfo> build(
            const domain::BlockForest &forest,
            const std::vector<std::vector<core::Index>> &rank_to_blocks, LatticeTag lattice_tag,
            std::optional<int> local_rank = std::nullopt);

      private:
        /// Identify send/recv node indices for a given block and lattice direction.
        /// The send layer is the outermost interior layer in that direction;
        /// the recv layer is the ghost layer the neighbour writes into.
        static void identify_face_nodes(const domain::BlockDomain &block, LatticeTag lattice_tag,
                                        int direction, std::vector<core::Index> &out_send,
                                        std::vector<core::Index> &out_recv);
    };

} // namespace opencal::communication
