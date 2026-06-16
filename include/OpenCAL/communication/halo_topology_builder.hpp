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
#include <OpenCAL/domain/block_forest.hpp>

#include <vector>

namespace opencal::communication {

// ============================================================================
//  HaloTopologyBuilder
// ============================================================================

class HaloTopologyBuilder {
public:
    /// Build MpiBlockInfo for all blocks.
    ///
    /// @param forest          BlockForest with full adjacency.
    /// @param rank_to_blocks  rank -> list of block_ids owned by that rank.
    /// @param max_lattice_directions  Q of the simulation lattice (27=D3Q27,
    ///                                19=D3Q19, 9=D2Q9).  Directions beyond Q
    ///                                are never iterated, preventing spurious
    ///                                halo entries for non-existent velocities.
    /// @return                One MpiBlockInfo per block, with communication_halos
    ///                        populated for cross-rank neighbours only.
    static std::vector<MpiBlockInfo> build(
        const domain::BlockForest& forest,
        const std::vector<std::vector<core::Index>>& rank_to_blocks,
        int max_lattice_directions = 27);

private:
    /// Identify send/recv node indices for a given block and lattice direction.
    /// The send layer is the outermost interior layer in that direction;
    /// the recv layer is the ghost layer the neighbour writes into.
    static void identify_face_nodes(
        const domain::BlockDomain& block,
        int direction,
        std::vector<core::Index>& out_send,
        std::vector<core::Index>& out_recv);

    /// Attempt to detect whether a face is a full rectangular slice.
    /// If so, populate the RegularFace descriptor for stride-based packing.
    //
    /// TODO(Phase 3): Implement regular-face detection.  Currently a no-op
    /// placeholder — all faces use explicit index lists.  When fluid fraction
    /// exceeds 99 % on a face, populate start_idx / stride_i / stride_j /
    /// count_i / count_j so that pack/unpack can use stride arithmetic
    /// instead of per-node index lookups (significant speedup for large faces).
    static void try_detect_regular_face(
        MpiBlockInfo::DirectionalHalo& halo,
        const domain::BlockDomain& block,
        int direction);
};

} // namespace opencal::communication
