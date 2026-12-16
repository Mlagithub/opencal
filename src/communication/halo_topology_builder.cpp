// ============================================================================
//  halo_topology_builder.cpp — Face-node identification from BlockForest adjacency
// ============================================================================

#include <OpenCAL/communication/halo_topology_builder.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/io/logger.hpp>

#include <algorithm>
#include <unordered_map>

namespace opencal::communication {

// Direction -> Cartesian offset mapping is provided by
// get_lattice_offset() in core/lattice_defs.hpp, which dispatches
// on the concrete lattice type to return the correct offsets.

// ============================================================================
//  identify_face_nodes
// ============================================================================

void HaloTopologyBuilder::identify_face_nodes(
    const domain::BlockDomain& block,
    LatticeTag lattice_tag,
    int direction,
    std::vector<core::Index>& out_send,
    std::vector<core::Index>& out_recv)
{
    auto off = get_lattice_offset(lattice_tag, direction);
    if (off.dx == 0 && off.dy == 0 && off.dz == 0)
        return;  // rest particle — no face

    const core::Index Nx = block.nx();
    const core::Index Ny = block.ny();

    // Delegate face-layer range computation to BlockDomain
    auto fe = block.face_extent(off.dx, off.dy, off.dz);

    core::Index face_nodes =
        (fe.sx_end - fe.sx_beg) * (fe.sy_end - fe.sy_beg) * (fe.sz_end - fe.sz_beg);
    out_send.reserve(out_send.size() + face_nodes);
    out_recv.reserve(out_recv.size() + face_nodes);

    // Row-major traversal: z -> y -> x
    for (core::Index iz = fe.sz_beg; iz < fe.sz_end; ++iz)
        for (core::Index iy = fe.sy_beg; iy < fe.sy_end; ++iy)
            for (core::Index ix = fe.sx_beg; ix < fe.sx_end; ++ix)
                out_send.push_back(domain::BlockDomain::coord_to_index_static(ix, iy, iz, Nx, Ny));

    for (core::Index iz = fe.rz_beg; iz < fe.rz_end; ++iz)
        for (core::Index iy = fe.ry_beg; iy < fe.ry_end; ++iy)
            for (core::Index ix = fe.rx_beg; ix < fe.rx_end; ++ix)
                out_recv.push_back(domain::BlockDomain::coord_to_index_static(ix, iy, iz, Nx, Ny));
}

// ============================================================================
//  try_detect_regular_face
// ============================================================================
//
// TODO(Phase 3): Implement regular-face detection.  When fluid fraction on a
// face exceeds 99 %, populate the RegularFace descriptor so that pack/unpack
// can use stride arithmetic instead of per-node index lookups.  This is a
// performance optimisation for large uniform faces — the current explicit
// index-list approach is correct but slower.
//
// Parameters (currently unused):
//   halo    — the DirectionalHalo to populate with regular_face if detected
//   block   — the source BlockDomain
//   direction — lattice velocity index

void HaloTopologyBuilder::try_detect_regular_face(
    MpiBlockInfo::DirectionalHalo& halo,
    const domain::BlockDomain& block,
    int direction)
{
    // Phase 1: explicit index lists only.  Regular-face stride optimisation
    // is deferred to Phase 3.
    (void)halo;
    (void)block;
    (void)direction;
    halo.is_regular_face = false;
}

// ============================================================================
//  build
// ============================================================================

std::vector<MpiBlockInfo> HaloTopologyBuilder::build(
    const domain::BlockForest& forest,
    const std::vector<std::vector<core::Index>>& rank_to_blocks,
    LatticeTag lattice_tag)
{
    int max_lattice_directions = lattice_q(lattice_tag);

    // Build block_id -> owner_rank lookup
    std::unordered_map<core::Index, int> block_to_rank;
    for (int r = 0; r < static_cast<int>(rank_to_blocks.size()); ++r)
        for (core::Index bid : rank_to_blocks[static_cast<std::size_t>(r)])
            block_to_rank[bid] = r;

    const auto& blocks = forest.blocks();
    std::vector<MpiBlockInfo> result;
    result.reserve(blocks.size());

    for (auto& b : blocks) {
        MpiBlockInfo info{*b, block_to_rank.at(b->block_id()), {}};
        info.lattice_tag = lattice_tag;  // single source of truth for halo direction interpretation

        // Iterate over lattice directions up to the Q.
        for (int dir = 0; dir < max_lattice_directions; ++dir) {
            // Map the lattice direction to D3Q27 index to query neighbor in forest
            auto off = get_lattice_offset(lattice_tag, dir);
            int d3q27_dir = cartesian_to_d3q27_dir(off.dx, off.dy, off.dz);

            core::Index neighbor = static_cast<core::Index>(-1);
            if (d3q27_dir >= 0) {
                neighbor = forest.get_neighbor_block(b->block_id(), d3q27_dir);
            }

            if (neighbor == static_cast<core::Index>(-1))
                continue;  // domain boundary — handled by physical BCs

            auto nbr_it = block_to_rank.find(neighbor);
            if (nbr_it == block_to_rank.end())
                continue;  // shouldn't happen

            int nbr_rank = nbr_it->second;

            MpiBlockInfo::DirectionalHalo halo;
            halo.direction      = dir;
            halo.neighbor_block = neighbor;
            halo.neighbor_rank  = nbr_rank;

            // Identify send/recv nodes for this direction
            identify_face_nodes(*b, lattice_tag, dir, halo.send_nodes, halo.recv_nodes);

            // Try regular-face optimisation (deferred to Phase 3)
            try_detect_regular_face(halo, *b, dir);

            // Check for AMR resolution ratio via octree.
            // resolution_ratio = neighbor_resolution / my_resolution,
            // stored as a rational pair (numerator, denominator).
            core::Index parent_id = forest.parent_id_of(b->block_id());
            if (parent_id == neighbor) {
                // I am a child of the neighbour -> neighbour is COARSER.
                // neighbor_res / my_res = coarse / fine = 1/2.
                halo.resolution_ratio = 1;
                halo.resolution_denom = 2;
            } else {
                const auto& children = forest.child_ids_of(b->block_id());
                if (std::find(children.begin(), children.end(), neighbor)
                    != children.end()) {
                    // I am the parent -> neighbour is FINER.
                    // neighbor_res / my_res = fine / coarse = 2/1.
                    halo.resolution_ratio = 2;
                    halo.resolution_denom = 1;
                } else {
                    // Same resolution.
                    halo.resolution_ratio = 1;
                    halo.resolution_denom = 1;
                }
            }

            // 跨 rank 的方向走通信；同 rank 的邻居留在 local_halos 里，由
            // 交换器在内存中直接拷贝——一个 rank 多块时这些 ghost 层同样要填。
            if (nbr_rank != info.owner_rank)
                info.communication_halos[dir] = std::move(halo);
            else
                info.local_halos[dir] = std::move(halo);
        }

        result.push_back(std::move(info));
    }

    OPENCAL_DEBUG("HaloTopologyBuilder: built ", result.size(),
                  " MpiBlockInfo entries");
    return result;
}

} // namespace opencal::communication
