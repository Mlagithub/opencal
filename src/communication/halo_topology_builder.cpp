// ============================================================================
//  halo_topology_builder.cpp — Face-node identification from BlockForest adjacency
// ============================================================================

#include <OpenCAL/communication/halo_topology_builder.hpp>
#include <OpenCAL/domain/block_domain_extras.hpp>
#include <OpenCAL/io/logger.hpp>

#include <algorithm>
#include <unordered_map>

namespace opencal::communication {

// Direction -> Cartesian offset mapping is provided by
// domain::lattice_dir_to_cartesian() in block_domain_extras.hpp.

// ============================================================================
//  identify_face_nodes
// ============================================================================

void HaloTopologyBuilder::identify_face_nodes(
    const domain::BlockDomain& block,
    int direction,
    std::vector<core::Index>& out_send,
    std::vector<core::Index>& out_recv)
{
    auto off = domain::lattice_dir_to_cartesian(direction);
    if (off.dx == 0 && off.dy == 0 && off.dz == 0)
        return;  // rest particle — no face

    const core::Index Nx   = block.nx();
    const core::Index Ny   = block.ny();
    const core::Index Nz   = block.nz();

    // inner_x_begin/end already account for per-dimension halo via BlockDomain
    const core::Index ix0 = block.inner_x_begin();
    const core::Index ix1 = block.inner_x_end();
    const core::Index iy0 = block.inner_y_begin();
    const core::Index iy1 = block.inner_y_end();
    const core::Index iz0 = block.inner_z_begin();
    const core::Index iz1 = block.inner_z_end();

    // Determine send-layer and recv-layer indices for each axis.
    //
    // send layer: the outermost interior layer in the direction of `off`.
    //   dx=+1 -> send ix = ix1-1,  recv ix = ix1
    //   dx=-1 -> send ix = ix0,    recv ix = ix0-1
    //   dx= 0 -> iterate over full inner range (no send/recv in this axis)
    //
    core::Index sx_beg = ix0, sx_end = ix1;
    core::Index rx_beg = ix0, rx_end = ix1;
    core::Index sy_beg = iy0, sy_end = iy1;
    core::Index ry_beg = iy0, ry_end = iy1;
    core::Index sz_beg = iz0, sz_end = iz1;
    core::Index rz_beg = iz0, rz_end = iz1;

    if (block.halo_x() > 0) {
        if      (off.dx > 0) { sx_beg = ix1 - 1; sx_end = ix1;     rx_beg = ix1;     rx_end = ix1 + 1; }
        else if (off.dx < 0) { sx_beg = ix0;     sx_end = ix0 + 1; rx_beg = ix0 - 1; rx_end = ix0;     }
    }
    if (block.halo_y() > 0) {
        if      (off.dy > 0) { sy_beg = iy1 - 1; sy_end = iy1;     ry_beg = iy1;     ry_end = iy1 + 1; }
        else if (off.dy < 0) { sy_beg = iy0;     sy_end = iy0 + 1; ry_beg = iy0 - 1; ry_end = iy0;     }
    }
    if (block.halo_z() > 0) {
        if      (off.dz > 0) { sz_beg = iz1 - 1; sz_end = iz1;     rz_beg = iz1;     rz_end = iz1 + 1; }
        else if (off.dz < 0) { sz_beg = iz0;     sz_end = iz0 + 1; rz_beg = iz0 - 1; rz_end = iz0;     }
    }

    // Reserve approximate capacity
    core::Index face_nodes =
        (sx_end - sx_beg) * (sy_end - sy_beg) * (sz_end - sz_beg);
    out_send.reserve(out_send.size() + face_nodes);
    out_recv.reserve(out_recv.size() + face_nodes);

    // Row-major traversal: z -> y -> x
    for (core::Index iz = sz_beg; iz < sz_end; ++iz)
        for (core::Index iy = sy_beg; iy < sy_end; ++iy)
            for (core::Index ix = sx_beg; ix < sx_end; ++ix) {
                core::Index sidx = iz * Ny * Nx + iy * Nx + ix;
                out_send.push_back(sidx);
            }

    for (core::Index iz = rz_beg; iz < rz_end; ++iz)
        for (core::Index iy = ry_beg; iy < ry_end; ++iy)
            for (core::Index ix = rx_beg; ix < rx_end; ++ix) {
                core::Index ridx = iz * Ny * Nx + iy * Nx + ix;
                out_recv.push_back(ridx);
            }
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
    int max_lattice_directions)
{
    // Build block_id -> owner_rank lookup
    std::unordered_map<core::Index, int> block_to_rank;
    for (int r = 0; r < static_cast<int>(rank_to_blocks.size()); ++r)
        for (core::Index bid : rank_to_blocks[static_cast<std::size_t>(r)])
            block_to_rank[bid] = r;

    const auto& blocks = forest.blocks();
    std::vector<MpiBlockInfo> result;
    result.reserve(blocks.size());

    for (auto& b : blocks) {
        MpiBlockInfo info;
        info.block_id   = b->block_id();
        info.owner_rank = block_to_rank.at(b->block_id());
        info.local_Nx   = b->nx();
        info.local_Ny   = b->ny();
        info.local_Nz   = b->nz();
        info.halo_x     = b->halo_x();
        info.halo_y     = b->halo_y();
        info.halo_z     = b->halo_z();

        // Read global offsets from BlockForest (set by DomainDecomposer)
        auto off = forest.global_offset(info.block_id);
        info.global_offset_x = off.x;
        info.global_offset_y = off.y;
        info.global_offset_z = off.z;

        // Iterate over lattice directions up to the caller-supplied Q.
        // For D3Q27 Q=27, D3Q19 Q=19, D2Q9 Q=9.  Directions beyond the
        // lattice's actual velocity set will not be present in the
        // adjacency table and are naturally skipped.
        for (int dir = 0; dir < max_lattice_directions; ++dir) {
            core::Index neighbor = forest.get_neighbor_block(info.block_id, dir);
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
            identify_face_nodes(*b, dir, halo.send_nodes, halo.recv_nodes);

            // Try regular-face optimisation (deferred to Phase 3)
            try_detect_regular_face(halo, *b, dir);

            // Check for AMR resolution ratio via octree.
            // resolution_ratio = neighbor_resolution / my_resolution,
            // stored as a rational pair (numerator, denominator).
            core::Index parent_id = forest.parent(info.block_id);
            if (parent_id == neighbor) {
                // I am a child of the neighbour -> neighbour is COARSER.
                // neighbor_res / my_res = coarse / fine = 1/2.
                halo.resolution_ratio = 1;
                halo.resolution_denom = 2;
            } else {
                const auto& children = forest.children(info.block_id);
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

            // Only store cross-rank halos
            if (nbr_rank != info.owner_rank)
                info.communication_halos[dir] = std::move(halo);
        }

        result.push_back(std::move(info));
    }

    OPENCAL_DEBUG("HaloTopologyBuilder: built ", result.size(),
                  " MpiBlockInfo entries");
    return result;
}

} // namespace opencal::communication
