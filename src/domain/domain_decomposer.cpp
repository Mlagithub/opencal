// ============================================================================
//  domain_decomposer.cpp — Uniform block decomposition implementation
// ============================================================================

#include <OpenCAL/domain/domain_decomposer.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/io/logger.hpp>

#include <algorithm>
#include <stdexcept>

namespace opencal::domain {

// ============================================================================
//  Axis partition helper
// ============================================================================

void DomainDecomposer::compute_axis_partition(
    core::Index global_N,
    int num_blocks,
    int block_idx,
    core::Index& out_offset,
    core::Index& out_inner_count)
{
    core::Index base = global_N / static_cast<core::Index>(num_blocks);
    core::Index rem  = global_N % static_cast<core::Index>(num_blocks);

    out_offset = 0;
    for (int i = 0; i < block_idx; ++i) {
        out_offset += base + (static_cast<core::Index>(i) < rem ? 1 : 0);
    }
    out_inner_count = base + (static_cast<core::Index>(block_idx) < rem ? 1 : 0);
}

// ============================================================================
//  generate_uniform
// ============================================================================

BlockForest DomainDecomposer::generate_uniform(
    core::Index global_Nx,
    core::Index global_Ny,
    core::Index global_Nz,
    const BlockDecompositionSpec& spec)
{
    const int Bx = spec.blocks[0];
    const int By = spec.blocks[1];
    const int Bz = spec.blocks[2];
    const core::Index halo = spec.halo_radius;

    ASSERT_ENSURE(Bx >= 1 && By >= 1 && Bz >= 1, InvalidArgument, "DomainDecomposer", "BlockDecompositionSpec: blocks must be >= 1 in each dimension");

    BlockForest forest;
    core::Index block_id = 0;

    // ── First pass: create all BlockDomain objects ──
    // We record the (offset, inner_count) for every block so that the second
    // pass can wire up adjacency.

    struct BlockInfo {
        core::Index offset_x, offset_y, offset_z;
        core::Index inner_Nx, inner_Ny, inner_Nz;
    };
    std::vector<BlockInfo> infos;
    infos.reserve(static_cast<std::size_t>(Bx * By * Bz));

    // 面角色：只有“和另一个块相接”或“周期回绕”的面上才有可用邻居。
    // 分解轴上处于全局两端且非周期的那一面是物理域边，永远不会有发送方。
    auto face_role_of = [](bool decomposed, bool at_edge, bool periodic) {
        using FaceRole = BlockDomain::FaceRole;
        if (!decomposed)
            return periodic ? FaceRole::Communication : FaceRole::Physical;
        if (!at_edge)
            return FaceRole::Communication;
        return periodic ? FaceRole::Communication : FaceRole::Physical;
    };


    for (int bz = 0; bz < Bz; ++bz) {
        BlockInfo bi_z;
        compute_axis_partition(global_Nz, Bz, bz, bi_z.offset_z, bi_z.inner_Nz);
        for (int by = 0; by < By; ++by) {
            BlockInfo bi_y;
            compute_axis_partition(global_Ny, By, by, bi_y.offset_y, bi_y.inner_Ny);
            for (int bx = 0; bx < Bx; ++bx) {
                BlockInfo bi;
                compute_axis_partition(global_Nx, Bx, bx, bi.offset_x, bi.inner_Nx);
                bi.offset_y = bi_y.offset_y;  bi.inner_Ny = bi_y.inner_Ny;
                bi.offset_z = bi_z.offset_z;  bi.inner_Nz = bi_z.inner_Nz;

                // Only add halo layers in dimensions that are actually
                // decomposed.  Non-decomposed dimensions have no inter-block
                // boundaries and don't need ghost cells.
                core::Index local_Nx = (Bx > 1) ? bi.inner_Nx + 2 * halo
                                                : bi.inner_Nx;
                core::Index local_Ny = (By > 1) ? bi.inner_Ny + 2 * halo
                                                : bi.inner_Ny;
                core::Index local_Nz = (Bz > 1) ? bi.inner_Nz + 2 * halo
                                                : bi.inner_Nz;
                int hx = (Bx > 1) ? static_cast<int>(halo) : 0;
                int hy = (By > 1) ? static_cast<int>(halo) : 0;
                int hz = (Bz > 1) ? static_cast<int>(halo) : 0;

                // Create BlockDomain directly with per-dimension halos
                auto block = std::make_shared<BlockDomain>(
                    block_id, local_Nx, local_Ny, local_Nz, hx, hy, hz);
                block->set_periodicity(spec.per_x, spec.per_y, spec.per_z);
                block->set_face_role(0, -1, face_role_of(Bx > 1, bx == 0, spec.per_x));
                block->set_face_role(0, +1, face_role_of(Bx > 1, bx == Bx - 1, spec.per_x));
                block->set_face_role(1, -1, face_role_of(By > 1, by == 0, spec.per_y));
                block->set_face_role(1, +1, face_role_of(By > 1, by == By - 1, spec.per_y));
                block->set_face_role(2, -1, face_role_of(Bz > 1, bz == 0, spec.per_z));
                block->set_face_role(2, +1, face_role_of(Bz > 1, bz == Bz - 1, spec.per_z));
                forest.add_block(block);
                forest.set_global_offset(block_id,
                    bi.offset_x, bi.offset_y, bi.offset_z);
                infos.push_back(bi);
                ++block_id;
            }
        }
    }

    // ── Second pass: populate velocity-direction adjacency ──
    // Iterate over ALL lattice velocity directions (0..Q-1 for D3Q27,
    // i.e. 27 directions covering faces, edges, and corners).
    // For each direction we compute the Cartesian block offset and wire
    // up the neighbour if that block exists.
    //
    // This replaces the earlier 6-face-only approach which silently
    // omitted diagonal (edge/corner) directions, causing missing MPI
    // halo data for those PDF components.

    for (int bz = 0; bz < Bz; ++bz) {
        for (int by = 0; by < By; ++by) {
            for (int bx = 0; bx < Bx; ++bx) {
                core::Index my_id = static_cast<core::Index>(
                    bz * By * Bx + by * Bx + bx);

                // All 27 directions of the D3Q27 velocity set.
                // Non-existent directions for smaller lattices (D2Q9,
                // D3Q19) are simply not queried by callers.
                for (int dir = 0; dir < 27; ++dir) {
                    auto off = d3q27_dir_to_cartesian(dir);
                    if (off.dx == 0 && off.dy == 0 && off.dz == 0)
                        continue;  // rest particle — no neighbour

                    // Check if this direction crosses at least one block boundary.
                    // 周期轴即使只有一个块，方向也会离开本块再从对侧回来：这
                    // 种自映射必须记成邻居，否则“没有邻居”就无法区分物理面
                    // 与周期面，下游只能靠猜。
                    bool crosses = (Bx > 1 && off.dx != 0) ||
                                   (By > 1 && off.dy != 0) ||
                                   (Bz > 1 && off.dz != 0) ||
                                   (spec.per_x && off.dx != 0) ||
                                   (spec.per_y && off.dy != 0) ||
                                   (spec.per_z && off.dz != 0);
                    if (!crosses)
                        continue;

                    int nbx = bx + (Bx > 1 ? off.dx : 0);
                    int nby = by + (By > 1 ? off.dy : 0);
                    int nbz = bz + (Bz > 1 ? off.dz : 0);

                    if (spec.per_x && Bx > 1) {
                        nbx = (nbx % Bx + Bx) % Bx;
                    }
                    if (spec.per_y && By > 1) {
                        nby = (nby % By + By) % By;
                    }
                    if (spec.per_z && Bz > 1) {
                        nbz = (nbz % Bz + Bz) % Bz;
                    }

                    if (nbx < 0 || nbx >= Bx ||
                        nby < 0 || nby >= By ||
                        nbz < 0 || nbz >= Bz) {
                        // Domain boundary — adjacency stays unset (-1)
                    } else {
                        core::Index neighbor_id = static_cast<core::Index>(
                            nbz * By * Bx + nby * Bx + nbx);
                        forest.set_neighbor(my_id, dir, neighbor_id);
                    }
                }
            }
        }
    }

    OPENCAL_DEBUG("DomainDecomposer: generated ", forest.num_blocks(),
                  " blocks (", Bx, "×", By, "×", Bz, ")");
    return forest;
}

} // namespace opencal::domain
