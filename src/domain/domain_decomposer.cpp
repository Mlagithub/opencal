// ============================================================================
//  domain_decomposer.cpp — Uniform block decomposition implementation
// ============================================================================

#include <OpenCAL/domain/domain_decomposer.hpp>

#include <OpenCAL/core/lattice_defs.hpp>

#include <algorithm>
#include <stdexcept>

namespace opencal::domain
{

    // ============================================================================
    //  Axis partition helper
    // ============================================================================

    void DomainDecomposer::compute_axis_partition(core::Index global_N, int num_blocks,
                                                  int block_idx, core::Index &out_offset,
                                                  core::Index &out_inner_count)
    {
        core::Index base = global_N / static_cast<core::Index>(num_blocks);
        core::Index rem = global_N % static_cast<core::Index>(num_blocks);

        out_offset = 0;
        for (int i = 0; i < block_idx; ++i)
        {
            out_offset += base + (static_cast<core::Index>(i) < rem ? 1 : 0);
        }
        out_inner_count = base + (static_cast<core::Index>(block_idx) < rem ? 1 : 0);
    }

    // ============================================================================
    //  generate_uniform
    // ============================================================================

    BlockForest DomainDecomposer::generate_uniform(core::Index global_Nx, core::Index global_Ny,
                                                   core::Index global_Nz,
                                                   const BlockDecompositionSpec &spec)
    {
        const int Bx = spec.blocks[0];
        const int By = spec.blocks[1];
        const int Bz = spec.blocks[2];
        const core::Index halo = spec.halo_radius;

        ASSERT_ENSURE(Bx >= 1 && By >= 1 && Bz >= 1, InvalidArgument, "DomainDecomposer",
                      "BlockDecompositionSpec: blocks must be >= 1 in each dimension");

        BlockForest forest;
        core::Index block_id = 0;

        // ── First pass: create all BlockDomain objects ──
        // We record the (offset, inner_count) for every block so that the second
        // pass can wire up adjacency.

        struct BlockInfo
        {
            core::Index offset_x, offset_y, offset_z;
            core::Index inner_Nx, inner_Ny, inner_Nz;
        };
        std::vector<BlockInfo> infos;
        infos.reserve(static_cast<std::size_t>(Bx * By * Bz));

        // 面角色：只有“和另一个块相接”或“周期回绕”的面上才有可用邻居。
        // 分解轴上处于全局两端且非周期的那一面是物理域边，永远不会有发送方。
        auto face_role_of = [](bool decomposed, bool at_edge, bool periodic)
        {
            using FaceRole = BlockDomain::FaceRole;
            if (!decomposed)
                return periodic ? FaceRole::Communication : FaceRole::Physical;
            if (!at_edge)
                return FaceRole::Communication;
            return periodic ? FaceRole::Communication : FaceRole::Physical;
        };

        for (int bz = 0; bz < Bz; ++bz)
        {
            BlockInfo axis_z_info;
            compute_axis_partition(global_Nz, Bz, bz, axis_z_info.offset_z, axis_z_info.inner_Nz);
            for (int by = 0; by < By; ++by)
            {
                BlockInfo axis_y_info;
                compute_axis_partition(global_Ny, By, by, axis_y_info.offset_y,
                                       axis_y_info.inner_Ny);
                for (int bx = 0; bx < Bx; ++bx)
                {
                    BlockInfo block_info;
                    compute_axis_partition(global_Nx, Bx, bx, block_info.offset_x,
                                           block_info.inner_Nx);
                    block_info.offset_y = axis_y_info.offset_y;
                    block_info.inner_Ny = axis_y_info.inner_Ny;
                    block_info.offset_z = axis_z_info.offset_z;
                    block_info.inner_Nz = axis_z_info.inner_Nz;

                    // Only add halo layers in dimensions that are actually
                    // decomposed.  Non-decomposed dimensions have no inter-block
                    // boundaries and don't need ghost cells.
                    core::Index local_Nx =
                        (Bx > 1) ? block_info.inner_Nx + 2 * halo : block_info.inner_Nx;
                    core::Index local_Ny =
                        (By > 1) ? block_info.inner_Ny + 2 * halo : block_info.inner_Ny;
                    core::Index local_Nz =
                        (Bz > 1) ? block_info.inner_Nz + 2 * halo : block_info.inner_Nz;
                    int hx = (Bx > 1) ? static_cast<int>(halo) : 0;
                    int hy = (By > 1) ? static_cast<int>(halo) : 0;
                    int hz = (Bz > 1) ? static_cast<int>(halo) : 0;

                    // Create BlockDomain directly with per-dimension halos
                    auto block = std::make_shared<BlockDomain>(block_id, local_Nx, local_Ny,
                                                               local_Nz, hx, hy, hz);
                    block->set_periodicity(spec.per_x, spec.per_y, spec.per_z);
                    block->set_face_role(core::FaceDirection::XNeg,
                                         face_role_of(Bx > 1, bx == 0, spec.per_x));
                    block->set_face_role(core::FaceDirection::XPos,
                                         face_role_of(Bx > 1, bx == Bx - 1, spec.per_x));
                    block->set_face_role(core::FaceDirection::YNeg,
                                         face_role_of(By > 1, by == 0, spec.per_y));
                    block->set_face_role(core::FaceDirection::YPos,
                                         face_role_of(By > 1, by == By - 1, spec.per_y));
                    block->set_face_role(core::FaceDirection::ZNeg,
                                         face_role_of(Bz > 1, bz == 0, spec.per_z));
                    block->set_face_role(core::FaceDirection::ZPos,
                                         face_role_of(Bz > 1, bz == Bz - 1, spec.per_z));
                    forest.add_block(block);
                    forest.set_global_offset(block_id, block_info.offset_x, block_info.offset_y,
                                             block_info.offset_z);
                    infos.push_back(block_info);
                    ++block_id;
                }
            }
        }

        // ── Second pass: populate velocity-direction adjacency ──
        // 邻接表以 D3Q27 方向索引作为统一键空间：D2Q9/D3Q19 的方向集合是
        // D3Q27 的子集，HaloTopologyBuilder 会按实际 lattice_tag 的方向偏移
        // 映射到该键空间查询。
        const LatticeTag adjacency_tag = LatticeTag::D3Q27;
        const int direction_count = lattice_q(adjacency_tag);
        for (int bz = 0; bz < Bz; ++bz)
        {
            for (int by = 0; by < By; ++by)
            {
                for (int bx = 0; bx < Bx; ++bx)
                {
                    core::Index my_id = static_cast<core::Index>(bz * By * Bx + by * Bx + bx);

                    for (int dir = 0; dir < direction_count; ++dir)
                    {
                        const core::LatticeIndex offset = lattice_offset(adjacency_tag, dir);
                        if (offset.x == 0 && offset.y == 0 && offset.z == 0)
                            continue; // rest particle — no neighbour

                        // Check if this direction crosses at least one block boundary.
                        // 周期轴即使只有一个块，方向也会离开本块再从对侧回来：这
                        // 种自映射必须记成邻居，否则“没有邻居”就无法区分物理面
                        // 与周期面，下游只能靠猜。
                        const bool crosses =
                            (Bx > 1 && offset.x != 0) || (By > 1 && offset.y != 0) ||
                            (Bz > 1 && offset.z != 0) || (spec.per_x && offset.x != 0) ||
                            (spec.per_y && offset.y != 0) || (spec.per_z && offset.z != 0);
                        if (!crosses)
                            continue;

                        int nbx = bx + (Bx > 1 ? offset.x : 0);
                        int nby = by + (By > 1 ? offset.y : 0);
                        int nbz = bz + (Bz > 1 ? offset.z : 0);

                        if (spec.per_x && Bx > 1)
                        {
                            nbx = (nbx % Bx + Bx) % Bx;
                        }
                        if (spec.per_y && By > 1)
                        {
                            nby = (nby % By + By) % By;
                        }
                        if (spec.per_z && Bz > 1)
                        {
                            nbz = (nbz % Bz + Bz) % Bz;
                        }

                        if (nbx < 0 || nbx >= Bx || nby < 0 || nby >= By || nbz < 0 || nbz >= Bz)
                        {
                            // Domain boundary — adjacency stays unset (-1)
                        }
                        else
                        {
                            core::Index neighbor_id =
                                static_cast<core::Index>(nbz * By * Bx + nby * Bx + nbx);
                            forest.set_neighbor(my_id, dir, neighbor_id);
                        }
                    }
                }
            }
        }

        return forest;
    }

    // ============================================================================
    //  generate_hierarchical
    // ============================================================================

    BlockForest DomainDecomposer::generate_hierarchical(core::Index global_Nx,
                                                        core::Index global_Ny,
                                                        core::Index global_Nz,
                                                        const BlockDecompositionSpec &spec,
                                                        const RefinementSpec &refinement)
    {
        ASSERT_ENSURE(refinement.ratio == 2, InvalidArgument, "DomainDecomposer",
                      "only refinement ratio 2 is supported");
        BlockForest forest = generate_uniform(global_Nx, global_Ny, global_Nz, spec);
        if (!refinement.enabled)
            return forest;

        const int ratio = refinement.ratio;
        const std::array<core::Index, 3> coarse_dims{global_Nx, global_Ny, global_Nz};
        std::array<int, 3> coarse_min = refinement.coarse_min;
        std::array<int, 3> coarse_max = refinement.coarse_max;
        std::array<int, 3> fine_dims{1, 1, 1};
        for (int axis = 0; axis < 3; ++axis)
        {
            const int n = static_cast<int>(coarse_dims[static_cast<std::size_t>(axis)]);
            fine_dims[static_cast<std::size_t>(axis)] = n > 1 ? n * ratio : 1;
            if (coarse_dims[static_cast<std::size_t>(axis)] <= 1)
            {
                coarse_min[static_cast<std::size_t>(axis)] = 0;
                coarse_max[static_cast<std::size_t>(axis)] = 1;
            }
            ASSERT_ENSURE(coarse_min[static_cast<std::size_t>(axis)] >= 0 &&
                              coarse_max[static_cast<std::size_t>(axis)] <= n &&
                              coarse_min[static_cast<std::size_t>(axis)] <
                                  coarse_max[static_cast<std::size_t>(axis)],
                          InvalidArgument, "DomainDecomposer",
                          "refinement region must be a non-empty box inside the domain");
        }

        // Fine-region bounds in fine-grid coordinates.
        std::array<int, 3> region_lower{0, 0, 0};
        std::array<int, 3> region_len{1, 1, 1};
        for (int axis = 0; axis < 3; ++axis)
        {
            const int a = static_cast<std::size_t>(axis);
            if (coarse_dims[static_cast<std::size_t>(axis)] > 1)
            {
                region_lower[a] = coarse_min[a] * ratio;
                region_len[a] = (coarse_max[a] - coarse_min[a]) * ratio;
            }
        }

        int B[3] = {std::max(1, spec.blocks[0]), std::max(1, spec.blocks[1]),
                    std::max(1, spec.blocks[2])};
        for (int axis = 0; axis < 3; ++axis)
            B[axis] = std::min(B[axis], region_len[static_cast<std::size_t>(axis)]);

        const core::Index halo = spec.halo_radius;
        core::Index next_block_id = static_cast<core::Index>(forest.num_blocks());

        auto face_role_of = [](bool has_halo, bool at_edge, bool periodic)
        {
            using FaceRole = BlockDomain::FaceRole;
            if (has_halo)
                return FaceRole::Communication;
            if (!at_edge)
                return FaceRole::Communication;
            return periodic ? FaceRole::Communication : FaceRole::Physical;
        };

        std::vector<core::Index> fine_ids;
        fine_ids.reserve(static_cast<std::size_t>(B[0] * B[1] * B[2]));
        // Index of each fine block inside the B-grid, -1 when the partition
        // produced an empty block.
        std::vector<int> fine_grid_ids(static_cast<std::size_t>(B[0] * B[1] * B[2]), -1);

        for (int bz = 0; bz < B[2]; ++bz)
        {
            core::Index off_z = 0, inner_z = 0;
            compute_axis_partition(static_cast<core::Index>(region_len[2]), B[2], bz, off_z,
                                   inner_z);
            for (int by = 0; by < B[1]; ++by)
            {
                core::Index off_y = 0, inner_y = 0;
                compute_axis_partition(static_cast<core::Index>(region_len[1]), B[1], by, off_y,
                                       inner_y);
                for (int bx = 0; bx < B[0]; ++bx)
                {
                    core::Index off_x = 0, inner_x = 0;
                    compute_axis_partition(static_cast<core::Index>(region_len[0]), B[0], bx, off_x,
                                           inner_x);
                    if (inner_x == 0 || inner_y == 0 || inner_z == 0)
                        continue;
                    const core::Index global_x = static_cast<core::Index>(region_lower[0]) + off_x;
                    const core::Index global_y = static_cast<core::Index>(region_lower[1]) + off_y;
                    const core::Index global_z = static_cast<core::Index>(region_lower[2]) + off_z;

                    const bool region_touches_lower_x = global_x == 0;
                    const bool region_touches_upper_x =
                        global_x + inner_x == static_cast<core::Index>(fine_dims[0]);
                    const bool region_touches_lower_y = global_y == 0;
                    const bool region_touches_upper_y =
                        global_y + inner_y == static_cast<core::Index>(fine_dims[1]);
                    const bool region_touches_lower_z = global_z == 0;
                    const bool region_touches_upper_z =
                        global_z + inner_z == static_cast<core::Index>(fine_dims[2]);

                    // A halo is needed on an axis when the fine block is
                    // decomposed on that axis, or when its region face has a
                    // coarse-only neighbour (i.e. the region does not reach the
                    // global boundary on that side).
                    const bool halo_x = fine_dims[0] > 1 && (B[0] > 1 || !region_touches_lower_x ||
                                                             !region_touches_upper_x);
                    const bool halo_y = fine_dims[1] > 1 && (B[1] > 1 || !region_touches_lower_y ||
                                                             !region_touches_upper_y);
                    const bool halo_z = fine_dims[2] > 1 && (B[2] > 1 || !region_touches_lower_z ||
                                                             !region_touches_upper_z);
                    const int hx = halo_x ? static_cast<int>(halo) : 0;
                    const int hy = halo_y ? static_cast<int>(halo) : 0;
                    const int hz = halo_z ? static_cast<int>(halo) : 0;

                    const core::Index local_nx = inner_x + 2 * static_cast<core::Index>(hx);
                    const core::Index local_ny = inner_y + 2 * static_cast<core::Index>(hy);
                    const core::Index local_nz = inner_z + 2 * static_cast<core::Index>(hz);

                    auto block = std::make_shared<BlockDomain>(
                        next_block_id, local_nx, local_ny, local_nz, hx, hy, hz, global_x, global_y,
                        global_z, 1, spec.per_x, spec.per_y, spec.per_z);
                    block->set_face_role(core::FaceDirection::XNeg,
                                         face_role_of(hx > 0, bx == 0, spec.per_x));
                    block->set_face_role(core::FaceDirection::XPos,
                                         face_role_of(hx > 0, bx == B[0] - 1, spec.per_x));
                    block->set_face_role(core::FaceDirection::YNeg,
                                         face_role_of(hy > 0, by == 0, spec.per_y));
                    block->set_face_role(core::FaceDirection::YPos,
                                         face_role_of(hy > 0, by == B[1] - 1, spec.per_y));
                    block->set_face_role(core::FaceDirection::ZNeg,
                                         face_role_of(hz > 0, bz == 0, spec.per_z));
                    block->set_face_role(core::FaceDirection::ZPos,
                                         face_role_of(hz > 0, bz == B[2] - 1, spec.per_z));
                    forest.add_block(block);
                    forest.set_global_offset(next_block_id, global_x, global_y, global_z);
                    fine_ids.push_back(next_block_id);
                    fine_grid_ids[static_cast<std::size_t>((bz * B[1] + by) * B[0] + bx)] =
                        static_cast<int>(fine_ids.size() - 1);
                    ++next_block_id;
                }
            }
        }

        // Same-level adjacency among fine blocks only; coarse/fine coupling is
        // handled by the level synchronizer.  A periodic axis only wraps
        // between fine blocks when the refined region spans the full domain
        // along that axis; otherwise the region boundary faces the coarse-only
        // background and must not connect to the opposite fine block.
        const bool axis_wraps[3] = {
            spec.per_x && region_lower[0] == 0 && region_lower[0] + region_len[0] == fine_dims[0],
            spec.per_y && region_lower[1] == 0 && region_lower[1] + region_len[1] == fine_dims[1],
            spec.per_z && region_lower[2] == 0 && region_lower[2] + region_len[2] == fine_dims[2]};
        const LatticeTag adjacency_tag = LatticeTag::D3Q27;
        const int direction_count = lattice_q(adjacency_tag);
        for (int bz = 0; bz < B[2]; ++bz)
        {
            for (int by = 0; by < B[1]; ++by)
            {
                for (int bx = 0; bx < B[0]; ++bx)
                {
                    const int local =
                        fine_grid_ids[static_cast<std::size_t>((bz * B[1] + by) * B[0] + bx)];
                    if (local < 0)
                        continue;
                    const core::Index my_id = fine_ids[static_cast<std::size_t>(local)];
                    for (int dir = 0; dir < direction_count; ++dir)
                    {
                        const core::LatticeIndex offset = lattice_offset(adjacency_tag, dir);
                        if (offset.x == 0 && offset.y == 0 && offset.z == 0)
                            continue;
                        const bool crosses = (B[0] > 1 && offset.x != 0) ||
                                             (B[1] > 1 && offset.y != 0) ||
                                             (B[2] > 1 && offset.z != 0);
                        if (!crosses)
                            continue;
                        int nbx = bx + (B[0] > 1 ? offset.x : 0);
                        int nby = by + (B[1] > 1 ? offset.y : 0);
                        int nbz = bz + (B[2] > 1 ? offset.z : 0);
                        if (axis_wraps[0] && B[0] > 1)
                            nbx = (nbx % B[0] + B[0]) % B[0];
                        if (axis_wraps[1] && B[1] > 1)
                            nby = (nby % B[1] + B[1]) % B[1];
                        if (axis_wraps[2] && B[2] > 1)
                            nbz = (nbz % B[2] + B[2]) % B[2];
                        if (nbx < 0 || nbx >= B[0] || nby < 0 || nby >= B[1] || nbz < 0 ||
                            nbz >= B[2])
                            continue;
                        const int neighbor_local = fine_grid_ids[static_cast<std::size_t>(
                            (nbz * B[1] + nby) * B[0] + nbx)];
                        if (neighbor_local < 0)
                            continue;
                        forest.set_neighbor(my_id, dir,
                                            fine_ids[static_cast<std::size_t>(neighbor_local)]);
                    }
                }
            }
        }

        // Parent/child links for diagnostics and ratio metadata.
        for (const core::Index fine_id : fine_ids)
        {
            const BlockDomain *fine_block = forest.get_block(fine_id);
            if (fine_block == nullptr)
                continue;
            const int parent_x = static_cast<int>(fine_block->off_x()) / ratio;
            const int parent_y = static_cast<int>(fine_block->off_y()) / ratio;
            const int parent_z = static_cast<int>(fine_block->off_z()) / ratio;
            for (const auto &coarse : forest.blocks())
            {
                if (coarse->level() != 0)
                    continue;
                if (parent_x >= static_cast<int>(coarse->off_x()) &&
                    parent_x < static_cast<int>(coarse->off_x() + coarse->inner_x_end() -
                                                coarse->inner_x_begin()) &&
                    parent_y >= static_cast<int>(coarse->off_y()) &&
                    parent_y < static_cast<int>(coarse->off_y() + coarse->inner_y_end() -
                                                coarse->inner_y_begin()) &&
                    parent_z >= static_cast<int>(coarse->off_z()) &&
                    parent_z < static_cast<int>(coarse->off_z() + coarse->inner_z_end() -
                                                coarse->inner_z_begin()))
                {
                    forest.set_parent(fine_id, coarse->block_id());
                    forest.add_child(coarse->block_id(), fine_id);
                    break;
                }
            }
        }
        return forest;
    }

} // namespace opencal::domain
