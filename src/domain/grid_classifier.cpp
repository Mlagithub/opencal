// ============================================================================
//  grid_classifier.cpp — GridClassifier implementation
// ============================================================================

#include <OpenCAL/domain/grid_classifier.hpp>

#include <OpenCAL/core/lattice/D2Q5.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/core/lattice/D3Q7.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/domain/block_geometry.hpp>
#include <OpenCAL/domain/cache_blocking.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>

#include <algorithm>

namespace opencal::domain
{

    // ============================================================================
    //  Stage 1 — classify_points
    // ============================================================================

    GridClassifier::Result GridClassifier::classify_points(const BlockDomain &block,
                                                           const FlagField &physical_flags,
                                                           const GridSpec &global_grid)
    {
        Result result;

        // 内存坐标、全局坐标和 halo 内区判断全部来自几何对象；块内 halo 厚度
        // 决定哪些内存层是 MPI 交换层，不再用局部尺寸冒充物理域周期。
        const core::Index alloc_N = block.total_nodes();
        const GridGeometry memory_grid(block.nx(), block.ny(), block.nz());
        const GridGeometry global_geometry(global_grid);
        const BlockGeometry block_geometry(block, global_geometry);
        const bool has_mpi = block.halo_x() > 0 || block.halo_y() > 0 || block.halo_z() > 0;

        result.flag_field = FlagField(alloc_N);
        result.point_classes.assign(alloc_N, PointClass::PhysicalEnvelope);
        result.num_mpi_halos = 0;
        result.num_physical_envelopes = 0;

        for (core::Index mem_idx = 0; mem_idx < alloc_N; ++mem_idx)
        {
            const core::LatticeIndex memory_cell = memory_grid.coords(mem_idx);
            const core::LatticeIndex global_cell = block_geometry.to_global(memory_cell);
            const bool in_global = global_geometry.box().contains(global_cell);

            if (!in_global)
            {
                // 物理域外的包络：这一面是本块的物理边界，没有任何 rank 会发送
                // 这块数据。它不进 IndexLists（否则会被当成边界条件的作用对象），
                // 也不填充；碰撞拉取时按“不可用邻居”走壁面闭合。
                result.point_classes[mem_idx] = PointClass::PhysicalEnvelope;
                result.num_physical_envelopes++;
                result.flag_field.set_flag(mem_idx, NodeFlag::PHYSICAL_ENVELOPE);
                continue;
            }

            const bool in_mpi_halo = has_mpi && !block_geometry.contains_inner_memory(memory_cell);

            if (in_mpi_halo)
            {
                result.point_classes[mem_idx] = PointClass::MpiHaloCell;
                result.num_mpi_halos++;
                const NodeFlag flag = physical_flags.get_flag(mem_idx);
                result.flag_field.set_flag(mem_idx, flag);
                if (flag != NodeFlag::FLUID)
                {
                    result.index_lists.add_node(mem_idx, flag);
                }
            }
            else
            {
                result.point_classes[mem_idx] = PointClass::InteriorPhysical;
                const NodeFlag flag = physical_flags.get_flag(mem_idx);
                result.flag_field.set_flag(mem_idx, flag);
                result.index_lists.add_node(mem_idx, flag);
            }
        }

        return result;
    }

    // ============================================================================
    //  Stage 2 — build_inner_outer<Lattice>
    // ============================================================================

    template <typename Lattice>
    void GridClassifier::build_inner_outer(Result &result, core::Index alloc_Nx,
                                           core::Index alloc_Ny, core::Index alloc_Nz,
                                           NodeTraversalOrder traversal_order)
    {
        auto &idx_lists = result.index_lists;
        const GridGeometry memory_grid(alloc_Nx, alloc_Ny, alloc_Nz);

        const auto &fluid = idx_lists.fluid();
        constexpr core::Index kOuterReserveDivisor = 10;
        std::vector<core::Index> inner, outer;
        inner.reserve(fluid.size());
        outer.reserve(fluid.size() / kOuterReserveDivisor);

        auto classify_node = [&](core::Index mem_idx)
        {
            const core::LatticeIndex cell = memory_grid.coords(mem_idx);
            const core::Index mx = static_cast<core::Index>(cell.x);
            const core::Index my = static_cast<core::Index>(cell.y);
            const core::Index mz = static_cast<core::Index>(cell.z);

            bool all_local = true;

            for (int i = 0; i < Lattice::Q; ++i)
            {
                int nmx = static_cast<int>(mx) + Lattice::c[i][0];
                int nmy = static_cast<int>(my) + Lattice::c[i][1];
                int nmz = static_cast<int>(mz);
                if constexpr (Lattice::D > 2)
                {
                    nmz += Lattice::c[i][2];
                }

                // Bounds check in memory-coordinate space
                if (nmx < 0 || nmx >= static_cast<int>(alloc_Nx) || nmy < 0 ||
                    nmy >= static_cast<int>(alloc_Ny) || nmz < 0 ||
                    nmz >= static_cast<int>(alloc_Nz))
                {
                    all_local = false;
                    break;
                }

                const core::Index nidx = memory_grid.flat_index(core::LatticeIndex{nmx, nmy, nmz});

                // 邻居不是本块拥有的流体节点时不能进内点表：边界投影写当前层
                // 的壁面/入口节点，内点碰撞又排在边界与 halo 完成之前，读了会
                // 拿到上一时间层的值。
                auto pc = result.point_classes[nidx];
                if (is_non_local(pc) || result.flag_field.get_flag(nidx) != NodeFlag::FLUID)
                {
                    all_local = false;
                }
            }

            if (all_local)
            {
                inner.push_back(mem_idx);
            }
            else
            {
                outer.push_back(mem_idx);
            }
        };

        if (traversal_order == NodeTraversalOrder::RowMajor)
        {
            for (core::Index mem_idx : fluid)
            {
                classify_node(mem_idx);
            }
        }
        else
        {
            // 列表成员仍由 fluid 集合决定，分块顺序只改变节点在表中的先后。
            std::vector<std::uint8_t> is_fluid(memory_grid.num_nodes(), 0);
            for (core::Index mem_idx : fluid)
            {
                is_fluid[mem_idx] = 1;
            }
            const BlockShape shape =
                CacheBlockMapper::optimize(alloc_Nx, alloc_Ny, alloc_Nz, 256 * 1024, Lattice::Q);
            const std::vector<core::Index> traversal =
                CacheBlockMapper().build_traversal_order(alloc_Nx, alloc_Ny, alloc_Nz, shape);
            for (core::Index mem_idx : traversal)
            {
                if (is_fluid[mem_idx])
                {
                    classify_node(mem_idx);
                }
            }
        }

        idx_lists.set_inner_outer(std::move(inner), std::move(outer));
    }

    // ============================================================================
    //  Stage 3 — build_links<Lattice>
    // ============================================================================

    template <typename Lattice>
    void GridClassifier::build_links(Result &result, const BlockDomain &block,
                                     const GridSpec &global_grid)
    {
        constexpr int Q = Lattice::Q;
        const core::Index node_count = block.total_nodes();
        const domain::GridGeometry global_geometry(global_grid);
        const domain::BlockGeometry block_geometry(block, global_geometry);
        const BlockTransform transform = block_geometry.transform();
        result.link_table = LinkTable::create<Q>(node_count);

        std::vector<std::uint8_t> inner_mask(static_cast<std::size_t>(node_count), 0);
        for (const core::Index node : result.index_lists.inner_nodes())
            inner_mask[static_cast<std::size_t>(node)] = 1;

        const std::uint8_t *flags = result.flag_field.data();
        const std::uint8_t *inner = inner_mask.data();
        const domain::GridGeometry memory_grid(block.nx(), block.ny(), block.nz());

        for (core::Index node = 0; node < node_count; ++node)
        {
            LinkTableEntry<Q> &entry = result.link_table.entry<Q>(node);
            const core::LatticeIndex cell = memory_grid.coords(node);
            for (int q = 1; q < Q; ++q)
            {
                const core::LatticeIndex step{Lattice::c_at(q, 0), Lattice::c_at(q, 1),
                                              Lattice::D >= 3 ? Lattice::c_at(q, 2) : 0};
                const LinkResolution resolved = resolve_link(transform, cell, step, flags, inner);
                entry.neighbor[q] = resolved.neighbor;
                entry.closure[q] = static_cast<std::uint8_t>(resolved.closure);
                if (resolved.closure == LinkClosure::InnerSwap ||
                    resolved.closure == LinkClosure::OuterSwap)
                    entry.open_mask |= 1u << q;
            }
            for (int q = 0; q < Q; ++q)
                if (entry.closure[q] == static_cast<std::uint8_t>(LinkClosure::Closed))
                    entry.neighbor[q] = -1;
        }
    }

    // ============================================================================
    //  Explicit template instantiations
    // ============================================================================

    template void GridClassifier::build_inner_outer<core::lattice::D2Q5>(Result &, core::Index,
                                                                         core::Index, core::Index,
                                                                         NodeTraversalOrder);
    template void GridClassifier::build_inner_outer<core::lattice::D2Q9>(Result &, core::Index,
                                                                         core::Index, core::Index,
                                                                         NodeTraversalOrder);
    template void GridClassifier::build_inner_outer<core::lattice::D3Q7>(Result &, core::Index,
                                                                         core::Index, core::Index,
                                                                         NodeTraversalOrder);
    template void GridClassifier::build_inner_outer<core::lattice::D3Q19>(Result &, core::Index,
                                                                          core::Index, core::Index,
                                                                          NodeTraversalOrder);
    template void GridClassifier::build_inner_outer<core::lattice::D3Q27>(Result &, core::Index,
                                                                          core::Index, core::Index,
                                                                          NodeTraversalOrder);

    template void GridClassifier::build_links<core::lattice::D2Q5>(Result &, const BlockDomain &,
                                                                   const GridSpec &);
    template void GridClassifier::build_links<core::lattice::D2Q9>(Result &, const BlockDomain &,
                                                                   const GridSpec &);
    template void GridClassifier::build_links<core::lattice::D3Q7>(Result &, const BlockDomain &,
                                                                   const GridSpec &);
    template void GridClassifier::build_links<core::lattice::D3Q19>(Result &, const BlockDomain &,
                                                                    const GridSpec &);
    template void GridClassifier::build_links<core::lattice::D3Q27>(Result &, const BlockDomain &,
                                                                    const GridSpec &);

} // namespace opencal::domain
