#pragma once
// 单块几何：唯一负责块内内存坐标、全局坐标与扁平内存下标之间的换算。

#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/lattice_index.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/domain/block_transform.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>

#include <cassert>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace opencal::domain
{
    enum class MemoryLookupStatus : std::uint8_t
    {
        Found = 0,
        NotFound = 1,
        Ambiguous = 2
    };

    struct MemoryLookup
    {
        MemoryLookupStatus status = MemoryLookupStatus::NotFound;
        core::Index index = 0;

        constexpr bool ok() const noexcept
        {
            return status == MemoryLookupStatus::Found;
        }
    };

    /// 单个块的几何视图。非拥有句柄：只保存块与全局几何的指针，不复制两者；
    /// 指向对象必须在视图生命周期内保持稳定。需要跨调用保存视图时使用持有
    /// 块域的持久句柄。
    class BlockGeometry
    {
      public:
        BlockGeometry(const BlockDomain &block, const GridGeometry &grid)
            : block_(&block), grid_(&grid)
        {
            validate_block(block);
        }

        BlockGeometry(BlockDomain &&block, const GridGeometry &grid) = delete;
        BlockGeometry(const BlockDomain &block, GridGeometry &&grid) = delete;
        BlockGeometry(BlockDomain &&block, GridGeometry &&grid) = delete;

        const BlockDomain &block() const noexcept
        {
            return *block_;
        }
        const GridGeometry &grid() const noexcept
        {
            return *grid_;
        }

        core::LatticeBox memory_box() const noexcept
        {
            return core::LatticeBox{core::LatticeIndex{0, 0, 0},
                                    core::LatticeIndex{static_cast<int>(block_->nx()),
                                                       static_cast<int>(block_->ny()),
                                                       static_cast<int>(block_->nz())}};
        }

        /// 块内存范围对应的全局盒（半开，含 halo 偏移，不做周期包裹）。
        core::LatticeBox global_memory_box() const noexcept
        {
            const int x0 = static_cast<int>(block_->off_x()) - block_->halo_x();
            const int y0 = static_cast<int>(block_->off_y()) - block_->halo_y();
            const int z0 = static_cast<int>(block_->off_z()) - block_->halo_z();
            return core::LatticeBox{core::LatticeIndex{x0, y0, z0},
                                    core::LatticeIndex{x0 + static_cast<int>(block_->nx()),
                                                       y0 + static_cast<int>(block_->ny()),
                                                       z0 + static_cast<int>(block_->nz())}};
        }

        /// 全局坐标下的内区范围（不含 halo）。
        core::LatticeBox inner_box() const noexcept
        {
            const core::Index nx = block_->nx();
            const core::Index ny = block_->ny();
            const core::Index nz = block_->nz();
            const core::Index halo_x = static_cast<core::Index>(block_->halo_x());
            const core::Index halo_y = static_cast<core::Index>(block_->halo_y());
            const core::Index halo_z = static_cast<core::Index>(block_->halo_z());
            const int origin_x = static_cast<int>(block_->off_x());
            const int origin_y = static_cast<int>(block_->off_y());
            const int origin_z = static_cast<int>(block_->off_z());
            return core::LatticeBox{
                core::LatticeIndex{origin_x, origin_y, origin_z},
                core::LatticeIndex{origin_x + static_cast<int>(nx - 2 * halo_x),
                                   origin_y + static_cast<int>(ny - 2 * halo_y),
                                   origin_z + static_cast<int>(nz - 2 * halo_z)}};
        }

        bool contains_memory(const core::LatticeIndex &memory_cell) const noexcept
        {
            return memory_box().contains(memory_cell);
        }

        bool owns_inner(const core::LatticeIndex &global_cell) const noexcept
        {
            return inner_box().contains(global_cell);
        }

        /// 块内存坐标（含 halo 偏移）转全局坐标；周期轴按全局周期包裹，
        /// 非周期轴越出全域时不静默回绕。
        core::LatticeIndex to_global(const core::LatticeIndex &memory_cell) const noexcept
        {
            int global_x =
                static_cast<int>(static_cast<std::int64_t>(block_->off_x()) +
                                 static_cast<std::int64_t>(memory_cell.x) - block_->halo_x());
            int global_y =
                static_cast<int>(static_cast<std::int64_t>(block_->off_y()) +
                                 static_cast<std::int64_t>(memory_cell.y) - block_->halo_y());
            int global_z =
                static_cast<int>(static_cast<std::int64_t>(block_->off_z()) +
                                 static_cast<std::int64_t>(memory_cell.z) - block_->halo_z());
            if (grid_->periodic(0))
                global_x = grid_->wrap(0, global_x);
            if (grid_->periodic(1))
                global_y = grid_->wrap(1, global_y);
            if (grid_->periodic(2))
                global_z = grid_->wrap(2, global_z);
            return core::LatticeIndex{global_x, global_y, global_z};
        }

        /// 全局坐标转块内存下标；周期轴最多检查平移到 [-1, 0, 1] 周期的
        /// 候选，多候选报告 Ambiguous 而不是任选一个。
        MemoryLookup to_memory(const core::LatticeIndex &global_cell) const noexcept
        {
            MemoryLookup result;
            const int periods[3] = {grid_->box().hi.x, grid_->box().hi.y, grid_->box().hi.z};
            const bool wrap[3] = {grid_->periodic(0), grid_->periodic(1), grid_->periodic(2)};
            const std::int64_t global_values[3] = {global_cell.x, global_cell.y, global_cell.z};
            const std::int64_t offsets[3] = {static_cast<std::int64_t>(block_->off_x()),
                                             static_cast<std::int64_t>(block_->off_y()),
                                             static_cast<std::int64_t>(block_->off_z())};
            const std::int64_t halos[3] = {block_->halo_x(), block_->halo_y(), block_->halo_z()};
            const std::int64_t counts[3] = {static_cast<std::int64_t>(block_->nx()),
                                            static_cast<std::int64_t>(block_->ny()),
                                            static_cast<std::int64_t>(block_->nz())};

            int matches = 0;
            core::Index found_index = 0;
            for (int shift_x = wrap[0] ? -1 : 0; shift_x <= (wrap[0] ? 1 : 0); ++shift_x)
            {
                const std::int64_t local_x =
                    global_values[0] + shift_x * periods[0] - offsets[0] + halos[0];
                if (local_x < 0 || local_x >= counts[0])
                    continue;
                for (int shift_y = wrap[1] ? -1 : 0; shift_y <= (wrap[1] ? 1 : 0); ++shift_y)
                {
                    const std::int64_t local_y =
                        global_values[1] + shift_y * periods[1] - offsets[1] + halos[1];
                    if (local_y < 0 || local_y >= counts[1])
                        continue;
                    for (int shift_z = wrap[2] ? -1 : 0; shift_z <= (wrap[2] ? 1 : 0); ++shift_z)
                    {
                        const std::int64_t local_z =
                            global_values[2] + shift_z * periods[2] - offsets[2] + halos[2];
                        if (local_z < 0 || local_z >= counts[2])
                            continue;
                        ++matches;
                        if (matches == 1)
                        {
                            found_index = core::lattice_flat_index(
                                core::LatticeIndex{static_cast<int>(local_x),
                                                   static_cast<int>(local_y),
                                                   static_cast<int>(local_z)},
                                block_->nx(), block_->ny());
                        }
                    }
                }
            }

            if (matches == 1)
            {
                result.status = MemoryLookupStatus::Found;
                result.index = found_index;
            }
            else if (matches > 1)
            {
                result.status = MemoryLookupStatus::Ambiguous;
            }
            return result;
        }

        /// AMR 预留：当前块层级。
        int level() const noexcept
        {
            return block_->level();
        }

        /// AMR 预留：把块全局坐标换算到父层坐标，接口与 GridGeometry 保持一致。
        core::LatticeIndex parent_cell(
            const core::LatticeIndex &global_cell,
            int refinement_ratio) const
        {
            return grid_->parent_cell(global_cell, refinement_ratio);
        }

        core::LatticeIndex parent_cell(const core::LatticeIndex &global_cell) const
        {
            return grid_->parent_cell(global_cell, grid_->refinement_ratio());
        }

        /// AMR 预留：父层全局单元对应的子层半开盒。
        core::LatticeBox child_cell_box(
            const core::LatticeIndex &parent_global_cell,
            int refinement_ratio) const
        {
            return grid_->child_cell_box(parent_global_cell, refinement_ratio);
        }

        core::LatticeBox child_cell_box(const core::LatticeIndex &parent_global_cell) const
        {
            return grid_->child_cell_box(parent_global_cell, grid_->refinement_ratio());
        }

        bool contains_inner_memory(const core::LatticeIndex &memory_cell) const noexcept
        {
            return memory_cell.x >= block_->halo_x() &&
                   memory_cell.x < static_cast<int>(block_->nx()) - block_->halo_x() &&
                   memory_cell.y >= block_->halo_y() &&
                   memory_cell.y < static_cast<int>(block_->ny()) - block_->halo_y() &&
                   memory_cell.z >= block_->halo_z() &&
                   memory_cell.z < static_cast<int>(block_->nz()) - block_->halo_z();
        }

        /// 不做周期图像搜索的全局到本地映射，用于只关注块内区唯一归属的查询。
        MemoryLookup to_memory_unwrapped(const core::LatticeIndex &global_cell) const noexcept
        {
            const std::int64_t lx = static_cast<std::int64_t>(global_cell.x) -
                                    static_cast<std::int64_t>(block_->off_x()) + block_->halo_x();
            const std::int64_t ly = static_cast<std::int64_t>(global_cell.y) -
                                    static_cast<std::int64_t>(block_->off_y()) + block_->halo_y();
            const std::int64_t lz = static_cast<std::int64_t>(global_cell.z) -
                                    static_cast<std::int64_t>(block_->off_z()) + block_->halo_z();
            if (lx < 0 || lx >= static_cast<std::int64_t>(block_->nx()) || ly < 0 ||
                ly >= static_cast<std::int64_t>(block_->ny()) || lz < 0 ||
                lz >= static_cast<std::int64_t>(block_->nz()))
            {
                return {};
            }
            MemoryLookup result;
            result.status = MemoryLookupStatus::Found;
            result.index = core::lattice_flat_index(core::LatticeIndex{static_cast<int>(lx),
                                                                       static_cast<int>(ly),
                                                                       static_cast<int>(lz)},
                                                    block_->nx(), block_->ny());
            return result;
        }

        /// 前置条件：memory_cell 位于 memory_box() 内。
        core::Index to_memory_index(const core::LatticeIndex &memory_cell) const noexcept
        {
            assert(contains_memory(memory_cell));
            return core::lattice_flat_index(memory_cell, block_->nx(), block_->ny());
        }

        /// 前置条件：memory_index 小于 block().total_nodes()。
        core::LatticeIndex from_memory_index(core::Index memory_index) const noexcept
        {
            assert(memory_index < block_->total_nodes());
            return core::lattice_coords_from_flat(memory_index, block_->nx(), block_->ny());
        }

        /// 批量遍历全部内存节点（含 halo），坐标按行递增推进，避免逐节点除法取模。
        /// visitor(memory_cell, global_cell, memory_index) 按 z→y→x 顺序调用。
        template <class Visitor> void for_each_memory_cell(Visitor &&visitor) const
        {
            Visitor &callable = visitor;
            for_each_cell_range(0, static_cast<int>(block_->nx()), 0,
                                static_cast<int>(block_->ny()), 0, static_cast<int>(block_->nz()),
                                callable);
        }

        /// 批量遍历块内区节点，访问器约定与 for_each_memory_cell 相同。
        template <class Visitor> void for_each_inner_cell(Visitor &&visitor) const
        {
            Visitor &callable = visitor;
            const int hx = block_->halo_x();
            const int hy = block_->halo_y();
            const int hz = block_->halo_z();
            for_each_cell_range(hx, static_cast<int>(block_->nx()) - hx, hy,
                                static_cast<int>(block_->ny()) - hy, hz,
                                static_cast<int>(block_->nz()) - hz, callable);
        }

        BlockTransform transform() const noexcept
        {
            BlockTransform result;
            result.origin_x = static_cast<int>(block_->off_x());
            result.origin_y = static_cast<int>(block_->off_y());
            result.origin_z = static_cast<int>(block_->off_z());
            result.halo_x = block_->halo_x();
            result.halo_y = block_->halo_y();
            result.halo_z = block_->halo_z();
            result.nx = static_cast<int>(block_->nx());
            result.ny = static_cast<int>(block_->ny());
            result.nz = static_cast<int>(block_->nz());
            const core::LatticeIndex extents = grid_->dims();
            result.global_nx = extents.x;
            result.global_ny = extents.y;
            result.global_nz = extents.z;
            result.periodic_mask = 0;
            if (grid_->periodic(0))
                result.periodic_mask = static_cast<std::uint8_t>(result.periodic_mask | 1u);
            if (grid_->periodic(1))
                result.periodic_mask = static_cast<std::uint8_t>(result.periodic_mask | 2u);
            if (grid_->periodic(2))
                result.periodic_mask = static_cast<std::uint8_t>(result.periodic_mask | 4u);
            return result;
        }

      private:
        template <class Visitor>
        void for_each_cell_range(int mx0, int mx1, int my0, int my1, int mz0, int mz1,
                                 Visitor &visitor) const
        {
            for (int mz = mz0; mz < mz1; ++mz)
            {
                for (int my = my0; my < my1; ++my)
                {
                    for (int mx = mx0; mx < mx1; ++mx)
                    {
                        const core::LatticeIndex memory_cell{mx, my, mz};
                        visitor(memory_cell, to_global(memory_cell), to_memory_index(memory_cell));
                    }
                }
            }
        }

        static void validate_block(const BlockDomain &block)
        {
            ASSERT_ENSURE(block.nx() > 0 && block.ny() > 0 && block.nz() > 0,
                          ConfigValidationFailed, "BlockGeometry",
                          "block " + std::to_string(block.block_id()) +
                              " has empty local dimensions (" + std::to_string(block.nx()) + " x " +
                              std::to_string(block.ny()) + " x " + std::to_string(block.nz()) +
                              ")");
            ASSERT_ENSURE(block.halo_x() >= 0 && block.halo_y() >= 0 && block.halo_z() >= 0,
                          ConfigValidationFailed, "BlockGeometry",
                          "block " + std::to_string(block.block_id()) +
                              " has negative halo thickness");
            const std::int64_t halo_x = block.halo_x();
            const std::int64_t halo_y = block.halo_y();
            const std::int64_t halo_z = block.halo_z();
            ASSERT_ENSURE(2 * halo_x <= static_cast<std::int64_t>(block.nx()) &&
                              2 * halo_y <= static_cast<std::int64_t>(block.ny()) &&
                              2 * halo_z <= static_cast<std::int64_t>(block.nz()),
                          ConfigValidationFailed, "BlockGeometry",
                          "block " + std::to_string(block.block_id()) +
                              " halo thickness exceeds its local dimensions");

            constexpr core::Index kMaxIndex = std::numeric_limits<core::Index>::max();
            constexpr core::Index kMaxInt =
                static_cast<core::Index>(std::numeric_limits<int>::max());
            ASSERT_ENSURE(block.nx() <= kMaxIndex / block.ny(), ConfigValidationFailed,
                          "BlockGeometry",
                          "block " + std::to_string(block.block_id()) +
                              " node count overflows the storage index");
            const core::Index xy = block.nx() * block.ny();
            ASSERT_ENSURE(block.nz() <= kMaxIndex / xy, ConfigValidationFailed, "BlockGeometry",
                          "block " + std::to_string(block.block_id()) +
                              " node count overflows the storage index");
            ASSERT_ENSURE(block.nx() <= kMaxInt && block.ny() <= kMaxInt && block.nz() <= kMaxInt &&
                              block.off_x() <= kMaxInt && block.off_y() <= kMaxInt &&
                              block.off_z() <= kMaxInt &&
                              static_cast<core::Index>(block.halo_x()) <= kMaxInt &&
                              static_cast<core::Index>(block.halo_y()) <= kMaxInt &&
                              static_cast<core::Index>(block.halo_z()) <= kMaxInt,
                          ConfigValidationFailed, "BlockGeometry",
                          "block " + std::to_string(block.block_id()) +
                              " exceeds the signed lattice coordinate range");
            const std::int64_t max_int = std::numeric_limits<int>::max();
            ASSERT_ENSURE(static_cast<std::int64_t>(block.off_x()) +
                                      static_cast<std::int64_t>(block.nx()) <=
                                  max_int &&
                              static_cast<std::int64_t>(block.off_y()) +
                                      static_cast<std::int64_t>(block.ny()) <=
                                  max_int &&
                              static_cast<std::int64_t>(block.off_z()) +
                                      static_cast<std::int64_t>(block.nz()) <=
                                  max_int,
                          ConfigValidationFailed, "BlockGeometry",
                          "block " + std::to_string(block.block_id()) +
                              " memory extent exceeds the signed lattice coordinate range");
        }

        const BlockDomain *block_ = nullptr;
        const GridGeometry *grid_ = nullptr;
    };
} // namespace opencal::domain
