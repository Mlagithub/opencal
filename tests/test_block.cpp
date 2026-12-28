#include <OpenCAL/OpenCAL.hpp>
#include <OpenCAL/domain/block_geometry.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>

#include <gtest/gtest.h>

using namespace opencal;
using namespace opencal::domain;
using namespace opencal::core;
using namespace opencal::core::lattice;

namespace
{
    constexpr int kOffsetX = 100;
    constexpr int kOffsetY = 200;
    constexpr int kGlobalExtent = 1000;
    constexpr int kBlockExtent = 32;
    constexpr int kLastLocal = kBlockExtent - 1;
    constexpr int kHaloBlockSize = 34;
    constexpr int kCornerX = 5;

    core::Index flat_index_for(const BlockDomain &block, int x, int y, int z)
    {
        return core::lattice_flat_index(core::LatticeIndex{x, y, z}, static_cast<int>(block.nx()),
                                        static_cast<int>(block.ny()));
    }
} // namespace

// =============================================================================
//  Constructors & accessors
// =============================================================================

TEST(BlockTest, UniformHaloConstructor)
{
    // 均匀 halo 构造器给三个轴同一个厚度，只有每轴局部尺寸都不小于两倍厚度时合法。
    BlockDomain b(0, kBlockExtent, kBlockExtent, kBlockExtent, 1);
    EXPECT_EQ(b.block_id(), 0);
    EXPECT_EQ(b.nx(), 32);
    EXPECT_EQ(b.ny(), 32);
    EXPECT_EQ(b.nz(), 32);
    EXPECT_EQ(b.halo_x(), 1);
    EXPECT_EQ(b.halo_y(), 1);
    EXPECT_EQ(b.halo_z(), 1);
    EXPECT_EQ(b.halo_radius(), 1);
    // Defaults
    EXPECT_EQ(b.off_x(), 0);
    EXPECT_EQ(b.off_y(), 0);
    EXPECT_EQ(b.off_z(), 0);
    EXPECT_EQ(b.level(), 0);
    EXPECT_FALSE(b.per_x());
    EXPECT_FALSE(b.per_y());
    EXPECT_FALSE(b.per_z());
}

TEST(BlockTest, PerDimHaloConstructor)
{
    BlockDomain b(1, 64, 64, 32, 1, 1, 0);
    EXPECT_EQ(b.halo_x(), 1);
    EXPECT_EQ(b.halo_y(), 1);
    EXPECT_EQ(b.halo_z(), 0);
    EXPECT_EQ(b.halo_radius(), 1);
    EXPECT_EQ(b.inner_z_begin(), 0);
    EXPECT_EQ(b.inner_z_end(), 32);
}

TEST(BlockTest, FullConstructor)
{
    BlockDomain b(2, 48, 48, 24, 1, 1, 1, 100, 200, 0, 2, true, false, false);
    EXPECT_EQ(b.block_id(), 2);
    EXPECT_EQ(b.nx(), 48);
    EXPECT_EQ(b.ny(), 48);
    EXPECT_EQ(b.nz(), 24);
    EXPECT_EQ(b.halo_x(), 1);
    EXPECT_EQ(b.halo_y(), 1);
    EXPECT_EQ(b.halo_z(), 1);
    EXPECT_EQ(b.off_x(), 100);
    EXPECT_EQ(b.off_y(), 200);
    EXPECT_EQ(b.off_z(), 0);
    EXPECT_EQ(b.level(), 2);
    EXPECT_TRUE(b.per_x());
    EXPECT_FALSE(b.per_y());
    EXPECT_FALSE(b.per_z());
}

TEST(BlockTest, Setters)
{
    constexpr int kDefaultExtent = 10;
    BlockDomain b(0, kDefaultExtent, kDefaultExtent, kDefaultExtent);
    b.set_global_offset(5, 10, 15);
    EXPECT_EQ(b.off_x(), 5);
    EXPECT_EQ(b.off_y(), 10);
    EXPECT_EQ(b.off_z(), 15);

    b.set_level(3);
    EXPECT_EQ(b.level(), 3);

    b.set_periodicity(true, true, false);
    EXPECT_TRUE(b.per_x());
    EXPECT_TRUE(b.per_y());
    EXPECT_FALSE(b.per_z());
}

// =============================================================================
//  Inner range queries
// =============================================================================

TEST(BlockTest, InnerRanges_UniformHalo)
{
    BlockDomain b(0, 32, 32, 32, 2);
    EXPECT_EQ(b.inner_x_begin(), 2);
    EXPECT_EQ(b.inner_x_end(), 30);
    EXPECT_EQ(b.inner_y_begin(), 2);
    EXPECT_EQ(b.inner_y_end(), 30);
    EXPECT_EQ(b.inner_z_begin(), 2);
    EXPECT_EQ(b.inner_z_end(), 30);
    EXPECT_EQ(b.Nx_phys(), 28);
    EXPECT_EQ(b.Ny_phys(), 28);
    EXPECT_EQ(b.Nz_phys(), 28);
    EXPECT_EQ(b.num_inner_nodes(), 28 * 28 * 28);
}

TEST(BlockTest, InnerRanges_NoHalo)
{
    BlockDomain b(0, 16, 16, 1, 0);
    EXPECT_EQ(b.inner_x_begin(), 0);
    EXPECT_EQ(b.inner_x_end(), 16);
    EXPECT_EQ(b.num_inner_nodes(), 16 * 16);
}

// =============================================================================
//  Member coordinate mapping — 2D
// =============================================================================

TEST(BlockTest, MemberIndexToCoord_2D)
{
    const GridGeometry grid(4, 3, 1);
    EXPECT_EQ(grid.coords(0), (LatticeIndex{0, 0, 0}));
    EXPECT_EQ(grid.coords(3), (LatticeIndex{3, 0, 0}));
    EXPECT_EQ(grid.coords(4), (LatticeIndex{0, 1, 0}));
    EXPECT_EQ(grid.coords(11), (LatticeIndex{3, 2, 0}));
}

TEST(BlockTest, MemberCoordToIndex_2D)
{
    const GridGeometry grid(4, 3, 1);
    EXPECT_EQ(grid.flat_index({0, 0, 0}), 0);
    EXPECT_EQ(grid.flat_index({3, 0, 0}), 3);
    EXPECT_EQ(grid.flat_index({0, 1, 0}), 4);
    EXPECT_EQ(grid.flat_index({3, 2, 0}), 11);
}

TEST(BlockTest, MemberRoundtrip_2D)
{
    const GridGeometry grid(4, 3, 1);
    for (Index idx = 0; idx < 12; ++idx)
    {
        const LatticeIndex cell = grid.coords(idx);
        EXPECT_EQ(grid.flat_index(cell), idx);
    }
}

// =============================================================================
//  Member coordinate mapping — 3D
// =============================================================================

TEST(BlockTest, MemberIndexToCoord_3D)
{
    const GridGeometry grid(4, 3, 2);
    EXPECT_EQ(grid.coords(0), (LatticeIndex{0, 0, 0}));
    EXPECT_EQ(grid.coords(12), (LatticeIndex{0, 0, 1}));
    EXPECT_EQ(grid.coords(23), (LatticeIndex{3, 2, 1}));
}

TEST(BlockTest, MemberCoordToIndex_3D)
{
    const GridGeometry grid(4, 3, 2);
    EXPECT_EQ(grid.flat_index({0, 0, 0}), 0);
    EXPECT_EQ(grid.flat_index({3, 0, 0}), 3);
    EXPECT_EQ(grid.flat_index({0, 2, 0}), 8);
    EXPECT_EQ(grid.flat_index({0, 0, 1}), 12);
    EXPECT_EQ(grid.flat_index({3, 2, 1}), 23);
}

TEST(BlockTest, MemberRoundtrip_3D)
{
    const GridGeometry grid(4, 3, 2);
    for (Index idx = 0; idx < 24; ++idx)
    {
        const LatticeIndex cell = grid.coords(idx);
        EXPECT_EQ(grid.flat_index(cell), idx);
    }
}

// =============================================================================
//  Canonical flat index helpers
// =============================================================================

TEST(BlockTest, StaticIndexToCoord_3D)
{
    EXPECT_EQ(core::lattice_coords_from_flat(0, 4, 3), (LatticeIndex{0, 0, 0}));
    EXPECT_EQ(core::lattice_coords_from_flat(12, 4, 3), (LatticeIndex{0, 0, 1}));
    EXPECT_EQ(core::lattice_coords_from_flat(23, 4, 3), (LatticeIndex{3, 2, 1}));
}

TEST(BlockTest, StaticIndexToCoord_2D)
{
    EXPECT_EQ(core::lattice_coords_from_flat(0, 4, 3), (LatticeIndex{0, 0, 0}));
    EXPECT_EQ(core::lattice_coords_from_flat(11, 4, 3), (LatticeIndex{3, 2, 0}));
}

TEST(BlockTest, StaticCoordToIndex_3D)
{
    EXPECT_EQ(core::lattice_flat_index({0, 0, 0}, 4, 3), 0);
    EXPECT_EQ(core::lattice_flat_index({3, 2, 1}, 4, 3), 23);
}

TEST(BlockTest, StaticCoordToIndex_2D)
{
    EXPECT_EQ(core::lattice_flat_index({0, 0, 0}, 4, 3), 0);
    EXPECT_EQ(core::lattice_flat_index({3, 2, 0}, 4, 3), 11);
}

TEST(BlockTest, StaticMatchesMember_2D)
{
    const GridGeometry grid(5, 4, 1);
    for (Index idx = 0; idx < 20; ++idx)
    {
        const core::LatticeIndex cell = grid.coords(idx);
        EXPECT_EQ(cell.z, 0);
        EXPECT_EQ(grid.flat_index(cell), idx);
    }
}

TEST(BlockTest, StaticMatchesMember_3D)
{
    const GridGeometry grid(5, 4, 3);
    for (Index idx = 0; idx < 60; ++idx)
    {
        const core::LatticeIndex cell = grid.coords(idx);
        EXPECT_EQ(grid.flat_index(cell), idx);
    }
}

// =============================================================================
//  Global-local mapping
// =============================================================================

TEST(BlockTest, LocalToGlobal)
{
    BlockDomain b(0, 34, 34, 1, 1, 1, 0, // 32x32 phys, halo=1
                  100, 200, 0);          // global offset
    const GridGeometry global_grid(1000, 1000, 1);
    const BlockGeometry geometry(b, global_grid);

    EXPECT_EQ(geometry.to_global({1, 1, 0}), (LatticeIndex{100, 200, 0}));
    EXPECT_EQ(geometry.to_global({3, 3, 0}), (LatticeIndex{102, 202, 0}));
    EXPECT_EQ(geometry.to_global({kBlockExtent, kBlockExtent, 0}),
              (LatticeIndex{kOffsetX + kBlockExtent - 1, kOffsetY + kBlockExtent - 1, 0}));
}

TEST(BlockTest, GlobalToLocal_InBounds)
{
    // Use halo=0 for clear semantics: off_x is the global coordinate of
    // the block's first memory cell (index 0).
    BlockDomain b(0, kBlockExtent, kBlockExtent, 1, // id, Nx, Ny, Nz
                  0, 0, 0,                          // hx, hy, hz
                  kOffsetX, kOffsetY, 0);           // off_x, off_y, off_z
    const GridGeometry global_grid(kGlobalExtent, kGlobalExtent, 1);
    const BlockGeometry geometry(b, global_grid);

    // Global offset → block memory index 0
    auto lookup = geometry.to_memory_unwrapped({kOffsetX, kOffsetY, 0});
    ASSERT_TRUE(lookup.ok());
    EXPECT_EQ(lookup.index, 0);

    // Last physical cell → block memory index (31, 31) = 31*32+31 = 1023
    lookup = geometry.to_memory_unwrapped({kOffsetX + kLastLocal, kOffsetY + kLastLocal, 0});
    ASSERT_TRUE(lookup.ok());
    EXPECT_EQ(lookup.index, kLastLocal * kBlockExtent + kLastLocal);
}

TEST(BlockTest, GlobalToLocal_OutOfBounds)
{
    BlockDomain b(0, 32, 32, 1, // id, Nx, Ny, Nz
                  0, 0, 0,      // hx, hy, hz
                  0, 0, 0);     // off_x, off_y, off_z
    const GridGeometry global_grid(kGlobalExtent, kGlobalExtent, 1);
    const BlockGeometry geometry(b, global_grid);
    EXPECT_FALSE(geometry.to_memory_unwrapped({-1, 0, 0}).ok());
    EXPECT_FALSE(geometry.to_memory_unwrapped({32, 0, 0}).ok());
    EXPECT_FALSE(geometry.to_memory_unwrapped({0, 0, kOffsetX}).ok());
}

TEST(BlockTest, GlobalToLocal_InBounds_NoHalo)
{
    BlockDomain b(0, kBlockExtent, kBlockExtent, 1, // id, Nx, Ny, Nz
                  0, 0, 0,                          // hx, hy, hz
                  kOffsetX, kOffsetY, 0);           // off_x, off_y, off_z
    const GridGeometry global_grid(kGlobalExtent, kGlobalExtent, 1);
    const BlockGeometry geometry(b, global_grid);
    // Global offset is the first cell's global coordinate
    auto lookup = geometry.to_memory_unwrapped({kOffsetX, kOffsetY, 0});
    ASSERT_TRUE(lookup.ok());
    EXPECT_EQ(lookup.index, 0);

    lookup = geometry.to_memory_unwrapped({kOffsetX + kLastLocal, kOffsetY + kLastLocal, 0});
    ASSERT_TRUE(lookup.ok());
    // (31, 31, 0) in 32x32 grid
    EXPECT_EQ(lookup.index, kLastLocal * kBlockExtent + kLastLocal);
}

TEST(BlockTest, GlobalIndex_Static)
{
    const GridGeometry global_grid(100, 50, 1);
    const Index gidx = global_grid.flat_index({3, 2, 1});
    const Index expected = 1 * 50 * 100 + 2 * 100 + 3;
    EXPECT_EQ(gidx, expected);
}

TEST(BlockTest, GlobalMemoryBoxMatchesBlockMemoryLayout)
{
    BlockDomain b(0, kHaloBlockSize, kHaloBlockSize, 1, 1, 1, 0, kOffsetX, kOffsetY, 0);
    const GridGeometry global_grid(kGlobalExtent, kGlobalExtent, 1);
    const BlockGeometry geometry(b, global_grid);
    const LatticeBox bounds = geometry.global_memory_box();
    const LatticeIndex origin{kOffsetX - 1, kOffsetY - 1, 0};
    const LatticeIndex end{kOffsetX - 1 + kHaloBlockSize, kOffsetY - 1 + kHaloBlockSize, 1};
    EXPECT_EQ(bounds, (LatticeBox{origin, end}));
}

// =============================================================================
//  neighbor<L> template method
// =============================================================================

TEST(BlockTest, Neighbor_D2Q9_Interior)
{
    BlockDomain b(0, 5, 5, 1, 0);
    // Center node at (2,2) → idx=12
    Index idx = flat_index_for(b, 2, 2, 0);
    for (int dir = 0; dir < D2Q9::Q; ++dir)
    {
        auto opt = b.neighbor<D2Q9>(idx, dir);
        EXPECT_TRUE(opt.has_value()) << "Dir " << dir;
    }
}

TEST(BlockTest, Neighbor_D2Q9_Corner)
{
    BlockDomain b(0, 5, 5, 1, 0);
    // Corner (0,0) → idx=0
    Index idx = 0;
    // East (dir=1: +1,0) in bounds
    EXPECT_TRUE(b.neighbor<D2Q9>(idx, 1).has_value());
    // West (dir=3: -1,0) out of bounds
    EXPECT_FALSE(b.neighbor<D2Q9>(idx, 3).has_value());
    // South (dir=4: 0,-1) out of bounds
    EXPECT_FALSE(b.neighbor<D2Q9>(idx, 4).has_value());
}

TEST(BlockTest, Neighbor_D2Q9_CorrectValue)
{
    BlockDomain b(0, 4, 3, 1, 0);
    Index idx = 1;                       // (1,0)
    auto opt = b.neighbor<D2Q9>(idx, 1); // east → (2,0)
    ASSERT_TRUE(opt.has_value());
    EXPECT_EQ(*opt, 2);
}

TEST(BlockTest, Neighbor_D2Q9_PeriodicX)
{
    BlockDomain b(0, 5, 5, 1, 0, 0, 0, // no halo
                  0, 0, 0, 0,          // no offset, level 0
                  true, false, false); // periodic in X
    // Left edge (0,2) → idx=10; west neighbor (dir=3: -1,0) wraps to (4,2)=14
    Index idx = flat_index_for(b, 0, 2, 0);
    auto opt = b.neighbor<D2Q9>(idx, 3); // west (dir 3: {-1,0})
    ASSERT_TRUE(opt.has_value());
    // wrapped: x=4, y=2 → 2*5+4=14
    EXPECT_EQ(*opt, 14);
}

TEST(BlockTest, Neighbor_D3Q19_Interior)
{
    BlockDomain b(0, 5, 5, 5, 0);
    Index idx = flat_index_for(b, 2, 2, 2);
    for (int dir = 0; dir < D3Q19::Q; ++dir)
    {
        auto opt = b.neighbor<D3Q19>(idx, dir);
        EXPECT_TRUE(opt.has_value()) << "Dir " << dir;
    }
}

TEST(BlockTest, Neighbor_D3Q19_MemberMatchesGridGeometry)
{
    BlockDomain b(0, 5, 5, 5, 0);
    const GridGeometry geometry(b.nx(), b.ny(), b.nz(), b.per_x(), b.per_y(), b.per_z());
    for (Index idx = 0; idx < 125; ++idx)
    {
        for (int dir = 0; dir < D3Q19::Q; ++dir)
        {
            auto member_result = b.neighbor<D3Q19>(idx, dir);
            auto geometry_result = geometry.neighbor_index<D3Q19>(idx, dir);
            EXPECT_EQ(member_result.has_value(), geometry_result.has_value())
                << "idx=" << idx << " dir=" << dir;
            if (member_result.has_value())
            {
                EXPECT_EQ(*member_result, *geometry_result) << "idx=" << idx << " dir=" << dir;
            }
        }
    }
}

// =============================================================================
//  precompute_offsets<L> template method
// =============================================================================

TEST(BlockTest, PrecomputeOffsets_D2Q9)
{
    BlockDomain b(0, 10, 10, 1, 0);
    auto off = b.precompute_offsets<D2Q9>();
    auto old_off = NeighborOffsets<D2Q9>::compute(10, 10);

    for (int i = 0; i < D2Q9::Q; ++i)
    {
        EXPECT_EQ(off.gather_offset[i], old_off.gather_offset[i]) << "Dir " << i;
    }
}

TEST(BlockTest, PrecomputeOffsets_D3Q19)
{
    BlockDomain b(0, 8, 8, 8, 0);
    auto off = b.precompute_offsets<D3Q19>();
    auto old_off = NeighborOffsets<D3Q19>::compute(8, 8, 8);

    for (int i = 0; i < D3Q19::Q; ++i)
    {
        EXPECT_EQ(off.gather_offset[i], old_off.gather_offset[i]) << "Dir " << i;
    }
}

TEST(BlockTest, PrecomputeOffsets_D3Q27)
{
    BlockDomain b(0, 8, 8, 8, 0);
    auto off = b.precompute_offsets<D3Q27>();
    auto old_off = NeighborOffsets<D3Q27>::compute(8, 8, 8);

    for (int i = 0; i < D3Q27::Q; ++i)
    {
        EXPECT_EQ(off.gather_offset[i], old_off.gather_offset[i]) << "Dir " << i;
    }
}

// =============================================================================
//  is_inner<L> template method
// =============================================================================

TEST(BlockTest, IsInner_D2Q9_Interior)
{
    BlockDomain b(0, 10, 10, 1, 0);
    // Node (5,5) — all neighbours in-bounds
    Index idx = flat_index_for(b, kCornerX, kCornerX, 0);
    EXPECT_TRUE(b.is_inner<D2Q9>(idx));
}

TEST(BlockTest, IsInner_D2Q9_Boundary)
{
    BlockDomain b(0, 10, 10, 1, 0);
    // Corner (0,0) — neighbours out of bounds
    EXPECT_FALSE(b.is_inner<D2Q9>(0));
    // Edge (0,5)
    EXPECT_FALSE(b.is_inner<D2Q9>(flat_index_for(b, 0, 5, 0)));
    // Edge (9,5)
    EXPECT_FALSE(b.is_inner<D2Q9>(flat_index_for(b, 9, 5, 0)));
}

TEST(BlockTest, IsInner_D3Q19)
{
    BlockDomain b(0, 10, 10, 10, 0);
    EXPECT_TRUE(b.is_inner<D3Q19>(flat_index_for(b, 3, 3, 3)));
    EXPECT_FALSE(b.is_inner<D3Q19>(flat_index_for(b, 0, 5, 5)));
    EXPECT_FALSE(b.is_inner<D3Q19>(flat_index_for(b, 5, 5, 0)));
}

TEST(BlockTest, IsInner_D3Q27)
{
    BlockDomain b(0, 10, 10, 10, 0);
    // D3Q27 has corner neighbours (±1,±1,±1) — need at least 1 layer
    EXPECT_TRUE(b.is_inner<D3Q27>(flat_index_for(b, 1, 3, 3)));
    EXPECT_FALSE(b.is_inner<D3Q27>(flat_index_for(b, 0, 5, 5)));
}

// =============================================================================
//  Total nodes consistency
// =============================================================================

TEST(BlockTest, TotalNodes)
{
    BlockDomain b(0, 32, 32, 16, 1);
    EXPECT_EQ(b.total_nodes(), 32u * 32 * 16);
}
