#include <gtest/gtest.h>
#include <OpenCAL/OpenCAL.hpp>

using namespace opencal;
using namespace opencal::domain;
using namespace opencal::core;
using namespace opencal::core::lattice;

// =============================================================================
//  Constructors & accessors
// =============================================================================

TEST(BlockTest, UniformHaloConstructor_BackwardCompatible) {
    BlockDomain b(0, 32, 32, 1, 1);
    EXPECT_EQ(b.block_id(), 0);
    EXPECT_EQ(b.nx(), 32);
    EXPECT_EQ(b.ny(), 32);
    EXPECT_EQ(b.nz(), 1);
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

TEST(BlockTest, PerDimHaloConstructor) {
    BlockDomain b(1, 64, 64, 32, 1, 1, 0);
    EXPECT_EQ(b.halo_x(), 1);
    EXPECT_EQ(b.halo_y(), 1);
    EXPECT_EQ(b.halo_z(), 0);
    EXPECT_EQ(b.halo_radius(), 1);
    EXPECT_EQ(b.inner_z_begin(), 0);
    EXPECT_EQ(b.inner_z_end(), 32);
}

TEST(BlockTest, FullConstructor) {
    BlockDomain b(2, 48, 48, 24, 1, 1, 1,
                   100, 200, 0, 2, true, false, false);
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

TEST(BlockTest, Setters) {
    BlockDomain b(0, 10, 10);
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

TEST(BlockTest, InnerRanges_UniformHalo) {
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

TEST(BlockTest, InnerRanges_NoHalo) {
    BlockDomain b(0, 16, 16, 1, 0);
    EXPECT_EQ(b.inner_x_begin(), 0);
    EXPECT_EQ(b.inner_x_end(), 16);
    EXPECT_EQ(b.num_inner_nodes(), 16 * 16);
}

// =============================================================================
//  Member coordinate mapping — 2D
// =============================================================================

TEST(BlockTest, MemberIndexToCoord_2D) {
    BlockDomain b(0, 4, 3, 1, 0);
    int x, y, z;
    b.index_to_coord(0, x, y, z);
    EXPECT_EQ(x, 0); EXPECT_EQ(y, 0); EXPECT_EQ(z, 0);
    b.index_to_coord(3, x, y, z);
    EXPECT_EQ(x, 3); EXPECT_EQ(y, 0); EXPECT_EQ(z, 0);
    b.index_to_coord(4, x, y, z);
    EXPECT_EQ(x, 0); EXPECT_EQ(y, 1); EXPECT_EQ(z, 0);
    b.index_to_coord(11, x, y, z);
    EXPECT_EQ(x, 3); EXPECT_EQ(y, 2); EXPECT_EQ(z, 0);
}

TEST(BlockTest, MemberCoordToIndex_2D) {
    BlockDomain b(0, 4, 3, 1, 0);
    EXPECT_EQ(b.coord_to_index(0, 0, 0), 0);
    EXPECT_EQ(b.coord_to_index(3, 0, 0), 3);
    EXPECT_EQ(b.coord_to_index(0, 1, 0), 4);
    EXPECT_EQ(b.coord_to_index(3, 2, 0), 11);
}

TEST(BlockTest, MemberRoundtrip_2D) {
    BlockDomain b(0, 4, 3, 1, 0);
    for (Index idx = 0; idx < 12; ++idx) {
        int x, y, z;
        b.index_to_coord(idx, x, y, z);
        Index back = b.coord_to_index(x, y, z);
        EXPECT_EQ(back, idx);
    }
}

// =============================================================================
//  Member coordinate mapping — 3D
// =============================================================================

TEST(BlockTest, MemberIndexToCoord_3D) {
    BlockDomain b(0, 4, 3, 2, 0);
    int x, y, z;
    b.index_to_coord(0, x, y, z);
    EXPECT_EQ(x, 0); EXPECT_EQ(y, 0); EXPECT_EQ(z, 0);
    b.index_to_coord(12, x, y, z);
    EXPECT_EQ(x, 0); EXPECT_EQ(y, 0); EXPECT_EQ(z, 1);
    b.index_to_coord(23, x, y, z);
    EXPECT_EQ(x, 3); EXPECT_EQ(y, 2); EXPECT_EQ(z, 1);
}

TEST(BlockTest, MemberCoordToIndex_3D) {
    BlockDomain b(0, 4, 3, 2, 0);
    EXPECT_EQ(b.coord_to_index(0, 0, 0), 0);
    EXPECT_EQ(b.coord_to_index(3, 0, 0), 3);
    EXPECT_EQ(b.coord_to_index(0, 2, 0), 8);
    EXPECT_EQ(b.coord_to_index(0, 0, 1), 12);
    EXPECT_EQ(b.coord_to_index(3, 2, 1), 23);
}

TEST(BlockTest, MemberRoundtrip_3D) {
    BlockDomain b(0, 4, 3, 2, 0);
    for (Index idx = 0; idx < 24; ++idx) {
        int x, y, z;
        b.index_to_coord(idx, x, y, z);
        Index back = b.coord_to_index(x, y, z);
        EXPECT_EQ(back, idx);
    }
}

// =============================================================================
//  Static coordinate mapping
// =============================================================================

TEST(BlockTest, StaticIndexToCoord_3D) {
    core::Index x, y, z;
    BlockDomain::index_to_coord_static(0, 4, 3, x, y, z);
    EXPECT_EQ(x, 0); EXPECT_EQ(y, 0); EXPECT_EQ(z, 0);

    BlockDomain::index_to_coord_static(12, 4, 3, x, y, z);
    EXPECT_EQ(x, 0); EXPECT_EQ(y, 0); EXPECT_EQ(z, 1);

    BlockDomain::index_to_coord_static(23, 4, 3, x, y, z);
    EXPECT_EQ(x, 3); EXPECT_EQ(y, 2); EXPECT_EQ(z, 1);
}

TEST(BlockTest, StaticIndexToCoord_2D) {
    core::Index x, y;
    BlockDomain::index_to_coord_static(0, 4, x, y);
    EXPECT_EQ(x, 0); EXPECT_EQ(y, 0);

    BlockDomain::index_to_coord_static(11, 4, x, y);
    EXPECT_EQ(x, 3); EXPECT_EQ(y, 2);
}

TEST(BlockTest, StaticCoordToIndex_3D) {
    EXPECT_EQ(BlockDomain::coord_to_index_static(0, 0, 0, 4, 3), 0);
    EXPECT_EQ(BlockDomain::coord_to_index_static(3, 2, 1, 4, 3), 23);
}

TEST(BlockTest, StaticCoordToIndex_2D) {
    EXPECT_EQ(BlockDomain::coord_to_index_static(0, 0, 4), 0);
    EXPECT_EQ(BlockDomain::coord_to_index_static(3, 2, 4), 11);
}

TEST(BlockTest, StaticMatchesMember_2D) {
    BlockDomain b(0, 5, 4, 1, 0);
    for (Index idx = 0; idx < 20; ++idx) {
        core::Index sx, sy;
        BlockDomain::index_to_coord_static(idx, b.nx(), sx, sy);

        int mx, my, mz;
        b.index_to_coord(idx, mx, my, mz);
        EXPECT_EQ(static_cast<int>(sx), mx);
        EXPECT_EQ(static_cast<int>(sy), my);
        EXPECT_EQ(mz, 0);

        Index sback = BlockDomain::coord_to_index_static(sx, sy, b.nx());
        EXPECT_EQ(sback, idx);
    }
}

TEST(BlockTest, StaticMatchesMember_3D) {
    BlockDomain b(0, 5, 4, 3, 0);
    for (Index idx = 0; idx < 60; ++idx) {
        core::Index sx, sy, sz;
        BlockDomain::index_to_coord_static(idx, b.nx(), b.ny(), sx, sy, sz);

        int mx, my, mz;
        b.index_to_coord(idx, mx, my, mz);
        EXPECT_EQ(static_cast<int>(sx), mx);
        EXPECT_EQ(static_cast<int>(sy), my);
        EXPECT_EQ(static_cast<int>(sz), mz);

        Index sback = BlockDomain::coord_to_index_static(sx, sy, sz, b.nx(), b.ny());
        EXPECT_EQ(sback, idx);
    }
}

// =============================================================================
//  Global-local mapping
// =============================================================================

TEST(BlockTest, LocalToGlobal) {
    BlockDomain b(0, 34, 34, 1, 1, 1, 0,   // 32x32 phys, halo=1
                   100, 200, 0);              // global offset
    // Inner grid origin (halo=1) → global offset
    int gi, gj, gk;
    b.local_to_global(0, 0, 0, gi, gj, gk);
    EXPECT_EQ(gi, 100);
    EXPECT_EQ(gj, 200);
    EXPECT_EQ(gk, 0);

    b.local_to_global(31, 31, 0, gi, gj, gk);
    EXPECT_EQ(gi, 131);
    EXPECT_EQ(gj, 231);
    EXPECT_EQ(gk, 0);
}

TEST(BlockTest, GlobalToLocal_InBounds) {
    // Use halo=0 for clear semantics: off_x is the global coordinate of
    // the block's first memory cell (index 0).
    BlockDomain b(0, 32, 32, 1,   // id, Nx, Ny, Nz
                   0, 0, 0,        // hx, hy, hz (halo=0 for clear offset semantics)
                   100, 200, 0);   // off_x, off_y, off_z
    // Global (100, 200) → block memory index 0
    auto opt = b.global_to_local(100, 200, 0);
    ASSERT_TRUE(opt.has_value());
    EXPECT_EQ(*opt, 0);

    // Global (131, 231) → block memory index (31, 31) = 31*32+31 = 1023
    opt = b.global_to_local(131, 231, 0);
    ASSERT_TRUE(opt.has_value());
    EXPECT_EQ(*opt, 31 * 32 + 31);
}

TEST(BlockTest, GlobalToLocal_OutOfBounds) {
    BlockDomain b(0, 32, 32, 1,   // id, Nx, Ny, Nz
                   0, 0, 0,        // hx, hy, hz
                   0, 0, 0);       // off_x, off_y, off_z
    EXPECT_FALSE(b.global_to_local(-1, 0, 0).has_value());
    EXPECT_FALSE(b.global_to_local(32, 0, 0).has_value());
    EXPECT_FALSE(b.global_to_local(0, 0, 100).has_value());
}

TEST(BlockTest, GlobalToLocal_InBounds_NoHalo) {
    BlockDomain b(0, 32, 32, 1,   // id, Nx, Ny, Nz
                   0, 0, 0,        // hx, hy, hz
                   100, 200, 0);   // off_x, off_y, off_z
    // Global offset is the first cell's global coordinate
    auto opt = b.global_to_local(100, 200, 0);
    ASSERT_TRUE(opt.has_value());
    EXPECT_EQ(*opt, 0);

    opt = b.global_to_local(131, 231, 0);
    ASSERT_TRUE(opt.has_value());
    // (31, 31, 0) in 32x32 grid
    EXPECT_EQ(*opt, 31 * 32 + 31);
}

TEST(BlockTest, GlobalIndex_Static) {
    Index gidx = BlockDomain::global_index(3, 2, 1, 100, 50);
    // z * global_Ny * global_Nx + y * global_Nx + x
    Index expected = 1 * 50 * 100 + 2 * 100 + 3;
    EXPECT_EQ(gidx, expected);
}

// =============================================================================
//  AMR coordinate mapping
// =============================================================================

TEST(BlockTest, CoordToParent_DefaultRatio2) {
    BlockDomain b(0, 64, 64, 1, 0);
    int pi, pj, pk;
    b.coord_to_parent(4, 4, 0, pi, pj, pk);
    EXPECT_EQ(pi, 2);
    EXPECT_EQ(pj, 2);
    EXPECT_EQ(pk, 0);

    b.coord_to_parent(5, 5, 0, pi, pj, pk);
    EXPECT_EQ(pi, 2);  // integer division
    EXPECT_EQ(pj, 2);
}

TEST(BlockTest, CoordToChildRange_DefaultRatio2) {
    BlockDomain b(0, 64, 64, 1, 0);
    auto [lo, hi] = b.coord_to_child_range(2, 0);
    EXPECT_EQ(lo, 4);
    EXPECT_EQ(hi, 6);

    auto [lo2, hi2] = b.coord_to_child_range(0, 1);
    EXPECT_EQ(lo2, 0);
    EXPECT_EQ(hi2, 2);
}

// =============================================================================
//  neighbor<L> template method
// =============================================================================

TEST(BlockTest, Neighbor_D2Q9_Interior) {
    BlockDomain b(0, 5, 5, 1, 0);
    // Center node at (2,2) → idx=12
    Index idx = b.coord_to_index(2, 2, 0);
    for (int dir = 0; dir < D2Q9::Q; ++dir) {
        auto opt = b.neighbor<D2Q9>(idx, dir);
        EXPECT_TRUE(opt.has_value()) << "Dir " << dir;
    }
}

TEST(BlockTest, Neighbor_D2Q9_Corner) {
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

TEST(BlockTest, Neighbor_D2Q9_CorrectValue) {
    BlockDomain b(0, 4, 3, 1, 0);
    Index idx = 1; // (1,0)
    auto opt = b.neighbor<D2Q9>(idx, 1); // east → (2,0)
    ASSERT_TRUE(opt.has_value());
    EXPECT_EQ(*opt, 2);
}

TEST(BlockTest, Neighbor_D2Q9_PeriodicX) {
    BlockDomain b(0, 5, 5, 1, 0, 0, 0,   // no halo
                   0, 0, 0, 0,            // no offset, level 0
                   true, false, false);   // periodic in X
    // Left edge (0,2) → idx=10; west neighbor (dir=3: -1,0) wraps to (4,2)=14
    Index idx = b.coord_to_index(0, 2, 0);
    auto opt = b.neighbor<D2Q9>(idx, 3); // west (dir 3: {-1,0})
    ASSERT_TRUE(opt.has_value());
    // wrapped: x=4, y=2 → 2*5+4=14
    EXPECT_EQ(*opt, 14);
}

TEST(BlockTest, Neighbor_D3Q19_Interior) {
    BlockDomain b(0, 5, 5, 5, 0);
    Index idx = b.coord_to_index(2, 2, 2);
    for (int dir = 0; dir < D3Q19::Q; ++dir) {
        auto opt = b.neighbor<D3Q19>(idx, dir);
        EXPECT_TRUE(opt.has_value()) << "Dir " << dir;
    }
}

TEST(BlockTest, Neighbor_D3Q19_MemberMatchesStatic) {
    BlockDomain b(0, 5, 5, 5, 0);
    for (Index idx = 0; idx < 125; ++idx) {
        for (int dir = 0; dir < D3Q19::Q; ++dir) {
            auto member_result = b.neighbor<D3Q19>(idx, dir);
            auto static_result = BlockDomain::neighbor_static<D3Q19>(
                idx, dir, 5, 5, 5);
            EXPECT_EQ(member_result.has_value(), static_result.has_value())
                << "idx=" << idx << " dir=" << dir;
            if (member_result.has_value()) {
                EXPECT_EQ(*member_result, *static_result)
                    << "idx=" << idx << " dir=" << dir;
            }
        }
    }
}

// =============================================================================
//  precompute_offsets<L> template method
// =============================================================================

TEST(BlockTest, PrecomputeOffsets_D2Q9) {
    BlockDomain b(0, 10, 10, 1, 0);
    auto off = b.precompute_offsets<D2Q9>();
    auto old_off = NeighborOffsets<D2Q9>::compute(10, 10);

    for (int i = 0; i < D2Q9::Q; ++i) {
        EXPECT_EQ(off.gather_offset[i], old_off.gather_offset[i])
            << "Dir " << i;
    }
}

TEST(BlockTest, PrecomputeOffsets_D3Q19) {
    BlockDomain b(0, 8, 8, 8, 0);
    auto off = b.precompute_offsets<D3Q19>();
    auto old_off = NeighborOffsets<D3Q19>::compute(8, 8, 8);

    for (int i = 0; i < D3Q19::Q; ++i) {
        EXPECT_EQ(off.gather_offset[i], old_off.gather_offset[i])
            << "Dir " << i;
    }
}

TEST(BlockTest, PrecomputeOffsets_D3Q27) {
    BlockDomain b(0, 8, 8, 8, 0);
    auto off = b.precompute_offsets<D3Q27>();
    auto old_off = NeighborOffsets<D3Q27>::compute(8, 8, 8);

    for (int i = 0; i < D3Q27::Q; ++i) {
        EXPECT_EQ(off.gather_offset[i], old_off.gather_offset[i])
            << "Dir " << i;
    }
}

// =============================================================================
//  is_inner<L> template method
// =============================================================================

TEST(BlockTest, IsInner_D2Q9_Interior) {
    BlockDomain b(0, 10, 10, 1, 0);
    // Node (5,5) — all neighbours in-bounds
    Index idx = b.coord_to_index(5, 5, 0);
    EXPECT_TRUE(b.is_inner<D2Q9>(idx));
}

TEST(BlockTest, IsInner_D2Q9_Boundary) {
    BlockDomain b(0, 10, 10, 1, 0);
    // Corner (0,0) — neighbours out of bounds
    EXPECT_FALSE(b.is_inner<D2Q9>(0));
    // Edge (0,5)
    EXPECT_FALSE(b.is_inner<D2Q9>(b.coord_to_index(0, 5, 0)));
    // Edge (9,5)
    EXPECT_FALSE(b.is_inner<D2Q9>(b.coord_to_index(9, 5, 0)));
}

TEST(BlockTest, IsInner_D3Q19) {
    BlockDomain b(0, 10, 10, 10, 0);
    EXPECT_TRUE(b.is_inner<D3Q19>(b.coord_to_index(3, 3, 3)));
    EXPECT_FALSE(b.is_inner<D3Q19>(b.coord_to_index(0, 5, 5)));
    EXPECT_FALSE(b.is_inner<D3Q19>(b.coord_to_index(5, 5, 0)));
}

TEST(BlockTest, IsInner_D3Q27) {
    BlockDomain b(0, 10, 10, 10, 0);
    // D3Q27 has corner neighbours (±1,±1,±1) — need at least 1 layer
    EXPECT_TRUE(b.is_inner<D3Q27>(b.coord_to_index(1, 3, 3)));
    EXPECT_FALSE(b.is_inner<D3Q27>(b.coord_to_index(0, 5, 5)));
}

// =============================================================================
//  Transition alias
// =============================================================================

TEST(BlockTest, BlockAliasIsBlockDomain) {
    Block b(0, 10, 10);
    EXPECT_EQ(b.block_id(), 0);
    EXPECT_EQ(b.nx(), 10);

    // Verify Block is exactly BlockDomain
    static_assert(std::is_same_v<Block, BlockDomain>);
}

// =============================================================================
//  Total nodes consistency
// =============================================================================

TEST(BlockTest, TotalNodes) {
    BlockDomain b(0, 32, 32, 16, 1);
    EXPECT_EQ(b.total_nodes(), 32u * 32 * 16);
}
