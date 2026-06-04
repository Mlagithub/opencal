#include <gtest/gtest.h>
#include <OpenCAL/domain/neighbor_index.hpp>
#include <OpenCAL/domain/neighbor_offsets.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>

using namespace opencal::lbm;

TEST(NeighborIndexTest, D2Q9_InteriorAllInBounds) {
    // 5x5 grid, center node (2,2)=12
    // All 9 directions should be in-bounds
    core::Index idx = domain::coord_to_index(2, 2, 5); // = 12
    for (int i = 0; i < core::lattice::D2Q9::Q; ++i) {
        auto opt = domain::neighbor_index<core::lattice::D2Q9>(idx, i, 5, 5);
        EXPECT_TRUE(opt.has_value()) << "Direction " << i << " should be in-bounds";
    }
}

TEST(NeighborIndexTest, D2Q9_CornerOutOfBounds) {
    // 5x5 grid, corner (0,0)=0
    // Directions with negative dx or dy should be out-of-bounds
    core::Index idx = 0; // (0,0)
    // Direction 1: (1,0) -> in bounds
    EXPECT_TRUE(domain::neighbor_index<core::lattice::D2Q9>(idx, 1, 5, 5).has_value());
    // Direction 3: (-1,0) -> out of bounds
    EXPECT_FALSE(domain::neighbor_index<core::lattice::D2Q9>(idx, 3, 5, 5).has_value());
    // Direction 4: (0,-1) -> out of bounds
    EXPECT_FALSE(domain::neighbor_index<core::lattice::D2Q9>(idx, 4, 5, 5).has_value());
}

TEST(NeighborIndexTest, D2Q9_CorrectNeighbor) {
    // 4x3 grid: (1,0)=1, neighbor in direction 1 (east) should be 2
    core::Index idx = 1; // (1,0)
    auto opt = domain::neighbor_index<core::lattice::D2Q9>(idx, 1, 4, 3);
    EXPECT_TRUE(opt.has_value());
    EXPECT_EQ(*opt, 2);
}

TEST(NeighborIndexTest, D3Q19_InteriorAllInBounds) {
    // 5x5x5 grid, center (2,2,2)
    core::Index idx = domain::coord_to_index(2, 2, 2, 5, 5);
    for (int i = 0; i < core::lattice::D3Q19::Q; ++i) {
        auto opt = domain::neighbor_index<core::lattice::D3Q19>(idx, i, 5, 5, 5);
        EXPECT_TRUE(opt.has_value()) << "Direction " << i << " should be in-bounds";
    }
}

TEST(NeighborOffsetsTest, D2Q9_Compute) {
    auto offsets = domain::NeighborOffsets<core::lattice::D2Q9>::compute(10, 10);
    // For direction 0 (cx=0, cy=0), gather_offset should be 0
    EXPECT_EQ(offsets.gather_offset[0], 0);
}

TEST(NeighborOffsetsTest, D2Q9_InteriorCorrectness) {
    // 10x10 grid, interior node at (5,5)=55
    auto offsets = domain::NeighborOffsets<core::lattice::D2Q9>::compute(10, 10);
    core::Index idx = 55;
    for (int i = 0; i < core::lattice::D2Q9::Q; ++i) {
        core::Index nei = idx + offsets.gather_offset[i];
        // Verify this is the correct neighbor via coordinate calculation
        core::Index x, y;
        domain::index_to_coord(nei, 10, x, y);
        core::Index ox, oy;
        domain::index_to_coord(idx, 10, ox, oy);
        // nei should be at (ox - cx[i], oy - cy[i])
        EXPECT_EQ(static_cast<int>(x), static_cast<int>(ox) - core::lattice::D2Q9::cx[i]);
        EXPECT_EQ(static_cast<int>(y), static_cast<int>(oy) - core::lattice::D2Q9::cy[i]);
    }
}
