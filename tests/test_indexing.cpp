#include <gtest/gtest.h>
#include <OpenCAL/domain/indexing.hpp>

using namespace opencal::lbm;

TEST(IndexingTest, CoordToIndex2D) {
    // 4x3 grid
    // (0,0)=0, (1,0)=1, (2,0)=2, (3,0)=3
    // (0,1)=4, (1,1)=5, (2,1)=6, (3,1)=7
    // (0,2)=8, (1,2)=9, (2,2)=10,(3,2)=11
    EXPECT_EQ(domain::coord_to_index(0, 0, 4), 0);
    EXPECT_EQ(domain::coord_to_index(3, 0, 4), 3);
    EXPECT_EQ(domain::coord_to_index(0, 1, 4), 4);
    EXPECT_EQ(domain::coord_to_index(3, 2, 4), 11);
}

TEST(IndexingTest, IndexToCoord2D) {
    core::Index x, y;
    domain::index_to_coord(0, 4, x, y);
    EXPECT_EQ(x, 0); EXPECT_EQ(y, 0);
    domain::index_to_coord(3, 4, x, y);
    EXPECT_EQ(x, 3); EXPECT_EQ(y, 0);
    domain::index_to_coord(4, 4, x, y);
    EXPECT_EQ(x, 0); EXPECT_EQ(y, 1);
    domain::index_to_coord(11, 4, x, y);
    EXPECT_EQ(x, 3); EXPECT_EQ(y, 2);
}

TEST(IndexingTest, CoordToIndex3D) {
    // 4x3x2 grid
    EXPECT_EQ(domain::coord_to_index(0, 0, 0, 4, 3), 0);
    EXPECT_EQ(domain::coord_to_index(3, 0, 0, 4, 3), 3);
    EXPECT_EQ(domain::coord_to_index(0, 2, 0, 4, 3), 8);
    EXPECT_EQ(domain::coord_to_index(0, 0, 1, 4, 3), 12);
    EXPECT_EQ(domain::coord_to_index(3, 2, 1, 4, 3), 23);
}

TEST(IndexingTest, IndexToCoord3D) {
    core::Index x, y, z;
    domain::index_to_coord(0, 4, 3, x, y, z);
    EXPECT_EQ(x, 0); EXPECT_EQ(y, 0); EXPECT_EQ(z, 0);
    domain::index_to_coord(12, 4, 3, x, y, z);
    EXPECT_EQ(x, 0); EXPECT_EQ(y, 0); EXPECT_EQ(z, 1);
    domain::index_to_coord(23, 4, 3, x, y, z);
    EXPECT_EQ(x, 3); EXPECT_EQ(y, 2); EXPECT_EQ(z, 1);
}

TEST(IndexingTest, Roundtrip2D) {
    for (core::Index idx = 0; idx < 12; ++idx) {
        core::Index x, y;
        domain::index_to_coord(idx, 4, x, y);
        core::Index back = domain::coord_to_index(x, y, 4);
        EXPECT_EQ(back, idx);
    }
}

TEST(IndexingTest, Roundtrip3D) {
    for (core::Index idx = 0; idx < 24; ++idx) {
        core::Index x, y, z;
        domain::index_to_coord(idx, 4, 3, x, y, z);
        core::Index back = domain::coord_to_index(x, y, z, 4, 3);
        EXPECT_EQ(back, idx);
    }
}
