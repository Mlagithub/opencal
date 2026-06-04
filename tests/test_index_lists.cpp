#include <gtest/gtest.h>
#include <OpenCAL/domain/index_lists.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>

using namespace opencal::lbm;

TEST(IndexListsTest, NodeFlagCount) {
    EXPECT_EQ(static_cast<size_t>(core::NodeFlag::COUNT), 9);
    EXPECT_EQ(domain::IndexLists::NUM_FLAGS, 9);
}

TEST(IndexListsTest, AddAndRetrieve) {
    domain::IndexLists lists;
    lists.add_node(0, core::NodeFlag::FLUID);
    lists.add_node(1, core::NodeFlag::SOLID_BOUNCE_BACK);
    lists.add_node(2, core::NodeFlag::FLUID);

    auto fluid = lists.get_nodes(core::NodeFlag::FLUID);
    EXPECT_EQ(fluid.size(), 2);
    EXPECT_EQ(fluid[0], 0);
    EXPECT_EQ(fluid[1], 2);

    auto solid = lists.get_nodes(core::NodeFlag::SOLID_BOUNCE_BACK);
    EXPECT_EQ(solid.size(), 1);
    EXPECT_EQ(solid[0], 1);

    // Unused flag should return empty
    auto sym = lists.get_nodes(core::NodeFlag::SYMMETRY);
    EXPECT_TRUE(sym.empty());
}

TEST(IndexListsTest, ConvenienceAccessors) {
    domain::IndexLists lists;
    lists.add_node(10, core::NodeFlag::FLUID);
    lists.add_node(20, core::NodeFlag::SOLID_BOUNCE_BACK);
    lists.add_node(30, core::NodeFlag::INLET_VELOCITY);
    lists.add_node(40, core::NodeFlag::OUTLET);

    EXPECT_EQ(lists.fluid().size(), 1);
    EXPECT_EQ(lists.solid_bounce_back().size(), 1);
    EXPECT_EQ(lists.inlet_velocity().size(), 1);
    EXPECT_EQ(lists.outlet().size(), 1);
}

TEST(IndexListsTest, InnerOuterSplit2D) {
    // 5x5 grid: interior is 3x3 = 9 inner nodes
    // Edges are 16 outer nodes (FLUID nodes at boundaries)
    domain::IndexLists lists;
    for (core::Index y = 0; y < 5; ++y) {
        for (core::Index x = 0; x < 5; ++x) {
            core::Index idx = y * 5 + x;
            lists.add_node(idx, core::NodeFlag::FLUID);
        }
    }

    lists.build_inner_outer_lattice<core::lattice::D2Q9>(5, 5);

    auto inner = lists.inner_nodes();
    auto outer = lists.outer_nodes();

    // Inner nodes: 3x3 = 9 (x=1,2,3; y=1,2,3)
    EXPECT_EQ(inner.size(), 9);

    // Outer nodes: 25 - 9 = 16
    EXPECT_EQ(outer.size(), 16);
}

TEST(IndexListsTest, Clear) {
    domain::IndexLists lists;
    lists.add_node(0, core::NodeFlag::FLUID);
    lists.add_node(1, core::NodeFlag::SOLID_BOUNCE_BACK);
    lists.build_inner_outer_lattice<core::lattice::D2Q9>(2, 2);

    lists.clear();
    EXPECT_TRUE(lists.fluid().empty());
    EXPECT_TRUE(lists.solid_bounce_back().empty());
    EXPECT_TRUE(lists.inner_nodes().empty());
    EXPECT_TRUE(lists.outer_nodes().empty());
}

TEST(IndexListsTest, NodeAddedToMultipleFlags) {
    // A corner node might be both FLUID and adjacent to a boundary
    domain::IndexLists lists;
    lists.add_node(5, core::NodeFlag::FLUID);
    lists.add_node(5, core::NodeFlag::INLET_VELOCITY);

    EXPECT_EQ(lists.fluid().size(), 1);
    EXPECT_EQ(lists.inlet_velocity().size(), 1);
}
