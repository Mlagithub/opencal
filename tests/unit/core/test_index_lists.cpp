#include <OpenCAL/OpenCAL.hpp>

#include <algorithm>

#include <gtest/gtest.h>

using namespace opencal;

TEST(IndexListsTest, AddAndRetrieve)
{
    domain::IndexLists lists;
    lists.add_node(0, NodeFlag::FLUID);
    lists.add_node(1, NodeFlag::SOLID_BOUNCE_BACK);
    lists.add_node(2, NodeFlag::FLUID);

    auto fluid = lists.get_nodes(NodeFlag::FLUID);
    EXPECT_EQ(fluid.size(), 2);
    EXPECT_EQ(fluid[0], 0);
    EXPECT_EQ(fluid[1], 2);

    auto solid = lists.get_nodes(NodeFlag::SOLID_BOUNCE_BACK);
    EXPECT_EQ(solid.size(), 1);
    EXPECT_EQ(solid[0], 1);

    // Unused flag should return empty
    auto sym = lists.get_nodes(NodeFlag::SYMMETRY);
    EXPECT_TRUE(sym.empty());
}

TEST(IndexListsTest, ConvenienceAccessors)
{
    domain::IndexLists lists;
    lists.add_node(10, NodeFlag::FLUID);
    lists.add_node(20, NodeFlag::SOLID_BOUNCE_BACK);
    lists.add_node(30, NodeFlag::INLET_VELOCITY);
    lists.add_node(40, NodeFlag::OUTLET);

    EXPECT_EQ(lists.fluid().size(), 1);
    EXPECT_EQ(lists.solid_bounce_back().size(), 1);
    EXPECT_EQ(lists.inlet_velocity().size(), 1);
    EXPECT_EQ(lists.outlet().size(), 1);
}

TEST(IndexListsTest, InnerOuterSplit2D)
{
    // 5x5 grid: interior is the 3x3 block x,y in [1,3]; the edge ring is outer.
    // Expected nodes are enumerated explicitly instead of being derived from
    // BlockDomain::is_inner so the store is checked against an independent list.
    domain::IndexLists lists;
    for (core::Index idx = 0; idx < 25; ++idx)
        lists.add_node(idx, NodeFlag::FLUID);

    const std::vector<core::Index> expected_inner{6, 7, 8, 11, 12, 13, 16, 17, 18};
    std::vector<core::Index> expected_outer;
    for (core::Index idx = 0; idx < 25; ++idx)
    {
        if (std::find(expected_inner.begin(), expected_inner.end(), idx) == expected_inner.end())
            expected_outer.push_back(idx);
    }
    lists.set_inner_outer(expected_inner, expected_outer);

    const auto to_vector = [](auto nodes)
    { return std::vector<core::Index>(nodes.begin(), nodes.end()); };
    EXPECT_EQ(to_vector(lists.inner_nodes()), expected_inner);
    EXPECT_EQ(to_vector(lists.outer_nodes()), expected_outer);
}

TEST(IndexListsTest, Clear)
{
    domain::IndexLists lists;
    lists.add_node(0, NodeFlag::FLUID);
    lists.add_node(1, NodeFlag::SOLID_BOUNCE_BACK);
    lists.set_inner_outer({0}, {1}); // replaces removed build_inner_outer_lattice

    lists.clear();
    EXPECT_TRUE(lists.fluid().empty());
    EXPECT_TRUE(lists.solid_bounce_back().empty());
    EXPECT_TRUE(lists.inner_nodes().empty());
    EXPECT_TRUE(lists.outer_nodes().empty());
}

TEST(IndexListsTest, NodeAddedToMultipleFlags)
{
    // A corner node might be both FLUID and adjacent to a boundary
    domain::IndexLists lists;
    lists.add_node(5, NodeFlag::FLUID);
    lists.add_node(5, NodeFlag::INLET_VELOCITY);

    EXPECT_EQ(lists.fluid().size(), 1);
    EXPECT_EQ(lists.inlet_velocity().size(), 1);
}
