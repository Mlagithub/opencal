#include <OpenCAL/OpenCAL.hpp>

#include <gtest/gtest.h>

using namespace opencal;

TEST(IndexListsTest, NodeFlagCount)
{
    // PHYSICAL_ENVELOPE 也是标志之一，即使它从不进入任何 IndexLists 桶：
    // 索引桶的容量由 COUNT 推出，标志集合变了这里必须跟着变。
    EXPECT_EQ(static_cast<size_t>(NodeFlag::COUNT), 10);
    EXPECT_EQ(domain::IndexLists::NUM_FLAGS, 10);
}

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
    // 5x5 grid: interior is 3x3 = 9 inner nodes, edges are 16 outer
    // Use BlockDomain::is_inner<L>() (replaces removed build_inner_outer_lattice)
    domain::BlockDomain block(0, 5, 5, 1, 0);

    domain::IndexLists lists;
    for (core::Index idx = 0; idx < 25; ++idx)
    {
        lists.add_node(idx, NodeFlag::FLUID);
    }

    std::vector<core::Index> inner, outer;
    for (core::Index idx = 0; idx < 25; ++idx)
    {
        if (block.is_inner<core::lattice::D2Q9>(idx))
            inner.push_back(idx);
        else
            outer.push_back(idx);
    }
    lists.set_inner_outer(std::move(inner), std::move(outer));

    // Inner nodes: 3x3 = 9 (x=1,2,3; y=1,2,3)
    EXPECT_EQ(lists.inner_nodes().size(), 9);
    // Outer nodes: 25 - 9 = 16
    EXPECT_EQ(lists.outer_nodes().size(), 16);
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
