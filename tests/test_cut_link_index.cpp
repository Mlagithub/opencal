#include <OpenCAL/core/geometry_data/cut_link_index.hpp>

#include <gtest/gtest.h>

#include <vector>

namespace core = opencal::core;
using core::Index;
using core::SurfaceData;

namespace
{

    SurfaceData make_link(Index fluid, int direction = 1, std::int16_t zone = 0)
    {
        SurfaceData s;
        s.fluid_idx = fluid;
        s.direction = direction;
        s.zone_id = zone;
        return s;
    }

} // namespace

TEST(CutLinkIndex, GroupsLinksByFluidNode)
{
    // Links deliberately out of node order: 3, 1, 5, 3.
    std::vector<SurfaceData> links{make_link(3, 1), make_link(1, 2), make_link(5, 3),
                                   make_link(3, 4)};

    const auto index = core::build_cut_link_index(7, links);

    ASSERT_EQ(index.offsets.size(), 8u);
    EXPECT_EQ(index.num_links(), 4u);

    // Node 0, 2, 4, 6 have no links.
    EXPECT_TRUE(index.links_of(0).empty());
    EXPECT_EQ(index.links_of(1).size(), 1u);
    EXPECT_EQ(index.links_of(1)[0], 1u);
    EXPECT_TRUE(index.links_of(2).empty());

    ASSERT_EQ(index.links_of(3).size(), 2u);
    EXPECT_EQ(index.links_of(3)[0], 0u);
    EXPECT_EQ(index.links_of(3)[1], 3u);

    EXPECT_TRUE(index.links_of(4).empty());
    ASSERT_EQ(index.links_of(5).size(), 1u);
    EXPECT_EQ(index.links_of(5)[0], 2u);
    EXPECT_TRUE(index.links_of(6).empty());
}

TEST(CutLinkIndex, EmptyLinkList)
{
    const auto index = core::build_cut_link_index(4, core::span<const SurfaceData>{});
    ASSERT_EQ(index.offsets.size(), 5u);
    EXPECT_EQ(index.num_links(), 0u);
    for (Index n = 0; n < 4; ++n)
        EXPECT_TRUE(index.links_of(n).empty());
}

TEST(CutLinkIndex, RejectsOutOfRangeFluidNode)
{
    std::vector<SurfaceData> links{make_link(3)};
    EXPECT_THROW(core::build_cut_link_index(3, links), std::out_of_range);
}

TEST(SurfaceData, ZoneDefaultsToZero)
{
    SurfaceData s;
    EXPECT_EQ(s.zone_id, 0);
    EXPECT_EQ(s.q, 0.5);
}
