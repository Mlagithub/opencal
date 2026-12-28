#include <OpenCAL/boundaries/moment/boundary.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/preprocessing/geometry_builder.hpp>
#include <OpenCAL/preprocessing/indicators.hpp>
#include <OpenCAL/preprocessing/link_detector.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <vector>

namespace opencal
{
    namespace
    {

        using Lattice = core::lattice::D2Q9;

        TEST(LinkDetection, HalfWayDelegatesToLinkDetector)
        {
            constexpr core::Index nx = 4, ny = 3;
            std::vector<std::uint8_t> solid(nx * ny, 0);
            solid[1 * nx + 1] = 1;
            solid[1 * nx + 2] = 1;

            const auto through_builder = preprocessing::build_staircase_links<Lattice>(
                solid, nx, ny, 1, {false, true, false});
            const auto through_detector = preprocessing::LinkDetector<Lattice>::detect_half_way(
                solid, nx, ny, 1, {false, true, false});

            ASSERT_TRUE(through_builder.size() == through_detector.size());
            for (std::size_t i = 0; i < through_builder.size(); ++i)
            {
                EXPECT_TRUE(through_builder[i].wall_idx == through_detector[i].wall_idx);
                EXPECT_TRUE(through_builder[i].fluid_idx == through_detector[i].fluid_idx);
                EXPECT_TRUE(through_builder[i].direction == through_detector[i].direction);
                EXPECT_DOUBLE_EQ(through_builder[i].q, 0.5);
                EXPECT_DOUBLE_EQ(through_detector[i].q, 0.5);
            }
        }

        TEST(LinkDetection, HalfWayRejectsWrongMaskSize)
        {
            std::vector<std::uint8_t> solid(3, 0);
            EXPECT_THROW((preprocessing::LinkDetector<Lattice>::detect_half_way(solid, 2, 2, 1)),
                         std::invalid_argument);
        }

        TEST(LinkDetection, SurfaceLinksAgreeWithPatchDonors)
        {
            constexpr core::Index nx = 5, ny = 5;
            domain::FlagField flags(nx * ny);
            const core::Index center = 2 * nx + 2;
            flags.set_flag(center, NodeFlag::SOLID_CURVED);

            // Radius 0.6 puts the surface between the centre and its 4 neighbours,
            // so each link has q = 0.4 (distance from the fluid node to the surface).
            preprocessing::CylinderIndicator indicator({2.0, 2.0, 0.0}, 0.6, 2, 0.0);
            preprocessing::LinkDetector<Lattice> detector(flags, indicator, nx, ny, 1,
                                                          {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0});
            const auto links = detector.detect();

            // All 8 non-rest directions reach a fluid neighbour; only the rest
            // direction stays on the solid node.
            ASSERT_TRUE(links.size() == 8u);
            for (const auto &link : links)
            {
                EXPECT_TRUE(link.wall_idx == center);
                EXPECT_TRUE(link.fluid_idx < flags.num_nodes());
                EXPECT_TRUE(link.fluid_idx != link.wall_idx);
                EXPECT_TRUE(flags.get_flag(link.fluid_idx) == NodeFlag::FLUID);
                EXPECT_TRUE(link.q > 0.0 && link.q <= 1.0);

                const double nlen =
                    std::sqrt(link.normal[0] * link.normal[0] + link.normal[1] * link.normal[1] +
                              link.normal[2] * link.normal[2]);
                EXPECT_TRUE(std::abs(nlen - 1.0) < 1e-6);
            }

            const auto patch = boundaries::moment::patch_nodes_from_links(
                core::span<const core::SurfaceData>(links.data(), links.size()));
            ASSERT_TRUE(patch.size() == links.size());
            for (std::size_t i = 0; i < links.size(); ++i)
            {
                EXPECT_TRUE(patch[i].node == links[i].wall_idx);
                EXPECT_TRUE(patch[i].donor == links[i].fluid_idx);
                EXPECT_TRUE(patch[i].has_donor);
            }
        }

    } // namespace
} // namespace opencal
