#include <OpenCAL/core/face_direction.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <set>
#include <tuple>

namespace core = opencal::core;

namespace
{
    template <class Lattice> void expect_direction_table()
    {
        std::set<std::tuple<int, int, int>> seen;
        for (int i = 0; i < Lattice::Q; ++i)
        {
            const int cx = Lattice::c_at(i, 0);
            const int cy = Lattice::c_at(i, 1);
            const int cz = Lattice::D == 3 ? Lattice::c_at(i, 2) : 0;
            EXPECT_TRUE(seen.emplace(cx, cy, cz).second);
            int opposite = -1;
            for (int j = 0; j < Lattice::Q; ++j)
            {
                const int ox = Lattice::c_at(j, 0);
                const int oy = Lattice::c_at(j, 1);
                const int oz = Lattice::D == 3 ? Lattice::c_at(j, 2) : 0;
                if (ox == -cx && oy == -cy && oz == -cz)
                {
                    opposite = j;
                    break;
                }
            }
            ASSERT_GE(opposite, 0);
            EXPECT_EQ(Lattice::opp_at(i), opposite);
        }

        constexpr std::array<core::FaceDirection, 6> faces{
            core::FaceDirection::XNeg, core::FaceDirection::XPos, core::FaceDirection::YNeg,
            core::FaceDirection::YPos, core::FaceDirection::ZNeg, core::FaceDirection::ZPos};
        for (const core::FaceDirection face : faces)
        {
            const core::LatticeIndex delta = core::offset(face);
            if (Lattice::D == 2 && delta.z != 0)
                continue;
            int count = 0;
            for (int i = 0; i < Lattice::Q; ++i)
            {
                const int cx = Lattice::c_at(i, 0);
                const int cy = Lattice::c_at(i, 1);
                const int cz = Lattice::D == 3 ? Lattice::c_at(i, 2) : 0;
                if (cx == delta.x && cy == delta.y && cz == delta.z)
                    ++count;
            }
            EXPECT_EQ(count, 1);
        }
    }
} // namespace

TEST(FaceDirection, OffsetsAxesAndOpposites)
{
    EXPECT_EQ((core::offset(core::FaceDirection::XNeg)), (core::LatticeIndex{-1, 0, 0}));
    EXPECT_EQ((core::offset(core::FaceDirection::ZPos)), (core::LatticeIndex{0, 0, 1}));
    EXPECT_EQ(core::axis_of(core::FaceDirection::XNeg), 0);
    EXPECT_EQ(core::axis_of(core::FaceDirection::XPos), 0);
    EXPECT_EQ(core::axis_of(core::FaceDirection::YNeg), 1);
    EXPECT_EQ(core::axis_of(core::FaceDirection::ZPos), 2);
    EXPECT_EQ(core::opposite(core::FaceDirection::XNeg), core::FaceDirection::XPos);
    EXPECT_EQ(core::opposite(core::FaceDirection::YPos), core::FaceDirection::YNeg);
    EXPECT_EQ(core::opposite(core::FaceDirection::ZNeg), core::FaceDirection::ZPos);
    EXPECT_EQ(core::face_direction(1, -1), core::FaceDirection::YNeg);
    EXPECT_EQ(core::face_direction(2, 1), core::FaceDirection::ZPos);
}

TEST(FaceDirection, LatticeTablesAreConsistent)
{
    expect_direction_table<core::lattice::D2Q9>();
    expect_direction_table<core::lattice::D3Q19>();
    expect_direction_table<core::lattice::D3Q27>();
}
