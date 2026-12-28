#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/domain/any_field_view.hpp>
#include <OpenCAL/domain/field_storage.hpp>
#include <OpenCAL/observers/force_snapshot.hpp>
#include <OpenCAL/representation/pdf/view.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "test_tolerances.hpp"

namespace opencal
{
    namespace
    {

        using Lattice = core::lattice::D2Q9;

        /// Rest weight of one D2Q9 direction, derived from the discrete velocity so the
        /// test does not depend on the lattice's direction ordering.
        core::real_t rest_weight(int i)
        {
            const int manhattan = std::abs(Lattice::c[i][0]) + std::abs(Lattice::c[i][1]);
            if (manhattan == 0)
                return 4.0 / 9.0;
            if (manhattan == 1)
                return 1.0 / 9.0;
            return 1.0 / 36.0;
        }

        /// 3x3 domain whose bottom row is a wall; every population sits at rest.
        struct RestingWallGrid
        {
            static constexpr core::Index NX = 3;
            static constexpr core::Index NY = 3;

            domain::FieldStorage storage{NX * NY, Lattice::Q};
            representation::pdf::PdfView<Lattice> pdfs{storage, NX, NY, 1};
            domain::FlagField flags{NX * NY};
            std::vector<core::Index> wall{0, 1, 2};

            RestingWallGrid()
            {
                for (core::Index n = 0; n < NX * NY; ++n)
                    for (int i = 0; i < Lattice::Q; ++i)
                        pdfs.write(n, i, 0) = rest_weight(i);
                for (core::Index idx : wall)
                    flags.set_flag(idx, NodeFlag::SOLID_BOUNCE_BACK);
            }
        };

        /// A wall at rest under hydrostatic pressure feels one third of the density per
        /// node (p = rho/3); the reflected populations of a corner node reach only two
        /// fluid nodes, so the corner contributes 2 * 5/36 while the middle node
        /// contributes 2 * 6/36.
        TEST(ForceSnapshot, RestingFluidPushesTheWallWithHydrostaticPressure)
        {
            RestingWallGrid grid;
            const domain::AnyFieldView view(grid.pdfs);

            const auto snapshot = observers::sample_momentum_exchange<Lattice>(
                view, grid.flags, RestingWallGrid::NX, RestingWallGrid::NY, 1, false, false, false,
                core::span<const core::Index>(grid.wall.data(), grid.wall.size()), 0);

            ASSERT_TRUE(snapshot.node_force.size() == grid.wall.size());
            const auto total = snapshot.total();
            EXPECT_NEAR(total[0], 0.0, kTestTolerance);
            EXPECT_NEAR(total[1], -8.0 / 9.0, kTestTolerance);
            EXPECT_NEAR(total[2], 0.0, kTestTolerance);
        }

        TEST(ForceSnapshot, OnlyDirectionsFacingFluidContribute)
        {
            RestingWallGrid grid;
            const domain::AnyFieldView view(grid.pdfs);

            // Wall-only domain: no reflected population faces a fluid node, so no
            // momentum can have been exchanged.
            domain::FlagField solids(RestingWallGrid::NX * RestingWallGrid::NY);
            for (core::Index n = 0; n < solids.num_nodes(); ++n)
                solids.set_flag(n, NodeFlag::SOLID_BOUNCE_BACK);

            const auto snapshot = observers::sample_momentum_exchange<Lattice>(
                view, solids, RestingWallGrid::NX, RestingWallGrid::NY, 1, false, false, false,
                core::span<const core::Index>(grid.wall.data(), grid.wall.size()), 0);

            const auto total = snapshot.total();
            for (int d = 0; d < 3; ++d)
                EXPECT_DOUBLE_EQ(total[d], 0.0);
        }

    } // namespace
} // namespace opencal
