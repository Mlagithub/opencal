#include <OpenCAL/domain/dynamic_cell_mask.hpp>
#include <OpenCAL/dynamics/ibm/multi_direct_forcing.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <numeric>
#include <vector>

namespace
{
    TEST(DynamicCellMask, LocalAabbUpdateTracksFreshFluidNodes)
    {
        opencal::domain::DynamicCellMask mask(16, 16, 1, /*allocate_sdf=*/true);
        const opencal::core::LatticeBox box{{2, 2, 0}, {12, 12, 1}};

        auto sphere_at = [](double cx, double cy, double r)
        {
            return [=](opencal::core::real_t x, opencal::core::real_t y, opencal::core::real_t)
            { return std::hypot(x - cx, y - cy) - r; };
        };

        const auto step1 = mask.update_aabb(box, sphere_at(6.0, 6.0, 2.5));
        EXPECT_TRUE(step1.solid_to_fluid.empty());
        EXPECT_FALSE(step1.fluid_to_solid.empty());

        const auto step2 = mask.update_aabb(box, sphere_at(8.0, 6.0, 2.5));
        EXPECT_FALSE(step2.solid_to_fluid.empty());
        EXPECT_FALSE(step2.fluid_to_solid.empty());
    }

    TEST(MultiDirectForcingIbm, Roma3DeltaSatisfiesPartitionOfUnity)
    {
        for (double frac : {0.0, 0.15, 0.37, 0.5, 0.82})
        {
            double sum = 0.0;
            for (int i = -3; i <= 3; ++i)
                sum += opencal::dynamics::ibm::delta_roma3(static_cast<double>(i) - frac);
            EXPECT_NEAR(sum, 1.0, 1e-13);
        }
    }

    TEST(MultiDirectForcingIbm, ConservesMomentumAndIntegratesWrench)
    {
        constexpr opencal::core::Index nx = 16;
        constexpr opencal::core::Index ny = 16;
        constexpr std::size_t n = static_cast<std::size_t>(nx * ny);

        std::vector<opencal::core::real_t> rho(n, 1.0);
        std::vector<opencal::core::real_t> ux(n, 0.05);
        std::vector<opencal::core::real_t> uy(n, 0.0);
        std::vector<opencal::core::real_t> fx(n, 0.0);
        std::vector<opencal::core::real_t> fy(n, 0.0);

        opencal::dynamics::ibm::LagrangianMarkerCloud cloud;
        opencal::dynamics::ibm::LagrangianMarker marker;
        marker.reference_offset = {0.0, 0.0, 0.0};
        marker.volume_weight = 1.0;
        cloud.add_marker(marker);

        const std::array<opencal::core::real_t, 3> center{8.25, 7.6, 0.0};
        cloud.update_rigid_body(center, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0});

        opencal::dynamics::ibm::apply_multi_direct_forcing(
            cloud, /*dimension=*/2, nx, ny, 1, rho.data(), ux.data(), uy.data(), nullptr, fx.data(),
            fy.data(), nullptr, /*dt=*/1.0, /*iterations=*/4);

        const double sum_fx = std::accumulate(fx.begin(), fx.end(), 0.0);
        const double sum_fy = std::accumulate(fy.begin(), fy.end(), 0.0);
        const auto wrench = cloud.integrate_fluid_wrench(center);

        // Global momentum conservation: fluid force equals -hydrodynamic body force.
        EXPECT_NEAR(sum_fx, -wrench.force[0], 1e-13);
        EXPECT_NEAR(sum_fy, -wrench.force[1], 1e-13);
        // Drag opposes incoming +x flow, so force on body is positive +x.
        EXPECT_GT(wrench.force[0], 0.0);
    }
} // namespace
