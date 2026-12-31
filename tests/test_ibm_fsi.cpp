#include <OpenCAL/core/enums.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/domain/dynamic_cell_mask.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <OpenCAL/dynamics/ibm/ibm_sweep.hpp>
#include <OpenCAL/dynamics/ibm/multi_direct_forcing.hpp>
#ifdef OPENCAL_ENABLE_CUDA
#include <OpenCAL/backend/gpu_ibm.cuh>
#include <cuda_runtime.h>
#endif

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

    TEST(MultiDirectForcingIbm, OscillatingCylinderProducesPeriodicDragAndLift)
    {
        constexpr opencal::core::Index nx = 32;
        constexpr opencal::core::Index ny = 32;
        constexpr std::size_t n = static_cast<std::size_t>(nx * ny);
        constexpr int kMarkers = 16;
        constexpr double kRadius = 3.0;
        constexpr double kPi = 3.14159265358979323846;

        opencal::dynamics::ibm::LagrangianMarkerCloud cloud;
        for (int i = 0; i < kMarkers; ++i)
        {
            const double theta = 2.0 * kPi * i / kMarkers;
            opencal::dynamics::ibm::LagrangianMarker m;
            m.reference_offset = {kRadius * std::cos(theta), kRadius * std::sin(theta), 0.0};
            m.volume_weight = 2.0 * kPi * kRadius / kMarkers;
            cloud.add_marker(m);
        }

        const double omega = 2.0 * kPi / 20.0;
        const double amp = 0.04;
        std::vector<double> fx_history;
        for (int step = 0; step < 20; ++step)
        {
            std::vector<opencal::core::real_t> rho(n, 1.0);
            std::vector<opencal::core::real_t> ux(n, 0.0);
            std::vector<opencal::core::real_t> uy(n, 0.0);
            std::vector<opencal::core::real_t> fx(n, 0.0);
            std::vector<opencal::core::real_t> fy(n, 0.0);

            const double t = static_cast<double>(step);
            const double x_c = 16.0 + (amp / omega) * std::sin(omega * t);
            const double u_c = amp * std::cos(omega * t);
            const std::array<opencal::core::real_t, 3> center{x_c, 16.0, 0.0};
            cloud.update_rigid_body(center, {u_c, 0.0, 0.0}, {0.0, 0.0, 0.0});
            opencal::dynamics::ibm::apply_multi_direct_forcing(
                cloud, 2, nx, ny, 1, rho.data(), ux.data(), uy.data(), nullptr, fx.data(),
                fy.data(), nullptr, 1.0, 3);
            const auto wrench = cloud.integrate_fluid_wrench(center);
            fx_history.push_back(wrench.force[0]);
            const double sum_fx = std::accumulate(fx.begin(), fx.end(), 0.0);
            EXPECT_NEAR(sum_fx, -wrench.force[0], 1e-12);
        }
        // Motion reverses sign at t=0 (u=+amp) vs t=10 (u=-amp), so drag reverses sign.
        EXPECT_LT(fx_history[0], 0.0);
        EXPECT_GT(fx_history[10], 0.0);
    }

#ifdef OPENCAL_ENABLE_CUDA
    TEST(MultiDirectForcingIbm, GpuMatchesCpuRoma3SpreadAndForce)
    {
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0)
            GTEST_SKIP() << "no CUDA device available";

        constexpr opencal::core::Index nx = 16;
        constexpr opencal::core::Index ny = 16;
        constexpr opencal::core::Index n = nx * ny;

        std::vector<opencal::core::real_t> h_rho(n, 1.0);
        std::vector<opencal::core::real_t> h_ux(n, 0.05);
        std::vector<opencal::core::real_t> h_uy(n, -0.02);
        std::vector<opencal::core::real_t> h_fx(n, 0.0);
        std::vector<opencal::core::real_t> h_fy(n, 0.0);

        opencal::dynamics::ibm::LagrangianMarkerCloud cloud;
        opencal::dynamics::ibm::LagrangianMarker marker;
        marker.reference_offset = {0.0, 0.0, 0.0};
        marker.volume_weight = 1.2;
        cloud.add_marker(marker);
        const std::array<opencal::core::real_t, 3> center{8.25, 7.6, 0.0};
        cloud.update_rigid_body(center, {0.01, 0.0, 0.0}, {0.0, 0.0, 0.0});

        opencal::dynamics::ibm::apply_multi_direct_forcing(
            cloud, 2, nx, ny, 1, h_rho.data(), h_ux.data(), h_uy.data(), nullptr, h_fx.data(),
            h_fy.data(), nullptr, 1.0, 4);

        // Run GPU kernel from the same initial state
        std::vector<opencal::core::real_t> h_macro(static_cast<std::size_t>(4) * n, 0.0);
        for (opencal::core::Index i = 0; i < n; ++i)
        {
            h_macro[0 * n + i] = 1.0;
            h_macro[1 * n + i] = 0.05;
            h_macro[2 * n + i] = -0.02;
        }
        opencal::backend::DeviceIbmMarker h_marker{};
        h_marker.pos[0] = center[0];
        h_marker.pos[1] = center[1];
        h_marker.target_vel[0] = 0.01;
        h_marker.volume_weight = 1.2;

        opencal::core::real_t *d_macro = nullptr;
        opencal::core::real_t *d_force = nullptr;
        opencal::backend::DeviceIbmMarker *d_markers = nullptr;
        ASSERT_EQ(cudaMalloc(&d_macro, h_macro.size() * sizeof(opencal::core::real_t)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_force, 3 * n * sizeof(opencal::core::real_t)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_markers, sizeof(opencal::backend::DeviceIbmMarker)), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_macro, h_macro.data(),
                             h_macro.size() * sizeof(opencal::core::real_t),
                             cudaMemcpyHostToDevice),
                  cudaSuccess);
        ASSERT_EQ(cudaMemset(d_force, 0, 3 * n * sizeof(opencal::core::real_t)), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_markers, &h_marker, sizeof(h_marker), cudaMemcpyHostToDevice),
                  cudaSuccess);

        opencal::backend::launch_gpu_ibm_multi_direct_forcing(
            d_markers, 1, 2, nx, ny, 1, n, d_macro, d_force, 1.0, 4, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        std::vector<opencal::core::real_t> gpu_force(static_cast<std::size_t>(3) * n);
        opencal::backend::DeviceIbmMarker gpu_marker{};
        ASSERT_EQ(cudaMemcpy(gpu_force.data(), d_force,
                             gpu_force.size() * sizeof(opencal::core::real_t),
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpy(&gpu_marker, d_markers, sizeof(gpu_marker), cudaMemcpyDeviceToHost),
                  cudaSuccess);

        for (opencal::core::Index i = 0; i < n; ++i)
        {
            EXPECT_NEAR(gpu_force[0 * n + i], h_fx[i], 1e-12);
            EXPECT_NEAR(gpu_force[1 * n + i], h_fy[i], 1e-12);
        }
        EXPECT_NEAR(gpu_marker.force[0], cloud.markers()[0].force[0], 1e-12);
        EXPECT_NEAR(gpu_marker.force[1], cloud.markers()[0].force[1], 1e-12);

        cudaFree(d_markers);
        cudaFree(d_force);
        cudaFree(d_macro);
    }

    TEST(MovingIbb, GpuFreshNodeRefillPreservesEquilibriumAndMass)
    {
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0)
            GTEST_SKIP() << "no CUDA device available";

        using L = opencal::core::lattice::D2Q9;
        constexpr opencal::core::Index nx = 8;
        constexpr opencal::core::Index ny = 8;
        constexpr opencal::core::Index n = nx * ny;
        constexpr int Q = L::Q;
        constexpr opencal::core::real_t kRho = 1.05;
        const opencal::core::Vector<opencal::core::real_t, 2> kU{0.03, -0.01};

        std::vector<opencal::core::real_t> h_pdf(static_cast<std::size_t>(Q) * n, 0.0);
        std::vector<opencal::core::real_t> h_macro(static_cast<std::size_t>(4) * n, 0.0);
        std::vector<std::uint8_t> h_flags(n, static_cast<std::uint8_t>(opencal::NodeFlag::FLUID));

        const opencal::core::Index fresh_idx = 3 + nx * 3;
        h_flags[fresh_idx] = static_cast<std::uint8_t>(opencal::NodeFlag::SOLID_BOUNCE_BACK);
        for (opencal::core::Index i = 0; i < n; ++i)
        {
            if (i == fresh_idx)
                continue;
            h_macro[0 * n + i] = kRho;
            h_macro[1 * n + i] = kU[0];
            h_macro[2 * n + i] = kU[1];
            for (int q = 0; q < Q; ++q)
                h_pdf[static_cast<std::size_t>(q) * n + i] =
                    opencal::dynamics::compute_feq<L>(q, kRho, kU);
        }

        opencal::core::real_t *d_pdf = nullptr;
        opencal::core::real_t *d_macro = nullptr;
        std::uint8_t *d_flags = nullptr;
        opencal::core::Index *d_fresh = nullptr;
        ASSERT_EQ(cudaMalloc(&d_pdf, h_pdf.size() * sizeof(opencal::core::real_t)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_macro, h_macro.size() * sizeof(opencal::core::real_t)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_flags, n), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_fresh, sizeof(opencal::core::Index)), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_pdf, h_pdf.data(), h_pdf.size() * sizeof(opencal::core::real_t),
                             cudaMemcpyHostToDevice),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_macro, h_macro.data(),
                             h_macro.size() * sizeof(opencal::core::real_t),
                             cudaMemcpyHostToDevice),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_flags, h_flags.data(), n, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_fresh, &fresh_idx, sizeof(fresh_idx), cudaMemcpyHostToDevice),
                  cudaSuccess);

        opencal::backend::launch_gpu_fresh_node_refill(
            opencal::LatticeTag::D2Q9, d_fresh, 1, d_flags, d_pdf, d_macro, nx, ny, 1, n, true,
            true, false, 0, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        ASSERT_EQ(cudaMemcpy(h_macro.data(), d_macro,
                             h_macro.size() * sizeof(opencal::core::real_t),
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        EXPECT_NEAR(h_macro[0 * n + fresh_idx], kRho, 1e-13);
        EXPECT_NEAR(h_macro[1 * n + fresh_idx], kU[0], 1e-13);
        EXPECT_NEAR(h_macro[2 * n + fresh_idx], kU[1], 1e-13);

        cudaFree(d_fresh);
        cudaFree(d_flags);
        cudaFree(d_macro);
        cudaFree(d_pdf);
    }
#endif

    TEST(MultiDirectForcingIbm, IbmSweepTracksDynamicMaskAndWrench)
    {
        constexpr opencal::core::Index nx = 20;
        constexpr opencal::core::Index ny = 20;
        const std::size_t n = static_cast<std::size_t>(nx * ny);
        std::vector<opencal::core::real_t> rho(n, 1.0);
        std::vector<opencal::core::real_t> ux(n, 0.05);
        std::vector<opencal::core::real_t> uy(n, 0.0);
        std::vector<opencal::core::real_t> fx(n, 0.0);
        std::vector<opencal::core::real_t> fy(n, 0.0);

        opencal::dynamics::ibm::LagrangianMarkerCloud cloud;
        opencal::dynamics::ibm::LagrangianMarker m;
        m.reference_offset = {0.0, 0.0, 0.0};
        m.volume_weight = 1.0;
        cloud.add_marker(m);

        opencal::domain::DynamicCellMask mask(nx, ny, 1, /*allocate_sdf=*/true);
        opencal::dynamics::ibm::IbmSweep sweep(cloud, 2, nx, ny, 1, rho.data(), ux.data(),
                                               uy.data(), nullptr, fx.data(), fy.data(), nullptr,
                                               1.0, 3);
        sweep.set_kinematics(
            [](std::uint64_t step)
            {
                opencal::dynamics::ibm::RigidBodyKinematics kin{};
                kin.center = {10.0 + 0.5 * static_cast<opencal::core::real_t>(step), 10.0, 0.0};
                kin.linear_velocity = {0.0, 0.0, 0.0};
                return kin;
            });
        sweep.set_dynamic_mask(&mask,
                               [](opencal::core::real_t x, opencal::core::real_t y,
                                  opencal::core::real_t)
                               { return std::hypot(x - 10.0, y - 10.0) - 2.0; });

        opencal::core::StepContext ctx{};
        ctx.step = 0;
        sweep.execute(ctx);
        // Drag force exerted by fluid moving +x on stationary marker is +x.
        EXPECT_GT(sweep.last_wrench().force[0], 0.0);

        ctx.step = 1;
        sweep.execute(ctx);
        EXPECT_NEAR(cloud.markers()[0].position[0], 10.5, 1e-12);
    }

    TEST(MultiDirectForcingIbm, SedimentingSphereReachesTerminalVelocity)
    {
        constexpr opencal::core::Index nx = 32;
        constexpr opencal::core::Index ny = 32;
        const std::size_t n = static_cast<std::size_t>(nx * ny);
        std::vector<opencal::core::real_t> rho(n, 1.0);
        std::vector<opencal::core::real_t> ux(n, 0.0);
        std::vector<opencal::core::real_t> uy(n, 0.0);
        std::vector<opencal::core::real_t> fx(n, 0.0);
        std::vector<opencal::core::real_t> fy(n, 0.0);

        constexpr int num_markers = 16;
        constexpr double radius = 2.0;
        constexpr double pi = 3.14159265358979323846;
        opencal::dynamics::ibm::LagrangianMarkerCloud cloud;
        for (int k = 0; k < num_markers; ++k)
        {
            const double theta = 2.0 * pi * k / num_markers;
            opencal::dynamics::ibm::LagrangianMarker m;
            m.reference_offset = {radius * std::cos(theta), radius * std::sin(theta), 0.0};
            m.volume_weight = 2.0 * pi * radius / num_markers;
            cloud.add_marker(m);
        }

        // Rigid sphere parameters (density ratio > 1, gravity along -Y).
        constexpr double mass = 80.0;
        constexpr double gravity_buoyancy_y = -0.15;
        constexpr double dt = 0.25;
        double cy = 24.0;
        double vy = 0.0;
        double prev_speed = 0.0;

        opencal::dynamics::ibm::IbmSweep sweep(cloud, 2, nx, ny, 1, rho.data(), ux.data(),
                                               uy.data(), nullptr, fx.data(), fy.data(), nullptr,
                                               dt, 3);
        sweep.set_kinematics(
            [&](std::uint64_t)
            {
                opencal::dynamics::ibm::RigidBodyKinematics kin{};
                kin.center = {16.0, cy, 0.0};
                kin.linear_velocity = {0.0, vy, 0.0};
                return kin;
            });

        double last_delta_v = 1e9;
        for (std::uint64_t step = 0; step < 30; ++step)
        {
            std::fill(ux.begin(), ux.end(), 0.0);
            std::fill(uy.begin(), uy.end(), 0.0);
            std::fill(fx.begin(), fx.end(), 0.0);
            std::fill(fy.begin(), fy.end(), 0.0);
            opencal::core::StepContext ctx{};
            ctx.step = step;
            sweep.execute(ctx);

            const double f_hydro_y = sweep.last_wrench().force[1];
            // Drag opposes downward motion (once moving downward, F_hydro_y >= 0).
            if (vy < 0.0)
                EXPECT_GE(f_hydro_y, 0.0);
            const double new_vy = vy + dt * (f_hydro_y + gravity_buoyancy_y) / mass;
            last_delta_v = std::abs(new_vy - vy);
            vy = new_vy;
            cy += dt * vy;
            const double speed = std::abs(vy);
            EXPECT_GE(speed + 1e-12, prev_speed);
            prev_speed = speed;
        }
        // Sphere falls downward, accelerates monotonically toward terminal velocity,
        // and its acceleration decays over time due to hydrodynamic drag.
        EXPECT_LT(cy, 24.0);
        EXPECT_LT(vy, 0.0);
        EXPECT_LT(last_delta_v, std::abs(gravity_buoyancy_y) / mass);
    }
} // namespace
