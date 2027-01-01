#include <OpenCAL/core/enums.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/domain/dynamic_cell_mask.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <OpenCAL/dynamics/ibm/ghost_marker_sync.hpp>
#include <OpenCAL/dynamics/ibm/ibm_sweep.hpp>
#include <OpenCAL/dynamics/ibm/multi_direct_forcing.hpp>
#include <OpenCAL/pipeline/simulation.hpp>
#ifdef OPENCAL_ENABLE_CUDA
#include <OpenCAL/backend/gpu_ibm.cuh>

#include <cuda_runtime.h>
#endif

#include <paramweave/parameter.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <string>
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
        std::vector<opencal::core::real_t> force_x(n, 0.0);
        std::vector<opencal::core::real_t> force_y(n, 0.0);

        opencal::dynamics::ibm::LagrangianMarkerCloud cloud;
        opencal::dynamics::ibm::LagrangianMarker marker;
        marker.reference_offset = {0.0, 0.0, 0.0};
        marker.volume_weight = 1.0;
        cloud.add_marker(marker);

        const std::array<opencal::core::real_t, 3> center{8.25, 7.6, 0.0};
        cloud.update_rigid_body(center, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0});

        opencal::dynamics::ibm::apply_multi_direct_forcing(
            cloud, /*dimension=*/2, nx, ny, 1, rho.data(), ux.data(), uy.data(), nullptr,
            force_x.data(), force_y.data(), nullptr, /*dt=*/1.0, /*iterations=*/4);

        const double sum_force_x = std::accumulate(force_x.begin(), force_x.end(), 0.0);
        const double sum_force_y = std::accumulate(force_y.begin(), force_y.end(), 0.0);
        const auto wrench = cloud.integrate_fluid_wrench(center);

        // Global momentum conservation: fluid force equals -hydrodynamic body force.
        EXPECT_NEAR(sum_force_x, -wrench.force[0], 1e-13);
        EXPECT_NEAR(sum_force_y, -wrench.force[1], 1e-13);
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
            std::vector<opencal::core::real_t> force_x(n, 0.0);
            std::vector<opencal::core::real_t> force_y(n, 0.0);

            const double t = static_cast<double>(step);
            const double x_c = 16.0 + (amp / omega) * std::sin(omega * t);
            const double u_c = amp * std::cos(omega * t);
            const std::array<opencal::core::real_t, 3> center{x_c, 16.0, 0.0};
            cloud.update_rigid_body(center, {u_c, 0.0, 0.0}, {0.0, 0.0, 0.0});
            opencal::dynamics::ibm::apply_multi_direct_forcing(
                cloud, 2, nx, ny, 1, rho.data(), ux.data(), uy.data(), nullptr, force_x.data(),
                force_y.data(), nullptr, 1.0, 3);
            const auto wrench = cloud.integrate_fluid_wrench(center);
            fx_history.push_back(wrench.force[0]);
            const double sum_force_x = std::accumulate(force_x.begin(), force_x.end(), 0.0);
            EXPECT_NEAR(sum_force_x, -wrench.force[0], 1e-12);
        }
        // Motion reverses sign at t=0 (u=+amp) vs t=10 (u=-amp) with the same
        // centre position, so drag must reverse sign and keep the same magnitude.
        EXPECT_LT(fx_history[0], 0.0);
        EXPECT_GT(fx_history[10], 0.0);
        const double drag_scale = std::max(std::abs(fx_history[0]), std::abs(fx_history[10]));
        EXPECT_NEAR(fx_history[0] + fx_history[10], 0.0, 0.1 * drag_scale);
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
        ASSERT_EQ(cudaMalloc(&d_macro, h_macro.size() * sizeof(opencal::core::real_t)),
                  cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_force, 3 * n * sizeof(opencal::core::real_t)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_markers, sizeof(opencal::backend::DeviceIbmMarker)), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_macro, h_macro.data(),
                             h_macro.size() * sizeof(opencal::core::real_t),
                             cudaMemcpyHostToDevice),
                  cudaSuccess);
        ASSERT_EQ(cudaMemset(d_force, 0, 3 * n * sizeof(opencal::core::real_t)), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_markers, &h_marker, sizeof(h_marker), cudaMemcpyHostToDevice),
                  cudaSuccess);

        opencal::backend::launch_gpu_ibm_multi_direct_forcing(d_markers, 1, 2, nx, ny, 1, n,
                                                              d_macro, d_force, 1.0, 4, nullptr);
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
        ASSERT_EQ(cudaMalloc(&d_macro, h_macro.size() * sizeof(opencal::core::real_t)),
                  cudaSuccess);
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

        opencal::backend::launch_gpu_fresh_node_refill(opencal::LatticeTag::D2Q9, d_fresh, 1,
                                                       d_flags, d_pdf, d_macro, nx, ny, 1, n, true,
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
        std::vector<opencal::core::real_t> force_x(n, 0.0);
        std::vector<opencal::core::real_t> force_y(n, 0.0);

        opencal::dynamics::ibm::LagrangianMarkerCloud cloud;
        opencal::dynamics::ibm::LagrangianMarker m;
        m.reference_offset = {0.0, 0.0, 0.0};
        m.volume_weight = 1.0;
        cloud.add_marker(m);

        opencal::domain::DynamicCellMask mask(nx, ny, 1, /*allocate_sdf=*/true);
        opencal::dynamics::ibm::IbmSweep sweep(cloud, 2, nx, ny, 1, rho.data(), ux.data(),
                                               uy.data(), nullptr, force_x.data(), force_y.data(),
                                               nullptr, 1.0, 3);
        sweep.set_kinematics(
            [](std::uint64_t step)
            {
                opencal::dynamics::ibm::RigidBodyKinematics kin{};
                kin.center = {10.0 + 0.5 * static_cast<opencal::core::real_t>(step), 10.0, 0.0};
                kin.linear_velocity = {0.0, 0.0, 0.0};
                return kin;
            });
        sweep.set_dynamic_mask(
            &mask, [](opencal::core::real_t x, opencal::core::real_t y, opencal::core::real_t)
            { return std::hypot(x - 10.0, y - 10.0) - 2.0; });

        opencal::core::StepContext ctx{};
        ctx.step = 0;
        sweep.execute(ctx);
        // Drag force exerted by fluid moving +x on stationary marker is +x.
        EXPECT_GT(sweep.last_wrench().force[0], 0.0);

        // 反向来流下同一几何的阻力应严格反向同幅：线性多直接力在无穷迭代
        // 下无方向偏置，用它给出与绝对尺度无关的定量判据。
        std::vector<opencal::core::real_t> ux_rev(n, -opencal::core::real_t(0.05));
        std::vector<opencal::core::real_t> force_x_rev(n, 0.0);
        opencal::dynamics::ibm::LagrangianMarkerCloud cloud_rev;
        cloud_rev.add_marker(m);
        opencal::domain::DynamicCellMask mask_rev(nx, ny, 1, /*allocate_sdf=*/true);
        opencal::dynamics::ibm::IbmSweep sweep_rev(cloud_rev, 2, nx, ny, 1, rho.data(),
                                                   ux_rev.data(), uy.data(), nullptr,
                                                   force_x_rev.data(), force_y.data(), nullptr,
                                                   1.0, 3);
        sweep_rev.set_kinematics(
            [](std::uint64_t step)
            {
                opencal::dynamics::ibm::RigidBodyKinematics kin{};
                kin.center = {10.0 + 0.5 * static_cast<opencal::core::real_t>(step), 10.0, 0.0};
                kin.linear_velocity = {0.0, 0.0, 0.0};
                return kin;
            });
        sweep_rev.set_dynamic_mask(
            &mask_rev, [](opencal::core::real_t x, opencal::core::real_t y,
                          opencal::core::real_t) { return std::hypot(x - 10.0, y - 10.0) - 2.0; });
        sweep_rev.execute(ctx);
        EXPECT_LT(sweep_rev.last_wrench().force[0], 0.0);
        EXPECT_NEAR(sweep_rev.last_wrench().force[0], -sweep.last_wrench().force[0],
                    1e-6 * std::abs(sweep.last_wrench().force[0]));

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
        std::vector<opencal::core::real_t> force_x(n, 0.0);
        std::vector<opencal::core::real_t> force_y(n, 0.0);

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
                                               uy.data(), nullptr, force_x.data(), force_y.data(),
                                               nullptr, dt, 3);
        sweep.set_kinematics(
            [&](std::uint64_t)
            {
                opencal::dynamics::ibm::RigidBodyKinematics kin{};
                kin.center = {16.0, cy, 0.0};
                kin.linear_velocity = {0.0, vy, 0.0};
                return kin;
            });

        double first_delta_v = 0.0;
        double last_delta_v = 1e9;
        for (std::uint64_t step = 0; step < 30; ++step)
        {
            std::fill(ux.begin(), ux.end(), 0.0);
            std::fill(uy.begin(), uy.end(), 0.0);
            std::fill(force_x.begin(), force_x.end(), 0.0);
            std::fill(force_y.begin(), force_y.end(), 0.0);
            opencal::core::StepContext ctx{};
            ctx.step = step;
            sweep.execute(ctx);

            const double f_hydro_y = sweep.last_wrench().force[1];
            // Drag opposes downward motion (once moving downward, F_hydro_y >= 0).
            if (vy < 0.0)
                EXPECT_GE(f_hydro_y, 0.0);
            const double new_vy = vy + dt * (f_hydro_y + gravity_buoyancy_y) / mass;
            last_delta_v = std::abs(new_vy - vy);
            if (step == 0)
                first_delta_v = last_delta_v;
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
        // SMOKE（趋势判据）：终态加速度相对自由落体首步衰减到 50% 以下，
        // 量化阻力随时间积累的收敛；绝对阻力值不在本用例断言。
        EXPECT_LT(last_delta_v, 0.5 * first_delta_v);
    }

    TEST(ImmersedBodyPipeline, PdfChannelCylinderProducesDragAndPerturbsFlow)
    {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        const auto dir = std::filesystem::temp_directory_path() /
                         ("opencal_ibm_pipeline_" + std::to_string(stamp));
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
        const auto config_path = dir / "case.yaml";
        {
            std::ofstream out(config_path, std::ios::binary | std::ios::trunc);
            out << R"YAML(
Domain:
  Resolution: 32
  Size: [1.0, 1.0, 0.0]
  Periodic: ["x"]

Physics:
  Model: "IsothermalFlow"
  Lattice: "D2Q9"
  Dynamics: "BGK"
  Re: 20.0
  L0: 1.0
  LatticeVelocity: 0.05

InitialCondition:
  type: "UniformFlow"
  velocity: [0.05, 0.0, 0.0]

Execution:
  MaxSteps: 20
  Backend: "CpuSerial"
  Convergence:
    Enabled: false

Zones:
  - name: "bottom_wall"
    geometry: { type: "Box", min: [0.0, 0.0, 0.0], max: [1.0, 0.0, 0.0] }
    boundary: "BounceBack"
  - name: "top_wall"
    geometry: { type: "Box", min: [0.0, 1.0, 0.0], max: [1.0, 1.0, 0.0] }
    boundary: "BounceBack"
)YAML";
        }

        paramweave::Parameter params;
        params.load(config_path.string());
        auto sim = opencal::Simulation::init(params.view(), "ibm_pipeline", (dir / "out").string());

        opencal::Simulation::ImmersedBodySpec spec;
        spec.dimension = 2;
        spec.center = {16.0, 16.0, 0.0};
        spec.radius = 3.0;
        spec.markers = 16;
        spec.iterations = 3;
        auto sweep = sim.attach_immersed_body(spec);
        ASSERT_NE(sweep, nullptr);
        EXPECT_EQ(sweep->cloud().size(), 16u);

        ASSERT_EQ(sim.run_to(12), opencal::RunStatus::Completed);

        // Flow in +x past a fixed cylinder must produce +x hydrodynamic drag.
        // 基准值来自本用例在双精度参考实现的记录（12 步，D=6 格，u=0.05），
        // 20% 容差用于捕捉组装修复与力投影回归；符号与有限性另行检查。
        const auto wrench = sweep->last_wrench();
        EXPECT_TRUE(std::isfinite(wrench.force[0]));
        constexpr double kReferenceDrag = 0.1975;
        EXPECT_NEAR(wrench.force[0], kReferenceDrag, 0.2 * kReferenceDrag);

        // The body force must reach the PDF collision: the flow field around the
        // cylinder is no longer the uniform inlet state.
        auto &block = sim.assembly().blocks.front();
        auto &dist = block.distributions.front();
        ASSERT_TRUE(dist.macro_view.has_value());
        auto &macro = *dist.macro_view;
        double max_deviation = 0.0;
        for (opencal::core::Index y = 10; y <= 22; ++y)
            for (opencal::core::Index x = 10; x <= 22; ++x)
                max_deviation = std::max(
                    max_deviation, std::abs(static_cast<double>(macro.ux(x + 32 * y)) - 0.05));
        EXPECT_GT(max_deviation, 1e-3) << "cylinder blockage must perturb the flow field";

        sim.finalize();
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }

    namespace
    {
        std::string channel_yaml(const std::string &backend, int max_steps, int resolution = 32,
                                 const std::string &representation = "Pdf")
        {
            std::string yaml = R"YAML(
Domain:
  Resolution: @@RES@@
  Size: [1.0, 1.0, 0.0]
  Periodic: ["x"]

Physics:
  Model: "IsothermalFlow"
  Representation: "@@REP@@"
  Lattice: "D2Q9"
  Dynamics: "BGK"
  Re: 20.0
  L0: 1.0
  LatticeVelocity: 0.05

InitialCondition:
  type: "UniformFlow"
  velocity: [0.05, 0.0, 0.0]

Execution:
  MaxSteps: @@STEPS@@
  Backend: "@@BACKEND@@"
  Convergence:
    Enabled: false

Zones:
  - name: "bottom_wall"
    geometry: { type: "Box", min: [0.0, 0.0, 0.0], max: [1.0, 0.0, 0.0] }
    boundary: "BounceBack"
  - name: "top_wall"
    geometry: { type: "Box", min: [0.0, 1.0, 0.0], max: [1.0, 1.0, 0.0] }
    boundary: "BounceBack"
)YAML";
            const auto replace_all =
                [](std::string &text, const std::string &from, const std::string &to)
            {
                std::size_t pos = 0;
                while ((pos = text.find(from, pos)) != std::string::npos)
                {
                    text.replace(pos, from.size(), to);
                    pos += to.size();
                }
            };
            replace_all(yaml, "@@RES@@", std::to_string(resolution));
            replace_all(yaml, "@@STEPS@@", std::to_string(max_steps));
            replace_all(yaml, "@@BACKEND@@", backend);
            replace_all(yaml, "@@REP@@", representation);
            return yaml;
        }

        struct TempCase
        {
            std::filesystem::path dir;
            std::string config_path;
            TempCase(const std::string &tag, const std::string &yaml)
            {
                const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
                dir = std::filesystem::temp_directory_path() /
                      ("opencal_ibm_" + tag + "_" + std::to_string(stamp));
                std::filesystem::remove_all(dir);
                std::filesystem::create_directories(dir);
                config_path = (dir / "case.yaml").string();
                std::ofstream out(config_path, std::ios::binary | std::ios::trunc);
                out << yaml;
            }
            ~TempCase()
            {
                std::error_code ec;
                std::filesystem::remove_all(dir, ec);
            }
        };
    } // namespace

    // LBM-coupled oscillating cylinder: a prescribed sinusoidal horizontal motion
    // in a channel flow must reverse the streamwise hydrodynamic force with the
    // motion phase, with the force computed from the coupled PDF flow.
    TEST(LbmCoupledIbm, OscillatingCylinderDragReversesWithPhase)
    {
        TempCase c("oscillating", channel_yaml("CpuSerial", 40));
        // Build YAML with a marker-count override is not needed; use default 16.
        paramweave::Parameter params;
        params.load(c.config_path);
        auto sim = opencal::Simulation::init(params.view(), "ibm_osc", (c.dir / "out").string());

        constexpr double kPi = 3.14159265358979323846;
        const double omega = 2.0 * kPi / 20.0;
        const double amp = 0.04;

        opencal::Simulation::ImmersedBodySpec spec;
        spec.dimension = 2;
        spec.center = {16.0, 16.0, 0.0};
        spec.radius = 3.0;
        spec.markers = 16;
        auto sweep = sim.attach_immersed_body(spec);
        sweep->set_kinematics(
            [=](std::uint64_t step)
            {
                const double t = static_cast<double>(step);
                opencal::dynamics::ibm::RigidBodyKinematics kin{};
                kin.center = {16.0 + (amp / omega) * std::sin(omega * t), 16.0, 0.0};
                kin.linear_velocity = {amp * std::cos(omega * t), 0.0, 0.0};
                return kin;
            });

        double force_x_min = 1e9;
        double force_x_max = -1e9;
        for (int step = 0; step < 40; ++step)
        {
            ASSERT_TRUE(sim.step());
            const double force_x = static_cast<double>(sweep->last_wrench().force[0]);
            force_x_min = std::min(force_x_min, force_x);
            force_x_max = std::max(force_x_max, force_x);
        }
        // Drag oscillates and reverses sign as the cylinder velocity reverses;
        // 两个周期内正负峰值应同量级（相位反演对称）。
        EXPECT_LT(force_x_min, 0.0);
        EXPECT_GT(force_x_max, 0.0);
        const double peak = std::max(std::abs(force_x_min), std::abs(force_x_max));
        EXPECT_LT(std::abs(force_x_min + force_x_max), 0.35 * peak);
        sim.finalize();
    }

    // LBM-coupled sedimenting disk: a denser disk released from rest falls under
    // gravity; the hydrodynamic force is taken from the coupled PDF flow each
    // step and integrated with a simple rigid-body update.  The disk must move
    // downward and its acceleration must decay as drag builds up.
    TEST(LbmCoupledIbm, SedimentingDiskAccelerationDecays)
    {
        TempCase c("sediment", channel_yaml("CpuSerial", 1));
        paramweave::Parameter params;
        params.load(c.config_path);
        auto sim = opencal::Simulation::init(params.view(), "ibm_sed", (c.dir / "out").string());

        opencal::Simulation::ImmersedBodySpec spec;
        spec.dimension = 2;
        spec.center = {16.0, 20.0, 0.0};
        spec.radius = 2.5;
        spec.markers = 16;
        spec.dt = 1.0;
        auto sweep = sim.attach_immersed_body(spec);

        constexpr double kMass = 60.0;
        constexpr double kBuoyancy = -0.15;
        double cy = 20.0;
        double vy = 0.0;
        sweep->set_kinematics(
            [&](std::uint64_t)
            {
                opencal::dynamics::ibm::RigidBodyKinematics kin{};
                kin.center = {16.0, cy, 0.0};
                kin.linear_velocity = {0.0, vy, 0.0};
                return kin;
            });

        double first_dv = 0.0;
        double last_dv = 1e9;
        double previous_speed = 0.0;
        for (int step = 0; step < 30; ++step)
        {
            ASSERT_TRUE(sim.step());
            const double force_y = static_cast<double>(sweep->last_wrench().force[1]);
            const double new_vy = vy + (force_y + kBuoyancy) / kMass;
            last_dv = std::abs(new_vy - vy);
            if (step == 0)
                first_dv = last_dv;
            vy = new_vy;
            cy += vy;
            const double speed = std::abs(vy);
            EXPECT_GE(speed + 1e-12, previous_speed);
            previous_speed = speed;
        }
        EXPECT_LT(cy, 20.0);
        EXPECT_LT(vy, 0.0);
        EXPECT_LT(last_dv, std::abs(kBuoyancy) / kMass);
        // SMOKE（趋势判据）：阻力建立后加速度相对首步降到 50% 以下。
        EXPECT_LT(last_dv, 0.5 * first_dv);
        sim.finalize();
    }

    // Moment representation: the macro state is double-buffered and is the
    // authoritative collision input, so the sweep resolves the current layer's
    // rho/u each step and couples through the per-node force field.  A fixed
    // cylinder in the channel must receive streamwise drag and perturb the
    // moment velocity field just like the PDF path.
    TEST(ImmersedBodyPipeline, MomentChannelCylinderProducesDragAndPerturbsFlow)
    {
        TempCase c("moment_ibm", channel_yaml("CpuSerial", 12, 32, "Moment"));
        paramweave::Parameter params;
        params.load(c.config_path);
        auto sim = opencal::Simulation::init(params.view(), "ibm_moment", (c.dir / "out").string());

        opencal::Simulation::ImmersedBodySpec spec;
        spec.dimension = 2;
        spec.center = {16.0, 16.0, 0.0};
        spec.radius = 3.0;
        spec.markers = 16;
        spec.iterations = 3;
        auto sweep = sim.attach_immersed_body(spec);
        ASSERT_NE(sweep, nullptr);
        EXPECT_EQ(sweep->cloud().size(), 16u);

        ASSERT_EQ(sim.run_to(12), opencal::RunStatus::Completed);
        const auto wrench = sweep->last_wrench();
        EXPECT_TRUE(std::isfinite(wrench.force[0]));
        // 与 PDF 路径同几何/同步数：基准值 0.1975，力矩表示实测应在 20% 内。
        constexpr double kReferenceDrag = 0.1975;
        EXPECT_NEAR(wrench.force[0], kReferenceDrag, 0.2 * kReferenceDrag);

        sim.assembly().scheme->sync_host_state();
        auto &block = sim.assembly().blocks.front();
        auto &dist = block.distributions.front();
        auto &moment_state = dist.moment_state<2>();
        auto &storage = moment_state.storage();
        opencal::representation::moment::MomentView<2> view(
            storage.current(), storage.macro_params(), storage.pi_params());
        const opencal::core::Index nx = block.nx;
        double max_deviation = 0.0;
        for (opencal::core::Index y = 10; y <= 22; ++y)
            for (opencal::core::Index x = 10; x <= 22; ++x)
                max_deviation = std::max(
                    max_deviation, std::abs(static_cast<double>(view.u(x + nx * y, 0)) - 0.05));
        EXPECT_GT(max_deviation, 1e-4);

        sim.finalize();
    }

    // Cross-rank IBM: a marker centred on the rank boundary has regularised
    // support on both subdomains.  Each rank applies its local share; the ghost
    // force must be reduced back to the owner so the summed force matches the
    // single-domain application.
    TEST(ImmersedBodyGhostMarker, SplitSubdomainsMatchSingleDomainForce)
    {
        using namespace opencal::dynamics::ibm;
        constexpr opencal::core::real_t radius = opencal::core::real_t(2);
        constexpr opencal::core::real_t support = opencal::core::real_t(1.5);
        constexpr opencal::core::real_t pi = opencal::core::real_t(3.14159265358979323846);

        LagrangianMarker base;
        base.position = {opencal::core::real_t(8), opencal::core::real_t(8),
                         opencal::core::real_t(0)};
        base.target_velocity = {opencal::core::real_t(1), opencal::core::real_t(0),
                                opencal::core::real_t(0)};
        base.volume_weight = pi * radius;
        base.id = 1;

        auto run_cloud =
            [](LagrangianMarkerCloud &cloud, int nx, int ny, opencal::core::real_t shift_x)
        {
            const std::size_t nodes = static_cast<std::size_t>(nx) * ny;
            std::vector<opencal::core::real_t> rho(nodes, opencal::core::real_t(1));
            std::vector<opencal::core::real_t> ux(nodes, opencal::core::real_t(0));
            std::vector<opencal::core::real_t> uy(nodes, opencal::core::real_t(0));
            std::vector<opencal::core::real_t> force_x(nodes, opencal::core::real_t(0));
            std::vector<opencal::core::real_t> force_y(nodes, opencal::core::real_t(0));
            for (auto &m : cloud.markers())
                m.position[0] -= shift_x;
            apply_multi_direct_forcing(cloud, 2, nx, ny, 1, rho.data(), ux.data(), uy.data(),
                                       nullptr, force_x.data(), force_y.data(), nullptr,
                                       opencal::core::real_t(1), 1);
            for (auto &m : cloud.markers())
                m.position[0] += shift_x;
            return force_x;
        };

        // Reference: one cloud on the full 16 x 16 grid.
        LagrangianMarkerCloud reference;
        reference.markers().push_back(base);
        const auto reference_force_x = run_cloud(reference, 16, 16, opencal::core::real_t(0));
        const opencal::core::real_t expected = reference.markers().front().force[0];
        ASSERT_GT(static_cast<double>(expected), 0.0);

        // Rank 0 owns x in [0, 8), rank 1 owns x in [8, 16).  The marker sits on
        // the boundary, so rank 1 owns it and rank 0 holds a ghost copy.
        LagrangianMarkerCloud owned[2];
        owned[1].markers().push_back(base);

        const std::array<opencal::core::real_t, 3> lower0{0, 0, 0};
        const std::array<opencal::core::real_t, 3> upper0{8, 16, 1};
        const std::array<opencal::core::real_t, 3> lower1{8, 0, 0};
        const std::array<opencal::core::real_t, 3> upper1{16, 16, 1};
        const MarkerSupportBox boxes[2] = {{lower0, upper0}, {lower1, upper1}};
        std::vector<GhostMarker> ghosts[2];
        for (int rank = 0; rank < 2; ++rank)
        {
            const auto recv = [&](int source_rank) { return owned[source_rank].markers(); };
            const auto send = [](int, const std::vector<LagrangianMarker> &) {};
            exchange_ghost_markers(owned[rank], 2, rank, boxes[rank], support, ghosts[rank], send,
                                   recv);
        }
        ASSERT_EQ(ghosts[0].size(), 1u);
        EXPECT_EQ(ghosts[0][0].owner_rank, 1);
        EXPECT_EQ(ghosts[0][0].owner_id, 1u);
        EXPECT_TRUE(ghosts[1].empty());

        // Apply MDF locally: rank 0 runs only its ghost marker, rank 1 its owner.
        std::vector<opencal::core::real_t> local_force_x[2];
        for (int rank = 0; rank < 2; ++rank)
        {
            LagrangianMarkerCloud combined;
            for (const auto &m : owned[rank].markers())
                combined.markers().push_back(m);
            for (const auto &g : ghosts[rank])
                combined.markers().push_back(g.marker);
            const std::size_t owned_count = owned[rank].size();
            local_force_x[rank] = run_cloud(
                combined, 8, 16, rank == 0 ? opencal::core::real_t(0) : opencal::core::real_t(8));
            for (std::size_t i = 0; i < owned_count; ++i)
                owned[rank].markers()[i].force = combined.markers()[i].force;
            for (std::size_t i = 0; i < ghosts[rank].size(); ++i)
                ghosts[rank][i].marker.force = combined.markers()[owned_count + i].force;
        }
        ASSERT_GT(static_cast<double>(ghosts[0][0].marker.force[0]), 0.0);

        // Reduce ghost forces back to the owning rank.
        std::vector<std::vector<ForceContribution>> outbox[2];
        for (int rank = 0; rank < 2; ++rank)
            outbox[rank] = build_ghost_force_outbox(ghosts[rank], 2, rank);
        for (int rank = 0; rank < 2; ++rank)
        {
            std::vector<std::vector<ForceContribution>> inbox(2);
            inbox[static_cast<std::size_t>(1 - rank)] =
                outbox[1 - rank][static_cast<std::size_t>(rank)];
            apply_ghost_force_inbox(owned[rank], inbox);
        }

        ASSERT_EQ(owned[1].size(), 1u);
        EXPECT_NEAR(static_cast<double>(owned[1].markers()[0].force[0]),
                    static_cast<double>(expected), 1e-12);
        EXPECT_FALSE(local_force_x[1].empty());
    }

#ifdef OPENCAL_ENABLE_CUDA
    // Moment representation on GPU: the per-node force field is uploaded on
    // every collide pass (the host MDF sweep writes it in PreCollision), so a
    // fixed cylinder must reproduce the CPU Moment drag and velocity field.
    TEST(ImmersedBodyPipeline, MomentChannelCylinderGpuMatchesCpu)
    {
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0)
            GTEST_SKIP() << "no CUDA device available";

        auto run = [](const std::string &backend, const std::string &tag,
                      std::vector<double> &ux_out, double &drag_out)
        {
            TempCase c(tag, channel_yaml(backend, 8, 32, "Moment"));
            paramweave::Parameter params;
            params.load(c.config_path);
            auto sim = opencal::Simulation::init(params.view(), tag, (c.dir / "out").string());
            opencal::Simulation::ImmersedBodySpec spec;
            spec.dimension = 2;
            spec.center = {16.0, 16.0, 0.0};
            spec.radius = 3.0;
            spec.markers = 16;
            spec.iterations = 3;
            auto sweep = sim.attach_immersed_body(spec);
            ASSERT_NE(sweep, nullptr);
            const auto status = sim.run_to(8);
            EXPECT_EQ(status, opencal::RunStatus::Completed);
            sim.assembly().scheme->sync_host_state();
            drag_out = static_cast<double>(sweep->last_wrench().force[0]);
            auto &block = sim.assembly().blocks.front();
            auto &dist = block.distributions.front();
            auto &state = dist.moment_state<2>();
            auto &storage = state.storage();
            opencal::representation::moment::MomentView<2> view(
                storage.current(), storage.macro_params(), storage.pi_params());
            const opencal::core::Index nx = block.nx;
            const opencal::core::Index ny = block.ny;
            ux_out.assign(static_cast<std::size_t>(nx) * ny, 0.0);
            for (opencal::core::Index y = 0; y < ny; ++y)
                for (opencal::core::Index x = 0; x < nx; ++x)
                    ux_out[static_cast<std::size_t>(x + nx * y)] =
                        static_cast<double>(view.u(x + nx * y, 0));
            sim.finalize();
        };

        std::vector<double> cpu_ux;
        std::vector<double> gpu_ux;
        double cpu_drag = 0.0;
        double gpu_drag = 0.0;
        run("CpuSerial", "ibm_moment_gpu_cmp_cpu", cpu_ux, cpu_drag);
        run("Cuda", "ibm_moment_gpu_cmp_gpu", gpu_ux, gpu_drag);

        EXPECT_GT(cpu_drag, 0.0);
        EXPECT_NEAR(gpu_drag, cpu_drag, 0.15 * std::abs(cpu_drag) + 1e-12);
        ASSERT_EQ(cpu_ux.size(), gpu_ux.size());
        double max_diff = 0.0;
        for (std::size_t i = 0; i < cpu_ux.size(); ++i)
            max_diff = std::max(max_diff, std::abs(cpu_ux[i] - gpu_ux[i]));
        EXPECT_LT(max_diff, 5e-3);
    }

    TEST(ImmersedBodyPipeline, GpuChannelCylinderAgreesWithCpu)
    {
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0)
            GTEST_SKIP() << "no CUDA device available";

        auto run = [](const std::string &backend, const std::string &tag,
                      std::vector<double> &ux_out, double &drag_out)
        {
            TempCase c(tag, channel_yaml(backend, 8));
            paramweave::Parameter params;
            params.load(c.config_path);
            auto sim = opencal::Simulation::init(params.view(), tag, (c.dir / "out").string());
            opencal::Simulation::ImmersedBodySpec spec;
            spec.dimension = 2;
            spec.center = {16.0, 16.0, 0.0};
            spec.radius = 3.0;
            spec.markers = 16;
            spec.iterations = 3;
            auto sweep = sim.attach_immersed_body(spec);
            const auto status = sim.run_to(8);
            EXPECT_EQ(status, opencal::RunStatus::Completed);
            sim.assembly().scheme->sync_host_state();
            drag_out = static_cast<double>(sweep->last_wrench().force[0]);
            auto &block = sim.assembly().blocks.front();
            auto &macro = *block.distributions.front().macro_view;
            const opencal::core::Index nx = block.nx;
            const opencal::core::Index ny = block.ny;
            ux_out.assign(static_cast<std::size_t>(nx) * ny, 0.0);
            for (opencal::core::Index y = 0; y < ny; ++y)
                for (opencal::core::Index x = 0; x < nx; ++x)
                    ux_out[static_cast<std::size_t>(x + nx * y)] =
                        static_cast<double>(macro.ux(x + nx * y));
            sim.finalize();
        };

        std::vector<double> cpu_ux;
        std::vector<double> gpu_ux;
        double cpu_drag = 0.0;
        double gpu_drag = 0.0;
        run("CpuSerial", "ibm_gpu_cmp_cpu", cpu_ux, cpu_drag);
        run("Cuda", "ibm_gpu_cmp_gpu", gpu_ux, gpu_drag);

        EXPECT_GT(cpu_drag, 0.0);
        // The GPU kernel updates markers in parallel (atomic spread), while the
        // CPU applies them sequentially; overlapping marker supports therefore
        // differ by reduction order, not by the force model.  Compare with a
        // solver-level tolerance instead of bitwise equality.
        EXPECT_NEAR(gpu_drag, cpu_drag, 0.15 * std::abs(cpu_drag));
        ASSERT_EQ(cpu_ux.size(), gpu_ux.size());
        double max_diff = 0.0;
        for (std::size_t i = 0; i < cpu_ux.size(); ++i)
            max_diff = std::max(max_diff, std::abs(cpu_ux[i] - gpu_ux[i]));
        EXPECT_LT(max_diff, 5e-3);
    }
#endif
} // namespace
