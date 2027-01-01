#include <gtest/gtest.h>

#ifdef OPENCAL_ENABLE_CUDA

#include <OpenCAL/backend/gpu_collision.cuh>
#include <OpenCAL/backend/gpu_dynamics.hpp>
#include <OpenCAL/core/enums.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/domain/block_geometry.hpp>
#include <OpenCAL/domain/block_transform.hpp>
#include <OpenCAL/domain/field_storage.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/domain/link_table.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <OpenCAL/pipeline/simulation.hpp>

#include <paramweave/parameter.h>

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace
{
    TEST(GpuFusedAa, PeriodicBgkConservesMassAndMatchesTwoStepSymmetry)
    {
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0)
            GTEST_SKIP() << "no CUDA device available";

        using L = opencal::core::lattice::D2Q9;
        constexpr int nx = 16;
        constexpr int ny = 16;
        constexpr opencal::core::Index n = nx * ny;
        constexpr int Q = L::Q;

        opencal::domain::BlockTransform transform{};
        transform.nx = nx;
        transform.ny = ny;
        transform.nz = 1;
        transform.global_nx = nx;
        transform.global_ny = ny;
        transform.global_nz = 1;
        transform.periodic_mask = 0x3; // periodic X and Y

        std::vector<opencal::core::real_t> h_pdf(static_cast<std::size_t>(Q) * n, 0);
        std::vector<std::uint8_t> h_flags(static_cast<std::size_t>(n),
                                          static_cast<std::uint8_t>(opencal::NodeFlag::FLUID));

        opencal::core::real_t initial_mass = 0;
        for (int y = 0; y < ny; ++y)
        {
            for (int x = 0; x < nx; ++x)
            {
                const opencal::core::Index idx = static_cast<opencal::core::Index>(x + nx * y);
                const opencal::core::real_t rho =
                    1.0 + 0.05 * std::sin(2.0 * 3.14159265358979323846 * x / nx);
                const opencal::core::Vector<opencal::core::real_t, 2> u{0.02, -0.01};
                initial_mass += rho;
                for (int q = 0; q < Q; ++q)
                    h_pdf[static_cast<std::size_t>(q) * n + idx] =
                        opencal::dynamics::compute_feq<L>(q, rho, u);
            }
        }

        opencal::core::real_t *d_pdf = nullptr;
        opencal::core::real_t *d_macro = nullptr;
        std::uint8_t *d_flags = nullptr;
        uint64_t *d_err = nullptr;
        ASSERT_EQ(cudaMalloc(&d_pdf, h_pdf.size() * sizeof(opencal::core::real_t)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_macro, 4 * n * sizeof(opencal::core::real_t)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_flags, h_flags.size()), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_err, sizeof(uint64_t)), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_pdf, h_pdf.data(), h_pdf.size() * sizeof(opencal::core::real_t),
                             cudaMemcpyHostToDevice),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_flags, h_flags.data(), h_flags.size(), cudaMemcpyHostToDevice),
                  cudaSuccess);
        ASSERT_EQ(cudaMemset(d_err, 0, sizeof(uint64_t)), cudaSuccess);

        opencal::backend::DeviceBgkParams params{};
        params.tau = 0.8;
        params.omega = 1.0 / params.tau;
        auto *d_params = opencal::backend::upload_device_params(params);

        // Run 10 full steps (5 even + 5 odd pairs) using zero-LinkTable 1-Pass AA-pattern.
        for (int step = 0; step < 10; ++step)
        {
            opencal::backend::launch_gpu_fused_aa_bgk(opencal::LatticeTag::D2Q9, d_pdf, d_macro,
                                                      d_flags, nullptr, nullptr, d_params, d_err,
                                                      transform, n, step & 1, nullptr);
        }
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        uint64_t h_err = 0;
        ASSERT_EQ(cudaMemcpy(&h_err, d_err, sizeof(uint64_t), cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_EQ(h_err, 0u);

        std::vector<opencal::core::real_t> h_macro(4 * n, 0);
        ASSERT_EQ(cudaMemcpy(h_macro.data(), d_macro,
                             h_macro.size() * sizeof(opencal::core::real_t),
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);

        opencal::core::real_t final_mass = 0;
        for (opencal::core::Index i = 0; i < n; ++i)
            final_mass += h_macro[i];

        EXPECT_NEAR(final_mass, initial_mass, 1e-11);

        cudaFree(d_params);
        cudaFree(d_err);
        cudaFree(d_flags);
        cudaFree(d_macro);
        cudaFree(d_pdf);
    }


    namespace
    {
        struct TgvField
        {
            opencal::core::Index nx = 0;
            opencal::core::Index ny = 0;
            std::vector<double> rho;
            std::vector<double> ux;
            std::vector<double> uy;
        };

        std::string tgv_yaml(const std::string &backend, int steps, int blocks_x, bool walls)
        {
            std::string yaml = R"YAML(
Domain:
  Resolution: 16
  Size: [1.0, 1.0, 0.0]
  Periodic: ["x", "y"]
@@DECOMP@@
Physics:
  Model: "IsothermalFlow"
  Lattice: "D2Q9"
  Dynamics: "BGK"
  Re: 100.0
  L0: 1.0
  LatticeVelocity: 0.05

InitialCondition:
  type: "TaylorGreenVortex"
  u0: 0.05

Execution:
  MaxSteps: @@STEPS@@
  Backend: "@@BACKEND@@"
  Convergence:
    Enabled: false
  Observers: []

Zones: @@ZONES@@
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
            replace_all(yaml, "@@STEPS@@", std::to_string(steps));
            replace_all(yaml, "@@BACKEND@@", backend);
            if (blocks_x > 1)
                replace_all(yaml, "@@DECOMP@@",
                            "  Decomposition:\n    Blocks: [" + std::to_string(blocks_x) +
                                ", 1, 1]\n");
            else
                replace_all(yaml, "@@DECOMP@@", "");
            if (walls)
            {
                replace_all(
                    yaml, "@@ZONES@@",
                    "\n  - name: \"bottom_wall\"\n"
                    "    geometry: { type: \"Box\", min: [0.0, 0.0, 0.0], max: [1.0, 0.0, 0.0] }\n"
                    "    boundary: \"BounceBack\"\n"
                    "  - name: \"top_wall\"\n"
                    "    geometry: { type: \"Box\", min: [0.0, 1.0, 0.0], max: [1.0, 1.0, 0.0] }\n"
                    "    boundary: \"BounceBack\"\n");
                // walls are not periodic along y
                replace_all(yaml, "  Periodic: [\"x\", \"y\"]", "  Periodic: [\"x\"]");
            }
            else
            {
                replace_all(yaml, "@@ZONES@@", "[]");
            }
            return yaml;
        }

        TgvField run_tgv_case(const std::string &backend, const std::string &tag, int steps,
                              int blocks_x = 1, bool walls = false)
        {
            const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
            const auto dir = std::filesystem::temp_directory_path() /
                             ("opencal_fused_aa_" + tag + "_" + std::to_string(stamp));
            std::filesystem::remove_all(dir);
            std::filesystem::create_directories(dir);
            const auto config_path = dir / "case.yaml";
            {
                std::ofstream out(config_path, std::ios::binary | std::ios::trunc);
                out << tgv_yaml(backend, steps, blocks_x, walls);
            }
            paramweave::Parameter params;
            params.load(config_path.string());
            auto sim = opencal::Simulation::init(params.view(), tag, (dir / "out").string());
            EXPECT_EQ(sim.run_to(static_cast<opencal::core::Index>(steps)),
                      opencal::RunStatus::Completed);
            sim.assembly().scheme->sync_host_state();

            const auto &grid = sim.assembly().global_domain;
            TgvField field;
            field.nx = static_cast<opencal::core::Index>(grid.Nx);
            field.ny = static_cast<opencal::core::Index>(grid.Ny);
            const std::size_t count = static_cast<std::size_t>(field.nx) * field.ny;
            field.rho.assign(count, 0.0);
            field.ux.assign(count, 0.0);
            field.uy.assign(count, 0.0);
            const opencal::domain::GridGeometry global_geom(field.nx, field.ny, 1, true, !walls,
                                                            false);
            for (auto &blk : sim.assembly().blocks)
            {
                const auto block_domain = blk.domain();
                const opencal::domain::BlockGeometry geom(block_domain, global_geom);
                auto &macro = *blk.distributions.front().macro_view;
                geom.for_each_inner_cell(
                    [&](const opencal::core::LatticeIndex &, const opencal::core::LatticeIndex &g,
                        opencal::core::Index node)
                    {
                        const std::size_t gi =
                            static_cast<std::size_t>(g.x + field.nx * (g.y + field.ny * g.z));
                        field.rho[gi] = static_cast<double>(macro.rho(node));
                        field.ux[gi] = static_cast<double>(macro.ux(node));
                        field.uy[gi] = static_cast<double>(macro.uy(node));
                    });
            }
            sim.finalize();
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
            return field;
        }

        double max_field_diff(const TgvField &a, const TgvField &b)
        {
            EXPECT_EQ(a.nx, b.nx);
            EXPECT_EQ(a.ny, b.ny);
            double diff = 0.0;
            for (std::size_t i = 0; i < a.ux.size() && i < b.ux.size(); ++i)
            {
                diff = std::max(diff, std::abs(a.rho[i] - b.rho[i]));
                diff = std::max(diff, std::abs(a.ux[i] - b.ux[i]));
                diff = std::max(diff, std::abs(a.uy[i] - b.uy[i]));
            }
            return diff;
        }
    } // namespace

    // Default GPU path now uses the 1-Pass fused pull AA-pattern kernel; it must
    // reproduce the CPU single-buffer convention on a non-equilibrium TGV case.
    TEST(GpuFusedAa, DefaultPipelineMatchesCpuOnTaylorGreen)
    {
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0)
            GTEST_SKIP() << "no CUDA device available";

        const TgvField cpu = run_tgv_case("CpuSerial", "tgv_cpu", 10);
        const TgvField gpu = run_tgv_case("Cuda", "tgv_gpu", 10);
        EXPECT_LT(max_field_diff(cpu, gpu), 1e-10);
    }

    TEST(GpuFusedAa, MultiBlockGpuMatchesSingleBlockOnTaylorGreen)
    {
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0)
            GTEST_SKIP() << "no CUDA device available";

        const TgvField single = run_tgv_case("Cuda", "tgv_single", 10, 1);
        const TgvField multi = run_tgv_case("Cuda", "tgv_multi", 10, 2);
        EXPECT_LT(max_field_diff(single, multi), 1e-10);
    }

    TEST(GpuFusedAa, WallBoundedChannelMatchesCpu)
    {
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0)
            GTEST_SKIP() << "no CUDA device available";

        const TgvField cpu = run_tgv_case("CpuSerial", "wall_cpu", 10, 1, /*walls=*/true);
        const TgvField gpu = run_tgv_case("Cuda", "wall_gpu", 10, 1, /*walls=*/true);
        EXPECT_LT(max_field_diff(cpu, gpu), 1e-10);
    }
} // namespace

#endif // OPENCAL_ENABLE_CUDA
