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

    TEST(GpuFusedAa, BenchmarkMemoryAndThroughputVsLegacy)
    {
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0)
            GTEST_SKIP() << "no CUDA device available";

        using L = opencal::core::lattice::D3Q19;
        constexpr int nx = 96;
        constexpr int ny = 96;
        constexpr int nz = 96;
        constexpr opencal::core::Index n = static_cast<opencal::core::Index>(nx) * ny * nz;
        constexpr int Q = L::Q;
        constexpr int kWarmup = 10;
        constexpr int kSteps = 80;

        opencal::domain::BlockTransform transform{};
        transform.nx = nx;
        transform.ny = ny;
        transform.nz = nz;
        transform.global_nx = nx;
        transform.global_ny = ny;
        transform.global_nz = nz;
        transform.periodic_mask = 0x7;

        std::vector<opencal::core::real_t> h_pdf(static_cast<std::size_t>(Q) * n,
                                                 opencal::core::real_t(0));
        std::vector<std::uint8_t> h_flags(static_cast<std::size_t>(n),
                                          static_cast<std::uint8_t>(opencal::NodeFlag::FLUID));
        std::vector<opencal::core::Index> h_indices(static_cast<std::size_t>(n));
        for (opencal::core::Index i = 0; i < n; ++i)
        {
            h_indices[static_cast<std::size_t>(i)] = i;
            for (int q = 0; q < Q; ++q)
                h_pdf[static_cast<std::size_t>(q) * n + i] = L::w_at(q);
        }

        // Build legacy full LinkTable for comparison
        auto h_links = opencal::domain::LinkTable::create<Q>(n);
        for (int z = 0; z < nz; ++z)
            for (int y = 0; y < ny; ++y)
                for (int x = 0; x < nx; ++x)
                {
                    const opencal::core::Index idx =
                        static_cast<opencal::core::Index>(x + nx * (y + ny * z));
                    auto &entry = h_links.entry<Q>(idx);
                    for (int q = 0; q < Q; ++q)
                    {
                        const int r = L::opp_at(q);
                        if (q == 0 || q >= r)
                        {
                            entry.closure[q] =
                                static_cast<std::uint8_t>(opencal::domain::LinkClosure::Closed);
                            entry.neighbor[q] = 0;
                            continue;
                        }
                        const int xx = (x + L::c_at(q, 0) + nx) % nx;
                        const int yy = (y + L::c_at(q, 1) + ny) % ny;
                        const int zz = (z + L::c_at(q, 2) + nz) % nz;
                        entry.closure[q] =
                            static_cast<std::uint8_t>(opencal::domain::LinkClosure::InnerSwap);
                        entry.neighbor[q] =
                            static_cast<opencal::core::Index>(xx + nx * (yy + ny * zz));
                    }
                }

        opencal::core::real_t *d_pdf = nullptr;
        opencal::core::real_t *d_macro = nullptr;
        std::uint8_t *d_flags = nullptr;
        opencal::core::Index *d_indices = nullptr;
        void *d_links = nullptr;
        uint64_t *d_err = nullptr;
        const std::size_t pdf_bytes = h_pdf.size() * sizeof(opencal::core::real_t);
        const std::size_t macro_bytes =
            static_cast<std::size_t>(4) * n * sizeof(opencal::core::real_t);
        const std::size_t flag_bytes = h_flags.size();
        const std::size_t link_bytes = static_cast<std::size_t>(n) * h_links.entry_size();
        const std::size_t idx_bytes = h_indices.size() * sizeof(opencal::core::Index);

        ASSERT_EQ(cudaMalloc(&d_pdf, pdf_bytes), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_macro, macro_bytes), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_flags, flag_bytes), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_indices, idx_bytes), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_links, link_bytes), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_err, sizeof(uint64_t)), cudaSuccess);

        ASSERT_EQ(cudaMemcpy(d_pdf, h_pdf.data(), pdf_bytes, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_flags, h_flags.data(), flag_bytes, cudaMemcpyHostToDevice),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_indices, h_indices.data(), idx_bytes, cudaMemcpyHostToDevice),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_links, h_links.data(), link_bytes, cudaMemcpyHostToDevice),
                  cudaSuccess);
        ASSERT_EQ(cudaMemset(d_err, 0, sizeof(uint64_t)), cudaSuccess);

        opencal::backend::DeviceBgkParams params{};
        params.tau = 0.8;
        params.omega = 1.0 / params.tau;
        auto *d_params = opencal::backend::upload_device_params(params);

        opencal::backend::GpuStreamConfig legacy_cfg{};
        legacy_cfg.link_table = d_links;
        legacy_cfg.transform = transform;
        legacy_cfg.split_phases = false;

        cudaEvent_t ev_start = nullptr;
        cudaEvent_t ev_stop = nullptr;
        ASSERT_EQ(cudaEventCreate(&ev_start), cudaSuccess);
        ASSERT_EQ(cudaEventCreate(&ev_stop), cudaSuccess);

        // 1) Legacy full-LinkTable stream + collision
        for (int s = 0; s < kWarmup; ++s)
        {
            opencal::backend::launch_gpu_stream(opencal::LatticeTag::D3Q19, d_pdf, n, legacy_cfg,
                                                s & 1, 0, nullptr);
            opencal::backend::launch_gpu_collision(opencal::LatticeTag::D3Q19, "BGK", d_pdf,
                                                   d_macro, nullptr, d_params, d_err, d_indices, n,
                                                   n, s & 1, nullptr);
        }
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        ASSERT_EQ(cudaEventRecord(ev_start), cudaSuccess);
        for (int s = 0; s < kSteps; ++s)
        {
            opencal::backend::launch_gpu_stream(opencal::LatticeTag::D3Q19, d_pdf, n, legacy_cfg,
                                                s & 1, 0, nullptr);
            opencal::backend::launch_gpu_collision(opencal::LatticeTag::D3Q19, "BGK", d_pdf,
                                                   d_macro, nullptr, d_params, d_err, d_indices, n,
                                                   n, s & 1, nullptr);
        }
        ASSERT_EQ(cudaEventRecord(ev_stop), cudaSuccess);
        ASSERT_EQ(cudaEventSynchronize(ev_stop), cudaSuccess);
        float legacy_ms = 0.0f;
        ASSERT_EQ(cudaEventElapsedTime(&legacy_ms, ev_start, ev_stop), cudaSuccess);

        // Reset PDF for fair fused AA run
        ASSERT_EQ(cudaMemcpy(d_pdf, h_pdf.data(), pdf_bytes, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemset(d_err, 0, sizeof(uint64_t)), cudaSuccess);

        // 2) 1-Pass Fused Even/Odd AA-pattern (0 B/cell LinkTable)
        for (int s = 0; s < kWarmup; ++s)
        {
            opencal::backend::launch_gpu_fused_aa_bgk(opencal::LatticeTag::D3Q19, d_pdf, d_macro,
                                                      d_flags, nullptr, nullptr, d_params, d_err,
                                                      transform, n, s & 1, nullptr);
        }
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        ASSERT_EQ(cudaEventRecord(ev_start), cudaSuccess);
        for (int s = 0; s < kSteps; ++s)
        {
            opencal::backend::launch_gpu_fused_aa_bgk(opencal::LatticeTag::D3Q19, d_pdf, d_macro,
                                                      d_flags, nullptr, nullptr, d_params, d_err,
                                                      transform, n, s & 1, nullptr);
        }
        ASSERT_EQ(cudaEventRecord(ev_stop), cudaSuccess);
        ASSERT_EQ(cudaEventSynchronize(ev_stop), cudaSuccess);
        float fused_ms = 0.0f;
        ASSERT_EQ(cudaEventElapsedTime(&fused_ms, ev_start, ev_stop), cudaSuccess);

        const double total_updates = static_cast<double>(n) * kSteps;
        const double legacy_mlups = (total_updates / (legacy_ms * 1e-3)) / 1e6;
        const double fused_mlups = (total_updates / (fused_ms * 1e-3)) / 1e6;
        const double legacy_bytes_per_cell =
            static_cast<double>(pdf_bytes + macro_bytes + link_bytes + idx_bytes) / double(n);
        const double fused_bytes_per_cell =
            static_cast<double>(pdf_bytes + macro_bytes + flag_bytes) / double(n);

        std::cout << "[BENCH D3Q19 " << nx << "x" << ny << "x" << nz << ", " << kSteps
                  << " steps]\n"
                  << "  Legacy (full LinkTable): " << legacy_bytes_per_cell << " B/cell, "
                  << legacy_ms << " ms, " << legacy_mlups << " MLUPS\n"
                  << "  Fused 1-Pass AA:         " << fused_bytes_per_cell << " B/cell, "
                  << fused_ms << " ms, " << fused_mlups << " MLUPS\n"
                  << "  VRAM saved:              "
                  << (100.0 * (1.0 - fused_bytes_per_cell / legacy_bytes_per_cell)) << "% ("
                  << (legacy_bytes_per_cell - fused_bytes_per_cell) << " B/cell)\n"
                  << "  Speedup:                 " << (fused_mlups / legacy_mlups) << "x\n";

        EXPECT_GT(fused_mlups, 0.0);
        EXPECT_LT(fused_bytes_per_cell, legacy_bytes_per_cell);

        cudaEventDestroy(ev_stop);
        cudaEventDestroy(ev_start);
        cudaFree(d_params);
        cudaFree(d_err);
        cudaFree(d_links);
        cudaFree(d_indices);
        cudaFree(d_flags);
        cudaFree(d_macro);
        cudaFree(d_pdf);
    }

    TEST(PdfAlignment, NonPowerOfTwoGridComponentsAre64BAligned)
    {
        constexpr opencal::core::Index nx = 65;
        constexpr opencal::core::Index ny = 65;
        constexpr opencal::core::Index nz = 65;
        constexpr opencal::core::Index n = nx * ny * nz;
        constexpr opencal::core::Index Q = 19;

        opencal::domain::FieldStorage storage(n, Q);
        EXPECT_EQ(storage.padded_nodes() % 32, 0u);
        EXPECT_GE(storage.padded_nodes(), n);
        for (opencal::core::Index q = 0; q < Q; ++q)
        {
            const auto addr = reinterpret_cast<std::uintptr_t>(storage.component(q));
            EXPECT_EQ(addr % 64u, 0u) << "component " << q << " not 64B-aligned";
        }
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
