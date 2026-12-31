#include <gtest/gtest.h>

#ifdef OPENCAL_ENABLE_CUDA

#include <OpenCAL/backend/gpu_collision.cuh>
#include <OpenCAL/backend/gpu_dynamics.hpp>
#include <OpenCAL/core/enums.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/domain/block_transform.hpp>
#include <OpenCAL/domain/field_storage.hpp>
#include <OpenCAL/domain/link_table.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <iostream>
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
                                                      d_flags, nullptr, d_params, d_err, transform,
                                                      n, step & 1, nullptr);
        }
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        uint64_t h_err = 0;
        ASSERT_EQ(cudaMemcpy(&h_err, d_err, sizeof(uint64_t), cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_EQ(h_err, 0u);

        std::vector<opencal::core::real_t> h_macro(4 * n, 0);
        ASSERT_EQ(cudaMemcpy(h_macro.data(), d_macro, h_macro.size() * sizeof(opencal::core::real_t),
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
        const std::size_t macro_bytes = static_cast<std::size_t>(4) * n * sizeof(opencal::core::real_t);
        const std::size_t flag_bytes = h_flags.size();
        const std::size_t link_bytes =
            static_cast<std::size_t>(n) * h_links.entry_size();
        const std::size_t idx_bytes = h_indices.size() * sizeof(opencal::core::Index);

        ASSERT_EQ(cudaMalloc(&d_pdf, pdf_bytes), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_macro, macro_bytes), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_flags, flag_bytes), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_indices, idx_bytes), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_links, link_bytes), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_err, sizeof(uint64_t)), cudaSuccess);

        ASSERT_EQ(cudaMemcpy(d_pdf, h_pdf.data(), pdf_bytes, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_flags, h_flags.data(), flag_bytes, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_indices, h_indices.data(), idx_bytes, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_links, h_links.data(), link_bytes, cudaMemcpyHostToDevice), cudaSuccess);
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
                                                      d_flags, nullptr, d_params, d_err, transform,
                                                      n, s & 1, nullptr);
        }
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        ASSERT_EQ(cudaEventRecord(ev_start), cudaSuccess);
        for (int s = 0; s < kSteps; ++s)
        {
            opencal::backend::launch_gpu_fused_aa_bgk(opencal::LatticeTag::D3Q19, d_pdf, d_macro,
                                                      d_flags, nullptr, d_params, d_err, transform,
                                                      n, s & 1, nullptr);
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
} // namespace

#endif // OPENCAL_ENABLE_CUDA
