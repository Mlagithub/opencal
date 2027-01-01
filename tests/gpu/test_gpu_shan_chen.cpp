#include <gtest/gtest.h>

#ifdef OPENCAL_ENABLE_CUDA

#include <OpenCAL/backend/gpu_dynamics.hpp>
#include <OpenCAL/backend/gpu_shan_chen.cuh>
#include <OpenCAL/communication/global_reduce.hpp>
#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/core/enums.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/domain/block_geometry.hpp>
#include <OpenCAL/domain/block_transform.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/dynamics/multiphase/shan_chen/eos.hpp>
#include <OpenCAL/pipeline/simulation.hpp>

#include <paramweave/parameter.h>

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace
{
    using opencal::core::Index;
    using opencal::core::real_t;

    template <typename Lattice, typename Eos>
    void compute_sc_cpu_reference(const std::vector<real_t> &rho,
                                  const std::vector<std::uint8_t> &flags, int nx, int ny, int nz,
                                  bool per_x, bool per_y, bool per_z, const Eos &eos, real_t G,
                                  real_t wall_psi, real_t gravity, int gravity_dir,
                                  std::vector<real_t> &psi_out, std::vector<real_t> &force_out)
    {
        constexpr int D = Lattice::D;
        constexpr int Q = Lattice::Q;
        const Index n = static_cast<Index>(nx) * ny * nz;
        psi_out.assign(static_cast<std::size_t>(n), real_t(0));
        force_out.assign(static_cast<std::size_t>(3) * n, real_t(0));

        for (Index idx = 0; idx < n; ++idx)
        {
            if (flags[static_cast<std::size_t>(idx)] !=
                static_cast<std::uint8_t>(opencal::NodeFlag::FLUID))
            {
                psi_out[static_cast<std::size_t>(idx)] = wall_psi;
            }
            else if constexpr (std::is_same_v<Eos, opencal::dynamics::multiphase::ShanChenEOS>)
            {
                psi_out[static_cast<std::size_t>(idx)] =
                    eos.psi(rho[static_cast<std::size_t>(idx)]);
            }
            else
            {
                psi_out[static_cast<std::size_t>(idx)] =
                    eos.psi(rho[static_cast<std::size_t>(idx)], G);
            }
        }

        for (int z = 0; z < nz; ++z)
        {
            for (int y = 0; y < ny; ++y)
            {
                for (int x = 0; x < nx; ++x)
                {
                    const Index idx = static_cast<Index>(x + nx * (y + ny * z));
                    if (flags[static_cast<std::size_t>(idx)] !=
                        static_cast<std::uint8_t>(opencal::NodeFlag::FLUID))
                        continue;

                    const real_t psi_x = psi_out[static_cast<std::size_t>(idx)];
                    if (psi_x <= real_t(0))
                        continue;

                    real_t F[3] = {real_t(0), real_t(0), real_t(0)};
                    for (int q = 0; q < Q; ++q)
                    {
                        const int cx = Lattice::c_at(q, 0);
                        const int cy = D >= 2 ? Lattice::c_at(q, 1) : 0;
                        const int cz = D >= 3 ? Lattice::c_at(q, 2) : 0;
                        if (cx == 0 && cy == 0 && cz == 0)
                            continue;

                        int xx = x + cx;
                        int yy = y + cy;
                        int zz = z + cz;
                        if (per_x)
                            xx = (xx + nx) % nx;
                        else if (xx < 0 || xx >= nx)
                            continue;
                        if (per_y)
                            yy = (yy + ny) % ny;
                        else if (yy < 0 || yy >= ny)
                            continue;
                        if (D >= 3)
                        {
                            if (per_z)
                                zz = (zz + nz) % nz;
                            else if (zz < 0 || zz >= nz)
                                continue;
                        }
                        else
                        {
                            zz = 0;
                        }

                        const Index nb = static_cast<Index>(xx + nx * (yy + ny * zz));
                        const real_t psi_nb = psi_out[static_cast<std::size_t>(nb)];
                        const real_t coeff = G * psi_x * Lattice::w_at(q) * psi_nb;
                        for (int d = 0; d < D; ++d)
                            F[d] -= coeff * static_cast<real_t>(Lattice::c_at(q, d));
                    }

                    if (gravity_dir >= 0 && gravity_dir < D)
                        F[gravity_dir] += gravity;

                    real_t F_sq = 0;
                    for (int d = 0; d < D; ++d)
                        F_sq += F[d] * F[d];
                    const real_t F_mag = std::sqrt(F_sq);
                    const real_t rho_safe = rho[static_cast<std::size_t>(idx)] < real_t(1e-6)
                                                ? real_t(1e-6)
                                                : rho[static_cast<std::size_t>(idx)];
                    const real_t F_max = real_t(0.15) * rho_safe;
                    if (F_mag > F_max)
                    {
                        const real_t scale = F_max / F_mag;
                        for (int d = 0; d < D; ++d)
                            F[d] *= scale;
                    }

                    for (int d = 0; d < D; ++d)
                        force_out[static_cast<std::size_t>(d) * n + idx] = F[d];
                }
            }
        }
    }

    template <typename Lattice, typename Eos>
    void verify_sc_gpu_vs_cpu(opencal::LatticeTag lattice_tag, opencal::backend::ScEosKind eos_kind,
                              const Eos &eos, int nx, int ny, int nz, bool per_x, bool per_y,
                              bool per_z, real_t G, real_t wall_psi, real_t gravity,
                              int gravity_dir, bool add_solid_wall = false)
    {
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0)
            GTEST_SKIP() << "no CUDA device available";

        const Index n = static_cast<Index>(nx) * ny * nz;
        std::vector<real_t> h_rho(static_cast<std::size_t>(n));
        std::vector<std::uint8_t> h_flags(static_cast<std::size_t>(n),
                                          static_cast<std::uint8_t>(opencal::NodeFlag::FLUID));

        const double cx = 0.5 * (nx - 1);
        const double cy = 0.5 * (ny - 1);
        const double cz = 0.5 * (nz - 1);
        for (int z = 0; z < nz; ++z)
            for (int y = 0; y < ny; ++y)
                for (int x = 0; x < nx; ++x)
                {
                    const Index idx = static_cast<Index>(x + nx * (y + ny * z));
                    const double dx = x - cx;
                    const double dy = y - cy;
                    const double dz = Lattice::D == 3 ? (z - cz) : 0.0;
                    const double r2 = dx * dx + dy * dy + dz * dz;
                    // Smooth droplet density profile
                    h_rho[static_cast<std::size_t>(idx)] = 0.15 + 1.45 * std::exp(-r2 / 16.0);
                    if (add_solid_wall && y == 0)
                        h_flags[static_cast<std::size_t>(idx)] =
                            static_cast<std::uint8_t>(opencal::NodeFlag::SOLID_BOUNCE_BACK);
                }

        std::vector<real_t> ref_psi;
        std::vector<real_t> ref_force;
        compute_sc_cpu_reference<Lattice>(h_rho, h_flags, nx, ny, nz, per_x, per_y, per_z, eos, G,
                                          wall_psi, gravity, gravity_dir, ref_psi, ref_force);

        opencal::domain::BlockTransform transform{};
        transform.nx = nx;
        transform.ny = ny;
        transform.nz = nz;
        transform.global_nx = nx;
        transform.global_ny = ny;
        transform.global_nz = nz;
        transform.periodic_mask = (per_x ? 1u : 0u) | (per_y ? 2u : 0u) | (per_z ? 4u : 0u);

        opencal::backend::DevicePseudopotentialParams params{};
        params.G = G;
        params.wall_psi = wall_psi;
        params.gravity = gravity;
        params.gravity_dir = gravity_dir;

        real_t *d_rho = nullptr;
        std::uint8_t *d_flags = nullptr;
        real_t *d_psi = nullptr;
        real_t *d_force = nullptr;
        ASSERT_EQ(cudaMalloc(&d_rho, n * sizeof(real_t)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_flags, n * sizeof(std::uint8_t)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_psi, n * sizeof(real_t)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_force, 3 * n * sizeof(real_t)), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_rho, h_rho.data(), n * sizeof(real_t), cudaMemcpyHostToDevice),
                  cudaSuccess);
        ASSERT_EQ(
            cudaMemcpy(d_flags, h_flags.data(), n * sizeof(std::uint8_t), cudaMemcpyHostToDevice),
            cudaSuccess);
        ASSERT_EQ(cudaMemset(d_force, 0, 3 * n * sizeof(real_t)), cudaSuccess);

        opencal::backend::launch_sc_compute_psi_by_eos(eos_kind, d_rho, d_flags, d_psi, n, G,
                                                       wall_psi, nullptr);
        opencal::backend::launch_sc_force_by_tag(lattice_tag, d_rho, d_flags, d_psi, d_force, n,
                                                 params, transform, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        std::vector<real_t> h_psi(static_cast<std::size_t>(n));
        std::vector<real_t> h_force(static_cast<std::size_t>(3) * n);
        ASSERT_EQ(cudaMemcpy(h_psi.data(), d_psi, n * sizeof(real_t), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        ASSERT_EQ(
            cudaMemcpy(h_force.data(), d_force, 3 * n * sizeof(real_t), cudaMemcpyDeviceToHost),
            cudaSuccess);

        real_t max_psi_err = 0;
        real_t max_force_err = 0;
        for (std::size_t i = 0; i < h_psi.size(); ++i)
            max_psi_err = std::max(max_psi_err, std::abs(h_psi[i] - ref_psi[i]));
        for (std::size_t i = 0; i < h_force.size(); ++i)
            max_force_err = std::max(max_force_err, std::abs(h_force[i] - ref_force[i]));

        EXPECT_LT(max_psi_err, 1e-12);
        EXPECT_LT(max_force_err, 1e-12);

        cudaFree(d_force);
        cudaFree(d_psi);
        cudaFree(d_flags);
        cudaFree(d_rho);
    }

    TEST(GpuShanChen, DropletMatchesCpuD2Q9)
    {
        verify_sc_gpu_vs_cpu<opencal::core::lattice::D2Q9>(
            opencal::LatticeTag::D2Q9, opencal::backend::ScEosKind::ShanChen,
            opencal::dynamics::multiphase::ShanChenEOS(1.0), 24, 24, 1, true, true, false, -5.0,
            0.25, -1e-4, 1, true);
    }

    TEST(GpuShanChen, DropletMatchesCpuD3Q19)
    {
        verify_sc_gpu_vs_cpu<opencal::core::lattice::D3Q19>(
            opencal::LatticeTag::D3Q19, opencal::backend::ScEosKind::ShanChen,
            opencal::dynamics::multiphase::ShanChenEOS(1.0), 12, 12, 12, true, true, true, -5.0,
            0.0, 0.0, 1, false);
    }

    TEST(GpuShanChen, NonPeriodicEdgesDoNotWrapAcrossRows)
    {
        verify_sc_gpu_vs_cpu<opencal::core::lattice::D2Q9>(
            opencal::LatticeTag::D2Q9, opencal::backend::ScEosKind::ShanChen,
            opencal::dynamics::multiphase::ShanChenEOS(1.0), 17, 13, 1, false, false, false, -5.0,
            0.3, 0.0, 1, false);
    }

    TEST(GpuShanChen, AllFourEosMatchCpuPsiAndForce)
    {
        verify_sc_gpu_vs_cpu<opencal::core::lattice::D2Q9>(
            opencal::LatticeTag::D2Q9, opencal::backend::ScEosKind::CarnahanStarling,
            opencal::dynamics::multiphase::CarnahanStarlingEOS{}, 16, 16, 1, true, true, false,
            -1.0, 0.0, 0.0, 1, false);
        verify_sc_gpu_vs_cpu<opencal::core::lattice::D2Q9>(
            opencal::LatticeTag::D2Q9, opencal::backend::ScEosKind::VanDerWaals,
            opencal::dynamics::multiphase::VanDerWaalsEOS{}, 16, 16, 1, true, true, false, -1.0,
            0.0, 0.0, 1, false);
        verify_sc_gpu_vs_cpu<opencal::core::lattice::D2Q9>(
            opencal::LatticeTag::D2Q9, opencal::backend::ScEosKind::PengRobinson,
            opencal::dynamics::multiphase::PengRobinsonEOS{}, 16, 16, 1, true, true, false, -1.0,
            0.0, 0.0, 1, false);
    }

    TEST(GpuShanChen, MultiBlockDropletMatchesCpuD2Q9)
    {
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0)
            GTEST_SKIP() << "no CUDA device available";

        using L = opencal::core::lattice::D2Q9;
        constexpr int gnx = 24;
        constexpr int gny = 24;
        constexpr int hx = 1;
        constexpr int hy = 1;
        const real_t G = -5.0;
        const real_t wall_psi = 0.0;
        const real_t gravity = 0.0;
        const int gravity_dir = 1;
        opencal::dynamics::multiphase::ShanChenEOS eos(1.0);

        // Single-block CPU reference (periodic X & Y).
        const Index gn = static_cast<Index>(gnx) * gny;
        std::vector<real_t> h_rho_global(static_cast<std::size_t>(gn));
        std::vector<std::uint8_t> h_flags_global(
            static_cast<std::size_t>(gn), static_cast<std::uint8_t>(opencal::NodeFlag::FLUID));
        const double cx = 0.5 * (gnx - 1);
        const double cy = 0.5 * (gny - 1);
        for (int y = 0; y < gny; ++y)
            for (int x = 0; x < gnx; ++x)
            {
                const double dx = x - cx;
                const double dy = y - cy;
                h_rho_global[static_cast<std::size_t>(x + gnx * y)] =
                    0.15 + 1.45 * std::exp(-(dx * dx + dy * dy) / 16.0);
            }

        std::vector<real_t> ref_psi;
        std::vector<real_t> ref_force;
        compute_sc_cpu_reference<L>(h_rho_global, h_flags_global, gnx, gny, 1, true, true, false,
                                    eos, G, wall_psi, gravity, gravity_dir, ref_psi, ref_force);

        // Decompose into 2x2 overlapping GPU blocks with 1-cell halo.
        struct GpuBlock
        {
            int ox = 0, oy = 0, inx = 0, iny = 0, nx = 0, ny = 0;
            real_t *d_rho = nullptr;
            std::uint8_t *d_flags = nullptr;
            real_t *d_psi = nullptr;
            real_t *d_force = nullptr;
            opencal::domain::BlockTransform tr{};
        };
        std::vector<GpuBlock> blocks(4);
        for (int by = 0; by < 2; ++by)
        {
            for (int bx = 0; bx < 2; ++bx)
            {
                auto &b = blocks[static_cast<std::size_t>(bx + 2 * by)];
                b.ox = bx * (gnx / 2);
                b.oy = by * (gny / 2);
                b.inx = gnx / 2;
                b.iny = gny / 2;
                b.nx = b.inx + 2 * hx;
                b.ny = b.iny + 2 * hy;
                const Index n = static_cast<Index>(b.nx) * b.ny;
                std::vector<real_t> h_rho(static_cast<std::size_t>(n), 0);
                std::vector<std::uint8_t> h_flags(
                    static_cast<std::size_t>(n),
                    static_cast<std::uint8_t>(opencal::NodeFlag::FLUID));
                for (int ly = 0; ly < b.ny; ++ly)
                    for (int lx = 0; lx < b.nx; ++lx)
                    {
                        const int gx = ((b.ox + lx - hx) % gnx + gnx) % gnx;
                        const int gy = ((b.oy + ly - hy) % gny + gny) % gny;
                        h_rho[static_cast<std::size_t>(lx + b.nx * ly)] =
                            h_rho_global[static_cast<std::size_t>(gx + gnx * gy)];
                    }
                ASSERT_EQ(cudaMalloc(&b.d_rho, n * sizeof(real_t)), cudaSuccess);
                ASSERT_EQ(cudaMalloc(&b.d_flags, n * sizeof(std::uint8_t)), cudaSuccess);
                ASSERT_EQ(cudaMalloc(&b.d_psi, n * sizeof(real_t)), cudaSuccess);
                ASSERT_EQ(cudaMalloc(&b.d_force, 3 * n * sizeof(real_t)), cudaSuccess);
                ASSERT_EQ(
                    cudaMemcpy(b.d_rho, h_rho.data(), n * sizeof(real_t), cudaMemcpyHostToDevice),
                    cudaSuccess);
                ASSERT_EQ(cudaMemcpy(b.d_flags, h_flags.data(), n * sizeof(std::uint8_t),
                                     cudaMemcpyHostToDevice),
                          cudaSuccess);
                ASSERT_EQ(cudaMemset(b.d_psi, 0, n * sizeof(real_t)), cudaSuccess);
                ASSERT_EQ(cudaMemset(b.d_force, 0, 3 * n * sizeof(real_t)), cudaSuccess);
                b.tr.nx = b.nx;
                b.tr.ny = b.ny;
                b.tr.nz = 1;
                b.tr.global_nx = gnx;
                b.tr.global_ny = gny;
                b.tr.global_nz = 1;
                b.tr.periodic_mask = 0; // halo-filled, no intra-block wrap
            }
        }

        // Pass 1 on all blocks.
        for (auto &b : blocks)
            opencal::backend::launch_sc_compute_psi_by_eos(
                opencal::backend::ScEosKind::ShanChen, b.d_rho, b.d_flags, b.d_psi,
                static_cast<Index>(b.nx) * b.ny, G, wall_psi, nullptr);

        // D2D psi halo exchange between all overlapping block pairs.
        for (std::size_t di = 0; di < blocks.size(); ++di)
        {
            const auto &dst = blocks[di];
            for (std::size_t si = 0; si < blocks.size(); ++si)
            {
                if (si == di)
                    continue;
                const auto &src = blocks[si];
                std::vector<Index> h_dst, h_src;
                for (int ly = 0; ly < dst.ny; ++ly)
                    for (int lx = 0; lx < dst.nx; ++lx)
                    {
                        if (lx >= hx && lx < hx + dst.inx && ly >= hy && ly < hy + dst.iny)
                            continue;
                        const int gx = ((dst.ox + lx - hx) % gnx + gnx) % gnx;
                        const int gy = ((dst.oy + ly - hy) % gny + gny) % gny;
                        if (gx >= src.ox && gx < src.ox + src.inx && gy >= src.oy &&
                            gy < src.oy + src.iny)
                        {
                            const int slx = gx - src.ox + hx;
                            const int sly = gy - src.oy + hy;
                            h_dst.push_back(static_cast<Index>(lx + dst.nx * ly));
                            h_src.push_back(static_cast<Index>(slx + src.nx * sly));
                        }
                    }
                if (h_dst.empty())
                    continue;
                Index *d_dst_idx = nullptr;
                Index *d_src_idx = nullptr;
                const std::size_t bytes = h_dst.size() * sizeof(Index);
                ASSERT_EQ(cudaMalloc(&d_dst_idx, bytes), cudaSuccess);
                ASSERT_EQ(cudaMalloc(&d_src_idx, bytes), cudaSuccess);
                ASSERT_EQ(cudaMemcpy(d_dst_idx, h_dst.data(), bytes, cudaMemcpyHostToDevice),
                          cudaSuccess);
                ASSERT_EQ(cudaMemcpy(d_src_idx, h_src.data(), bytes, cudaMemcpyHostToDevice),
                          cudaSuccess);
                opencal::backend::launch_sc_copy_psi_pairs(
                    dst.d_psi, src.d_psi, d_dst_idx, d_src_idx, static_cast<Index>(h_dst.size()),
                    nullptr);
                cudaFree(d_dst_idx);
                cudaFree(d_src_idx);
            }
        }

        // Pass 2 on all blocks.
        opencal::backend::DevicePseudopotentialParams params{};
        params.G = G;
        params.wall_psi = wall_psi;
        params.gravity = gravity;
        params.gravity_dir = gravity_dir;
        for (auto &b : blocks)
            opencal::backend::launch_sc_force_by_tag(
                opencal::LatticeTag::D2Q9, b.d_rho, b.d_flags, b.d_psi, b.d_force,
                static_cast<Index>(b.nx) * b.ny, params, b.tr, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        real_t max_force_err = 0;
        for (auto &b : blocks)
        {
            const Index n = static_cast<Index>(b.nx) * b.ny;
            std::vector<real_t> h_force(static_cast<std::size_t>(3) * n);
            ASSERT_EQ(cudaMemcpy(h_force.data(), b.d_force, 3 * n * sizeof(real_t),
                                 cudaMemcpyDeviceToHost),
                      cudaSuccess);
            for (int ly = hy; ly < hy + b.iny; ++ly)
                for (int lx = hx; lx < hx + b.inx; ++lx)
                {
                    const int gx = b.ox + (lx - hx);
                    const int gy = b.oy + (ly - hy);
                    const Index gidx = static_cast<Index>(gx + gnx * gy);
                    const Index lidx = static_cast<Index>(lx + b.nx * ly);
                    for (int d = 0; d < 2; ++d)
                        max_force_err =
                            std::max(max_force_err,
                                     std::abs(h_force[static_cast<std::size_t>(d) * n + lidx] -
                                              ref_force[static_cast<std::size_t>(d) * gn + gidx]));
                }
            cudaFree(b.d_force);
            cudaFree(b.d_psi);
            cudaFree(b.d_flags);
            cudaFree(b.d_rho);
        }
        EXPECT_LT(max_force_err, 1e-12);
    }

#ifdef OPENCAL_ENABLE_MPI
    const opencal::communication::MpiGuard &ensure_mpi_environment()
    {
        static opencal::communication::MpiEnvironment environment;
        return opencal::communication::MpiGuard::instance();
    }

    // Two-rank GPU droplet: Pass 1 + cross-rank psi halo exchange + Pass 2 must
    // reproduce the single-domain CPU Shan-Chen force on every inner node.
    TEST(MpiGpuShanChen, TwoRankDropletMatchesCpuReference)
    {
        const auto &mpi = ensure_mpi_environment();
        if (mpi.size() != 2)
            GTEST_SKIP() << "run through mpiexec -n 2";
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0)
            GTEST_SKIP() << "no CUDA device available";

        using L = opencal::core::lattice::D2Q9;
        constexpr real_t G = -5.0;
        constexpr real_t wall_psi = 1.0;
        constexpr real_t gravity = -2e-4;
        const int gravity_dir = 1;

        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        const auto dir =
            std::filesystem::temp_directory_path() / ("opencal_sc_mpi_" + std::to_string(stamp));
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
        const auto config_path = dir / "case.yaml";
        {
            std::ofstream out(config_path, std::ios::binary | std::ios::trunc);
            out << R"YAML(
Materials:
  dense: { density: 1.8 }
  light: { density: 0.2 }

Domain:
  Resolution: 16
  Size: [1.0, 1.0, 0.0]
  Periodic: ["x", "y"]
  Decomposition:
    Blocks: [2, 1, 1]

Physics:
  Model: "Pseudopotential"
  Re: 75.0
  L0: 1.0
  G: -5.0
  gravity: -2e-4
  wall_psi: 1.0

Execution:
  MaxSteps: 1
  Backend: "Cuda"
  Convergence:
    Enabled: false
  Observers: []

Zones:
  - name: "ambient_fluid"
    geometry: { type: "Box", min: [0.0, 0.0, 0.0], max: [1.0, 1.0, 0.0] }
    material: "dense"
  - name: "droplet"
    geometry:
      type: "Cylinder"
      center: [0.5, 0.5, 0.0]
      radius: 0.2
      axis: "z"
      height: 0.0
    material: "light"
)YAML";
        }

        paramweave::Parameter params;
        params.load(config_path.string());
        auto sim = opencal::Simulation::init(params.view(), "sc_mpi", (dir / "out").string());
        ASSERT_EQ(sim.assembly().blocks.size(), 1u);
        ASSERT_FALSE(sim.assembly().device_assemblies.empty());

        // Resolution N produces N+1 nodes per axis; read the real global extents.
        const auto &grid = sim.assembly().global_domain;
        const Index gnx = static_cast<Index>(grid.Nx);
        const Index gny = static_cast<Index>(grid.Ny);
        const Index gn = gnx * gny;
        const opencal::domain::GridGeometry global_geom(gnx, gny, 1, true, true, false);
        std::vector<real_t> global_rho(static_cast<std::size_t>(gn), real_t(0));
        real_t initial_mass = 0;
        for (auto &blk : sim.assembly().blocks)
        {
            auto &dist = blk.distributions.front();
            ASSERT_TRUE(dist.macro_view.has_value());
            auto &macro = *dist.macro_view;
            const auto block_domain = blk.domain();
            const opencal::domain::BlockGeometry geom(block_domain, global_geom);
            geom.for_each_inner_cell(
                [&](const opencal::core::LatticeIndex &, const opencal::core::LatticeIndex &g,
                    opencal::core::Index node)
                {
                    const opencal::core::Index gidx = g.x + gnx * (g.y + gny * g.z);
                    global_rho[static_cast<std::size_t>(gidx)] = macro.rho(node);
                    initial_mass += macro.rho(node);
                });
        }
        opencal::communication::global_sum_array(
            opencal::core::span<real_t>(global_rho.data(), global_rho.size()));
        opencal::communication::global_sum_array(opencal::core::span<real_t>(&initial_mass, 1));

        std::vector<std::uint8_t> flags(static_cast<std::size_t>(gn),
                                        static_cast<std::uint8_t>(opencal::NodeFlag::FLUID));
        std::vector<real_t> ref_psi;
        std::vector<real_t> ref_force;
        compute_sc_cpu_reference<L>(global_rho, flags, gnx, gny, 1, true, true, false,
                                    opencal::dynamics::multiphase::ShanChenEOS(1.0), G, wall_psi,
                                    gravity, gravity_dir, ref_psi, ref_force);

        ASSERT_EQ(sim.run_to(1), opencal::RunStatus::Completed);

        auto &dev = sim.assembly().device_assemblies.front();
        ASSERT_EQ(dev.distributions.size(), 1u);
        ASSERT_TRUE(dev.distributions.front().force_storage.has_value());
        const auto &force_dev = *dev.distributions.front().force_storage;
        const Index stride = force_dev.num_nodes();
        std::vector<real_t> h_force(static_cast<std::size_t>(3) * stride);
        ASSERT_EQ(cudaMemcpy(h_force.data(), force_dev.data(), h_force.size() * sizeof(real_t),
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);

        real_t max_force_err = 0;
        for (auto &blk : sim.assembly().blocks)
        {
            const auto block_domain = blk.domain();
            const opencal::domain::BlockGeometry geom(block_domain, global_geom);
            geom.for_each_inner_cell(
                [&](const opencal::core::LatticeIndex &, const opencal::core::LatticeIndex &g,
                    opencal::core::Index node)
                {
                    const opencal::core::Index gidx = g.x + gnx * (g.y + gny * g.z);
                    for (int d = 0; d < 2; ++d)
                        max_force_err =
                            std::max(max_force_err,
                                     std::abs(h_force[static_cast<std::size_t>(d) * stride + node] -
                                              ref_force[static_cast<std::size_t>(d) * gn + gidx]));
                });
        }
        EXPECT_LT(max_force_err, 1e-12);

        // Periodic Shan-Chen forcing conserves total mass over a step.
        real_t final_mass = 0;
        for (auto &blk : sim.assembly().blocks)
        {
            auto &dist = blk.distributions.front();
            auto &macro = *dist.macro_view;
            const auto block_domain = blk.domain();
            const opencal::domain::BlockGeometry geom(block_domain, global_geom);
            geom.for_each_inner_cell(
                [&](const opencal::core::LatticeIndex &, const opencal::core::LatticeIndex &,
                    opencal::core::Index node) { final_mass += macro.rho(node); });
        }
        opencal::communication::global_sum_array(opencal::core::span<real_t>(&final_mass, 1));
        EXPECT_NEAR(static_cast<double>(final_mass), static_cast<double>(initial_mass), 1e-9);

        sim.finalize();
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
#endif
} // namespace

#endif // OPENCAL_ENABLE_CUDA
