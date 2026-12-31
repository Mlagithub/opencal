// ============================================================================
//  gpu_shan_chen.cu — Shan-Chen two-pass pre-collision kernels (Phase A)
// ============================================================================
//
//  Split into two launches because __syncthreads() only synchronises one CUDA
//  block: reading neighbour d_psi[nei] from the same kernel is a cross-block
//  data race under the CUDA memory model.  Launching psi evaluation and force
//  evaluation sequentially on the same stream guarantees grid-wide visibility
//  of d_psi before any neighbour lookup runs.

#ifdef OPENCAL_ENABLE_CUDA

#include <OpenCAL/backend/gpu_dynamics.hpp>
#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/domain/block_transform.hpp>
#include <OpenCAL/dynamics/multiphase/shan_chen/eos.hpp>
#include <OpenCAL/io/logger.hpp>

#include <cmath>

namespace opencal::backend
{

    // Pass 1: evaluate pseudopotential psi(rho) for every node (solid nodes
    // receive the configured wetting potential wall_psi).
    template <typename Eos>
    __global__ void launch_sc_compute_psi_kernel(const core::real_t *d_rho, const uint8_t *d_flag,
                                                 core::real_t *d_psi, core::Index node_count,
                                                 const Eos eos, core::real_t wall_psi)
    {
        const core::Index node =
            static_cast<core::Index>(blockIdx.x) * static_cast<core::Index>(blockDim.x) +
            static_cast<core::Index>(threadIdx.x);
        if (node >= node_count)
            return;

        if (d_flag != nullptr && d_flag[node] != static_cast<uint8_t>(NodeFlag::FLUID))
            d_psi[node] = wall_psi;
        else
            d_psi[node] = eos.psi(d_rho[node]);
    }

    // Pass 2: compute Shan-Chen interaction force from the completed d_psi
    // field, add body gravity, and clamp magnitude for Guo forcing stability.
    template <typename Lattice>
    __global__ void launch_sc_force_kernel(const core::real_t *d_rho, const uint8_t *d_flag,
                                           const core::real_t *d_psi, core::real_t *d_force,
                                           core::Index node_count,
                                           const DevicePseudopotentialParams params,
                                           const domain::BlockTransform transform)
    {
        const core::Index node =
            static_cast<core::Index>(blockIdx.x) * static_cast<core::Index>(blockDim.x) +
            static_cast<core::Index>(threadIdx.x);
        if (node >= node_count)
            return;

        if (d_flag != nullptr && d_flag[node] != static_cast<uint8_t>(NodeFlag::FLUID))
            return;

        constexpr int D = Lattice::D;
        const core::real_t psi_x = d_psi[node];
        if (psi_x <= core::real_t(0))
        {
            d_force[0 * node_count + node] = core::real_t(0);
            d_force[1 * node_count + node] = core::real_t(0);
            if (D >= 3)
                d_force[2 * node_count + node] = core::real_t(0);
            return;
        }

        core::real_t force[3] = {core::real_t(0), core::real_t(0), core::real_t(0)};
        const core::Index extents[3] = {static_cast<core::Index>(transform.nx),
                                        static_cast<core::Index>(transform.ny),
                                        static_cast<core::Index>(transform.nz)};

#pragma unroll
        for (int q = 0; q < Lattice::Q; ++q)
        {
            bool is_rest = true;
#pragma unroll
            for (int d = 0; d < D; ++d)
                if (Lattice::c_at(q, d) != 0)
                {
                    is_rest = false;
                    break;
                }
            if (is_rest)
                continue;

            // Pull convention reads x - c_q using this block's local extents.
            core::Index linear = 0;
            core::Index stride = 1;
#pragma unroll
            for (int d = 0; d < D; ++d)
            {
                linear += static_cast<core::Index>(Lattice::c_at(q, d)) * stride;
                stride *= extents[d];
            }
            const core::Index neighbor = node + (core::Index(0) - linear);

            core::real_t psi_neighbor = core::real_t(0);
            if (neighbor < node_count)
                psi_neighbor = d_psi[neighbor];

            const core::real_t coeff = params.G * psi_x * Lattice::w_at(q) * psi_neighbor;
#pragma unroll
            for (int d = 0; d < D; ++d)
                force[d] -= coeff * static_cast<core::real_t>(Lattice::c_at(q, d));
        }

        if (params.gravity_dir >= 0 && params.gravity_dir < D)
            force[params.gravity_dir] += params.gravity;

        core::real_t force_sq = core::real_t(0);
#pragma unroll
        for (int d = 0; d < D; ++d)
            force_sq += force[d] * force[d];
        const core::real_t force_mag = std::sqrt(force_sq);
        core::real_t rho_safe = d_rho[node];
        if (rho_safe < core::real_t(1e-6))
            rho_safe = core::real_t(1e-6);
        const core::real_t force_max = core::real_t(0.15) * rho_safe;
        if (force_mag > force_max)
        {
            const core::real_t scale = force_max / force_mag;
#pragma unroll
            for (int d = 0; d < D; ++d)
                force[d] *= scale;
        }

        d_force[0 * node_count + node] = force[0];
        d_force[1 * node_count + node] = force[1];
        if (D >= 3)
            d_force[2 * node_count + node] = force[2];
    }

    // ── Host-callable two-pass launcher ────────────────────────────────────────

    template <typename Lattice, typename Eos>
    void launch_sc_pre_collision(const core::real_t *d_rho, const uint8_t *d_flag,
                                 core::real_t *d_force, core::real_t *d_psi, core::Index node_count,
                                 const Eos &eos, const DevicePseudopotentialParams &params,
                                 const domain::BlockTransform &transform, cudaStream_t stream)
    {
        if (node_count == 0)
            return;
        constexpr int kThreads = 256;
        const int blocks =
            static_cast<int>((node_count + static_cast<core::Index>(kThreads) - 1) / kThreads);

        launch_sc_compute_psi_kernel<Eos>
            <<<blocks, kThreads, 0, stream>>>(d_rho, d_flag, d_psi, node_count, eos,
                                              params.wall_psi);
        launch_sc_force_kernel<Lattice><<<blocks, kThreads, 0, stream>>>(
            d_rho, d_flag, d_psi, d_force, node_count, params, transform);
    }

    // ── Explicit instantiations ────────────────────────────────────────────────

    template __global__ void launch_sc_compute_psi_kernel<dynamics::multiphase::ShanChenEOS>(
        const core::real_t *, const uint8_t *, core::real_t *, core::Index,
        const dynamics::multiphase::ShanChenEOS, core::real_t);

    template __global__ void launch_sc_force_kernel<core::lattice::D2Q9>(
        const core::real_t *, const uint8_t *, const core::real_t *, core::real_t *, core::Index,
        const DevicePseudopotentialParams, const domain::BlockTransform);
    template __global__ void launch_sc_force_kernel<core::lattice::D3Q19>(
        const core::real_t *, const uint8_t *, const core::real_t *, core::real_t *, core::Index,
        const DevicePseudopotentialParams, const domain::BlockTransform);
    template __global__ void launch_sc_force_kernel<core::lattice::D3Q27>(
        const core::real_t *, const uint8_t *, const core::real_t *, core::real_t *, core::Index,
        const DevicePseudopotentialParams, const domain::BlockTransform);

    template void launch_sc_pre_collision<core::lattice::D2Q9, dynamics::multiphase::ShanChenEOS>(
        const core::real_t *, const uint8_t *, core::real_t *, core::real_t *, core::Index,
        const dynamics::multiphase::ShanChenEOS &, const DevicePseudopotentialParams &,
        const domain::BlockTransform &, cudaStream_t);
    template void launch_sc_pre_collision<core::lattice::D3Q19, dynamics::multiphase::ShanChenEOS>(
        const core::real_t *, const uint8_t *, core::real_t *, core::real_t *, core::Index,
        const dynamics::multiphase::ShanChenEOS &, const DevicePseudopotentialParams &,
        const domain::BlockTransform &, cudaStream_t);
    template void launch_sc_pre_collision<core::lattice::D3Q27, dynamics::multiphase::ShanChenEOS>(
        const core::real_t *, const uint8_t *, core::real_t *, core::real_t *, core::Index,
        const dynamics::multiphase::ShanChenEOS &, const DevicePseudopotentialParams &,
        const domain::BlockTransform &, cudaStream_t);

} // namespace opencal::backend

#endif // OPENCAL_ENABLE_CUDA
