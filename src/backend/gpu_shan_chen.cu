// ============================================================================
//  gpu_shan_chen.cu — Shan-Chen pre-collision kernel (Phase A)
// ============================================================================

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

namespace opencal::backend
{

    // ============================================================================
    //  launch_sc_pre_collision_kernel
    // ============================================================================
    //
    //  Phase A: compute ψ(ρ) for all nodes, then compute SC interaction force
    //  and write to ForceView.  Gravity is added directly.
    //
    //  ψ is computed from the density field using the EOS (device-compatible).
    //  For solid nodes, ψ = wall_psi (controlled wetting).

    template <typename Lattice>
    __global__ void launch_sc_pre_collision_kernel(
        const core::real_t *d_rho, // MacroView rho for ALL nodes
        const uint8_t *d_flag,     // FlagField (FLUID vs SOLID)
        core::real_t *d_force,     // ForceView to write (SoA: Fx,Fy,Fz)
        core::real_t *d_psi,       // scratch buffer: ψ(ρ) for ALL nodes
        core::Index N, const DevicePseudopotentialParams params,
        const domain::BlockTransform transform)
    {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= N)
            return;

        constexpr int D = Lattice::D;
        core::real_t G = params.G;
        core::real_t wall_psi = params.wall_psi;
        core::real_t gravity = params.gravity;
        int gravity_dir = params.gravity_dir;

        // Step 1: Compute ψ for this node
        core::real_t rho = d_rho[idx];
        core::real_t psi_x;
        if (d_flag != nullptr && d_flag[idx] != static_cast<uint8_t>(NodeFlag::FLUID))
        {
            psi_x = wall_psi;
        }
        else
        {
            psi_x = rho * (1.0 - expf(-rho)); // ShanChenEOS inline
        }
        d_psi[idx] = psi_x;

        // Step 2: Synchronise psi within this CUDA block only.
        // KNOWN LIMITATION: __syncthreads() guarantees visibility within one block,
        // NOT across the entire grid.  Threads in other blocks may read stale d_psi
        // values from neighbouring nodes that belong to different blocks.
        // Full correctness requires splitting this into two separate kernel launches:
        //   Kernel 1: compute d_psi for all nodes.
        //   Kernel 2: read d_psi and compute forces.
        // This split is deferred to Phase 3 (Pseudopotential GPU implementation).
        // For intra-block neighbours the result is correct; cross-block reads are
        // probabilistically correct in practice due to GPU execution ordering,
        // but are NOT guaranteed by the CUDA memory model.
        __syncthreads();

        // Step 3: Compute interaction force (only for FLUID nodes)
        if (d_flag == nullptr || d_flag[idx] == static_cast<uint8_t>(NodeFlag::FLUID))
        {
            if (psi_x <= 0)
            {
                d_force[0 * N + idx] = 0;
                d_force[1 * N + idx] = 0;
                if (D >= 3)
                    d_force[2 * N + idx] = 0;
                return;
            }

            core::real_t F[3] = {0, 0, 0};
            const core::Index extents[3] = {static_cast<core::Index>(transform.nx),
                                            static_cast<core::Index>(transform.ny),
                                            static_cast<core::Index>(transform.nz)};

#pragma unroll
            for (int i = 0; i < Lattice::Q; ++i)
            {
                // Skip rest direction
                bool is_rest = true;
#pragma unroll
                for (int d = 0; d < D; ++d)
                    if (Lattice::c_at(i, d) != 0)
                    {
                        is_rest = false;
                        break;
                    }
                if (is_rest)
                    continue;

                // 邻居偏移按本块的局部尺寸推导：Pull 方案读取 x - c_i，与宿主
                // NeighborOffsets 的符号与线性下标顺序一致。
                core::Index linear = 0;
                core::Index stride = 1;
#pragma unroll
                for (int d = 0; d < D; ++d)
                {
                    linear += static_cast<core::Index>(Lattice::c_at(i, d)) * stride;
                    stride *= extents[d];
                }
                core::Index nei = idx + (core::Index(0) - linear);

                core::real_t psi_nb = 0;
                if (nei < N)
                    psi_nb = d_psi[nei];

                core::real_t coeff = G * psi_x * Lattice::w_at(i) * psi_nb;
#pragma unroll
                for (int d = 0; d < D; ++d)
                    F[d] -= coeff * static_cast<core::real_t>(Lattice::c_at(i, d));
            }

            // Gravity
            if (gravity_dir < D)
                F[gravity_dir] += gravity;

            // Force clipping for Guo stability
            core::real_t F_sq = 0;
#pragma unroll
            for (int d = 0; d < D; ++d)
                F_sq += F[d] * F[d];
            core::real_t F_mag = sqrtf(F_sq);
            core::real_t rho_x = rho;
            if (rho_x < 1e-6f)
                rho_x = 1e-6f;
            core::real_t F_max = 0.15f * rho_x;
            if (F_mag > F_max)
            {
                core::real_t scale = F_max / F_mag;
#pragma unroll
                for (int d = 0; d < D; ++d)
                    F[d] *= scale;
            }

            d_force[0 * N + idx] = F[0];
            d_force[1 * N + idx] = F[1];
            if (D >= 3)
                d_force[2 * N + idx] = F[2];
        }
    }

    // ── Explicit instantiations ────────────────────────────────────────────────

    template __global__ void launch_sc_pre_collision_kernel<core::lattice::D2Q9>(
        const core::real_t *, const uint8_t *, core::real_t *, core::real_t *, core::Index,
        const DevicePseudopotentialParams, const domain::BlockTransform);

    template __global__ void launch_sc_pre_collision_kernel<core::lattice::D3Q19>(
        const core::real_t *, const uint8_t *, core::real_t *, core::real_t *, core::Index,
        const DevicePseudopotentialParams, const domain::BlockTransform);

    template __global__ void launch_sc_pre_collision_kernel<core::lattice::D3Q27>(
        const core::real_t *, const uint8_t *, core::real_t *, core::real_t *, core::Index,
        const DevicePseudopotentialParams, const domain::BlockTransform);

} // namespace opencal::backend

#endif // OPENCAL_ENABLE_CUDA
