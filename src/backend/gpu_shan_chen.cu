// ============================================================================
//  gpu_shan_chen.cu — Shan-Chen two-pass pre-collision kernels (Phase A)
// ============================================================================
//
//  Split into two launches because __syncthreads() only synchronises one CUDA
//  block: reading neighbour d_psi[nei] from the same kernel is a cross-block
//  data race under the CUDA memory model.  Launching psi evaluation and force
//  evaluation sequentially guarantees grid-wide visibility of d_psi (and lets
//  multi-block / MPI pipelines exchange psi halos between Pass 1 and Pass 2).

#ifdef OPENCAL_ENABLE_CUDA

#include <OpenCAL/backend/gpu_shan_chen.cuh>

#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/core/lattice_index.hpp>
#include <OpenCAL/core/run_status.hpp>
#include <OpenCAL/dynamics/multiphase/shan_chen/eos.hpp>
#include <OpenCAL/io/logger.hpp>

#include <cmath>
#include <stdexcept>
#include <type_traits>

namespace opencal::backend
{

    namespace
    {
        template <typename Eos, typename = void> struct HasTwoArgPsi : std::false_type
        {
        };

        template <typename Eos>
        struct HasTwoArgPsi<Eos, std::void_t<decltype(std::declval<const Eos &>().psi(
                                     std::declval<core::real_t>(), std::declval<core::real_t>()))>>
            : std::true_type
        {
        };

        template <typename Eos>
        __device__ __forceinline__ core::real_t eval_eos_psi(const Eos &eos, core::real_t rho,
                                                             core::real_t G)
        {
            if constexpr (HasTwoArgPsi<Eos>::value)
                return eos.psi(rho, G);
            else
                return eos.psi(rho);
        }

        void check_sc_launch(const char *what)
        {
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess)
                throw DeviceError(std::string("Shan-Chen GPU: ") + what + ": " +
                                  cudaGetErrorName(err) + " — " + cudaGetErrorString(err));
        }
    } // namespace

    // Pass 1: evaluate pseudopotential psi(rho) for every node (solid nodes
    // receive the configured wetting potential wall_psi).
    template <typename Eos>
    __global__ void launch_sc_compute_psi_kernel(const core::real_t *d_rho, const uint8_t *d_flag,
                                                 core::real_t *d_psi, core::Index node_count,
                                                 const Eos eos, core::real_t G,
                                                 core::real_t wall_psi)
    {
        const core::Index node =
            static_cast<core::Index>(blockIdx.x) * static_cast<core::Index>(blockDim.x) +
            static_cast<core::Index>(threadIdx.x);
        if (node >= node_count)
            return;

        if (d_flag != nullptr && d_flag[node] != static_cast<uint8_t>(NodeFlag::FLUID))
            d_psi[node] = wall_psi;
        else
            d_psi[node] = eval_eos_psi(eos, d_rho[node], G);
    }

    // Pass 2: compute Shan-Chen interaction force from the completed d_psi
    // field, add body gravity, and clamp magnitude for Guo forcing stability.
    // Matches CPU ShanChenForceSweep:
    //   F(x) = -G * psi(x) * sum_q w_q * psi(x + c_q) * c_q + F_gravity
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
        const core::Index fstride = params.force_stride > 0 ? params.force_stride : node_count;
        const core::real_t psi_x = d_psi[node];
        if (psi_x <= core::real_t(0))
        {
            d_force[0 * fstride + node] = core::real_t(0);
            d_force[1 * fstride + node] = core::real_t(0);
            if (D >= 3)
                d_force[2 * fstride + node] = core::real_t(0);
            return;
        }

        core::real_t force[3] = {core::real_t(0), core::real_t(0), core::real_t(0)};
        const core::LatticeIndex cell =
            core::lattice_coords_from_flat(node, static_cast<core::Index>(transform.nx),
                                           static_cast<core::Index>(transform.ny));
        const bool wrap_x = transform.wraps_within_block(0);
        const bool wrap_y = transform.wraps_within_block(1);
        const bool wrap_z = transform.wraps_within_block(2);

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

            // Coordinate-domain lookup at (x + c_q) matches CPU
            // GridGeometry::neighbor_index<Lattice>(idx, q) and prevents
            // cross-row wrapping on block boundaries.
            const core::LatticeIndex step{Lattice::c_at(q, 0),
                                          D >= 2 ? Lattice::c_at(q, 1) : 0,
                                          D >= 3 ? Lattice::c_at(q, 2) : 0};
            core::Index neighbor = 0;
            core::real_t psi_neighbor = core::real_t(0);
            if (core::lattice_neighbor_index(cell, step, static_cast<core::Index>(transform.nx),
                                             static_cast<core::Index>(transform.ny),
                                             static_cast<core::Index>(transform.nz), wrap_x, wrap_y,
                                             wrap_z, neighbor) &&
                neighbor < node_count)
            {
                psi_neighbor = d_psi[neighbor];
            }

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

        d_force[0 * fstride + node] = force[0];
        d_force[1 * fstride + node] = force[1];
        if (D >= 3)
            d_force[2 * fstride + node] = force[2];
    }

    // ── Host-callable launchers ────────────────────────────────────────────────

    template <typename Eos>
    void launch_sc_compute_psi(const core::real_t *d_rho, const std::uint8_t *d_flag,
                               core::real_t *d_psi, core::Index node_count, const Eos &eos,
                               core::real_t G, core::real_t wall_psi, cudaStream_t stream)
    {
        if (node_count == 0)
            return;
        constexpr int kThreads = 256;
        const int blocks =
            static_cast<int>((node_count + static_cast<core::Index>(kThreads) - 1) / kThreads);
        launch_sc_compute_psi_kernel<Eos>
            <<<blocks, kThreads, 0, stream>>>(d_rho, d_flag, d_psi, node_count, eos, G, wall_psi);
        check_sc_launch("compute_psi kernel launch failed");
    }

    template <typename Lattice>
    void launch_sc_force(const core::real_t *d_rho, const std::uint8_t *d_flag,
                         const core::real_t *d_psi, core::real_t *d_force, core::Index node_count,
                         const DevicePseudopotentialParams &params,
                         const domain::BlockTransform &transform, cudaStream_t stream)
    {
        if (node_count == 0)
            return;
        constexpr int kThreads = 256;
        const int blocks =
            static_cast<int>((node_count + static_cast<core::Index>(kThreads) - 1) / kThreads);
        launch_sc_force_kernel<Lattice>
            <<<blocks, kThreads, 0, stream>>>(d_rho, d_flag, d_psi, d_force, node_count, params,
                                              transform);
        check_sc_launch("force kernel launch failed");
    }

    template <typename Lattice, typename Eos>
    void launch_sc_pre_collision(const core::real_t *d_rho, const std::uint8_t *d_flag,
                                 core::real_t *d_force, core::real_t *d_psi, core::Index node_count,
                                 const Eos &eos, const DevicePseudopotentialParams &params,
                                 const domain::BlockTransform &transform, cudaStream_t stream)
    {
        launch_sc_compute_psi<Eos>(d_rho, d_flag, d_psi, node_count, eos, params.G, params.wall_psi,
                                   stream);
        launch_sc_force<Lattice>(d_rho, d_flag, d_psi, d_force, node_count, params, transform,
                                 stream);
    }

    void launch_sc_compute_psi_by_eos(ScEosKind eos_kind, const core::real_t *d_rho,
                                      const std::uint8_t *d_flag, core::real_t *d_psi,
                                      core::Index node_count, core::real_t G,
                                      core::real_t wall_psi, cudaStream_t stream)
    {
        switch (eos_kind)
        {
        case ScEosKind::ShanChen:
            launch_sc_compute_psi(d_rho, d_flag, d_psi, node_count,
                                  dynamics::multiphase::ShanChenEOS(1.0), G, wall_psi, stream);
            break;
        case ScEosKind::CarnahanStarling:
            launch_sc_compute_psi(d_rho, d_flag, d_psi, node_count,
                                  dynamics::multiphase::CarnahanStarlingEOS{}, G, wall_psi, stream);
            break;
        case ScEosKind::VanDerWaals:
            launch_sc_compute_psi(d_rho, d_flag, d_psi, node_count,
                                  dynamics::multiphase::VanDerWaalsEOS{}, G, wall_psi, stream);
            break;
        case ScEosKind::PengRobinson:
            launch_sc_compute_psi(d_rho, d_flag, d_psi, node_count,
                                  dynamics::multiphase::PengRobinsonEOS{}, G, wall_psi, stream);
            break;
        default:
            throw std::invalid_argument("launch_sc_compute_psi_by_eos: unsupported EOS kind");
        }
    }

    void launch_sc_force_by_tag(LatticeTag lattice_tag, const core::real_t *d_rho,
                                const std::uint8_t *d_flag, const core::real_t *d_psi,
                                core::real_t *d_force, core::Index node_count,
                                const DevicePseudopotentialParams &params,
                                const domain::BlockTransform &transform, cudaStream_t stream)
    {
        switch (lattice_tag)
        {
        case LatticeTag::D2Q9:
            launch_sc_force<core::lattice::D2Q9>(d_rho, d_flag, d_psi, d_force, node_count, params,
                                                 transform, stream);
            break;
        case LatticeTag::D3Q19:
            launch_sc_force<core::lattice::D3Q19>(d_rho, d_flag, d_psi, d_force, node_count, params,
                                                  transform, stream);
            break;
        case LatticeTag::D3Q27:
            launch_sc_force<core::lattice::D3Q27>(d_rho, d_flag, d_psi, d_force, node_count, params,
                                                  transform, stream);
            break;
        default:
            throw std::invalid_argument("launch_sc_force_by_tag: unsupported lattice");
        }
    }

    // ── Explicit instantiations ────────────────────────────────────────────────

#define OPENCAL_INSTANTIATE_SC_EOS(EOS_TYPE)                                                       \
    template void launch_sc_compute_psi<EOS_TYPE>(const core::real_t *, const std::uint8_t *,      \
                                                  core::real_t *, core::Index, const EOS_TYPE &,   \
                                                  core::real_t, core::real_t, cudaStream_t);       \
    template void launch_sc_pre_collision<core::lattice::D2Q9, EOS_TYPE>(                          \
        const core::real_t *, const std::uint8_t *, core::real_t *, core::real_t *, core::Index,   \
        const EOS_TYPE &, const DevicePseudopotentialParams &, const domain::BlockTransform &,     \
        cudaStream_t);                                                                             \
    template void launch_sc_pre_collision<core::lattice::D3Q19, EOS_TYPE>(                         \
        const core::real_t *, const std::uint8_t *, core::real_t *, core::real_t *, core::Index,   \
        const EOS_TYPE &, const DevicePseudopotentialParams &, const domain::BlockTransform &,     \
        cudaStream_t);                                                                             \
    template void launch_sc_pre_collision<core::lattice::D3Q27, EOS_TYPE>(                         \
        const core::real_t *, const std::uint8_t *, core::real_t *, core::real_t *, core::Index,   \
        const EOS_TYPE &, const DevicePseudopotentialParams &, const domain::BlockTransform &,     \
        cudaStream_t);

    OPENCAL_INSTANTIATE_SC_EOS(dynamics::multiphase::ShanChenEOS)
    OPENCAL_INSTANTIATE_SC_EOS(dynamics::multiphase::CarnahanStarlingEOS)
    OPENCAL_INSTANTIATE_SC_EOS(dynamics::multiphase::VanDerWaalsEOS)
    OPENCAL_INSTANTIATE_SC_EOS(dynamics::multiphase::PengRobinsonEOS)

#undef OPENCAL_INSTANTIATE_SC_EOS

    template void launch_sc_force<core::lattice::D2Q9>(const core::real_t *, const std::uint8_t *,
                                                       const core::real_t *, core::real_t *,
                                                       core::Index,
                                                       const DevicePseudopotentialParams &,
                                                       const domain::BlockTransform &,
                                                       cudaStream_t);
    template void launch_sc_force<core::lattice::D3Q19>(const core::real_t *, const std::uint8_t *,
                                                        const core::real_t *, core::real_t *,
                                                        core::Index,
                                                        const DevicePseudopotentialParams &,
                                                        const domain::BlockTransform &,
                                                        cudaStream_t);
    template void launch_sc_force<core::lattice::D3Q27>(const core::real_t *, const std::uint8_t *,
                                                        const core::real_t *, core::real_t *,
                                                        core::Index,
                                                        const DevicePseudopotentialParams &,
                                                        const domain::BlockTransform &,
                                                        cudaStream_t);

    __global__ void sc_copy_psi_pairs_kernel(core::real_t *dst_psi, const core::real_t *src_psi,
                                             const core::Index *dst_indices,
                                             const core::Index *src_indices, core::Index count)
    {
        const core::Index k =
            static_cast<core::Index>(blockIdx.x) * static_cast<core::Index>(blockDim.x) +
            static_cast<core::Index>(threadIdx.x);
        if (k >= count)
            return;
        dst_psi[dst_indices[k]] = src_psi[src_indices[k]];
    }

    void launch_sc_copy_psi_pairs(core::real_t *dst_psi, const core::real_t *src_psi,
                                  const core::Index *dst_indices, const core::Index *src_indices,
                                  core::Index count, cudaStream_t stream)
    {
        if (count == 0 || dst_psi == nullptr || src_psi == nullptr || dst_indices == nullptr ||
            src_indices == nullptr)
            return;
        constexpr int kThreads = 256;
        const int blocks = static_cast<int>((count + kThreads - 1) / kThreads);
        sc_copy_psi_pairs_kernel<<<blocks, kThreads, 0, stream>>>(dst_psi, src_psi, dst_indices,
                                                                  src_indices, count);
        check_sc_launch("sc_copy_psi_pairs_kernel");
    }

} // namespace opencal::backend

#endif // OPENCAL_ENABLE_CUDA
