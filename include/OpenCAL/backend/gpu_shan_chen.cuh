#pragma once
// ============================================================================
//  gpu_shan_chen.cuh — Shan-Chen two-pass GPU pre-collision API
// ============================================================================
//
//  Pass 1 (`launch_sc_compute_psi`) evaluates ψ(ρ) across the block (solid
//  nodes receive `wall_psi`).  Multi-block / MPI pipelines can exchange ψ
//  halos between Pass 1 and Pass 2.
//
//  Pass 2 (`launch_sc_force`) computes the interaction force
//      F(x) = -G · ψ(x) · Σ_q w_q · ψ(x + c_q) · c_q + F_gravity
//  using coordinate-domain neighbor lookup (no flat wrap corruption).

#ifdef OPENCAL_ENABLE_CUDA

#include <OpenCAL/backend/gpu_dynamics.hpp>
#include <OpenCAL/core/enums.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/block_transform.hpp>

#include <cuda_runtime.h>

#include <cstdint>

namespace opencal::backend
{

    /// Supported GPU Shan-Chen EOS descriptors.
    enum class ScEosKind : std::uint8_t
    {
        ShanChen = 0,
        CarnahanStarling = 1,
        VanDerWaals = 2,
        PengRobinson = 3,
    };

    /// Pass 1: evaluate pseudopotential `d_psi` from `d_rho` and `d_flag`.
    template <typename Eos>
    void launch_sc_compute_psi(const core::real_t *d_rho, const std::uint8_t *d_flag,
                               core::real_t *d_psi, core::Index node_count, const Eos &eos,
                               core::real_t G, core::real_t wall_psi, cudaStream_t stream);

    /// Pass 2: compute Shan-Chen interaction force + gravity into `d_force`
    /// (SoA: `d_force[d * node_count + node]`).
    template <typename Lattice>
    void launch_sc_force(const core::real_t *d_rho, const std::uint8_t *d_flag,
                         const core::real_t *d_psi, core::real_t *d_force, core::Index node_count,
                         const DevicePseudopotentialParams &params,
                         const domain::BlockTransform &transform, cudaStream_t stream);

    /// Convenience two-pass launcher (single-block / already-haloed ψ).
    template <typename Lattice, typename Eos>
    void launch_sc_pre_collision(const core::real_t *d_rho, const std::uint8_t *d_flag,
                                 core::real_t *d_force, core::real_t *d_psi, core::Index node_count,
                                 const Eos &eos, const DevicePseudopotentialParams &params,
                                 const domain::BlockTransform &transform, cudaStream_t stream);

    /// Tag-dispatched Pass 1 for host `.cpp` callers without CUDA templates.
    void launch_sc_compute_psi_by_eos(ScEosKind eos_kind, const core::real_t *d_rho,
                                      const std::uint8_t *d_flag, core::real_t *d_psi,
                                      core::Index node_count, core::real_t G,
                                      core::real_t wall_psi, cudaStream_t stream);

    /// Tag-dispatched Pass 2 for host `.cpp` callers without CUDA templates.
    void launch_sc_force_by_tag(LatticeTag lattice_tag, const core::real_t *d_rho,
                                const std::uint8_t *d_flag, const core::real_t *d_psi,
                                core::real_t *d_force, core::Index node_count,
                                const DevicePseudopotentialParams &params,
                                const domain::BlockTransform &transform, cudaStream_t stream);

    /// D2D halo gather/scatter for scalar `d_psi` between two blocks on the same
    /// device: for each `k` in `[0, count)`, executes
    /// `dst_psi[dst_indices[k]] = src_psi[src_indices[k]]`.
    void launch_sc_copy_psi_pairs(core::real_t *dst_psi, const core::real_t *src_psi,
                                  const core::Index *dst_indices, const core::Index *src_indices,
                                  core::Index count, cudaStream_t stream);

} // namespace opencal::backend

#endif // OPENCAL_ENABLE_CUDA
