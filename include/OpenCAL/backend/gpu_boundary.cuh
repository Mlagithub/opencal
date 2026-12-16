#pragma once
// ============================================================================
//  gpu_boundary.cuh — GPU boundary condition kernels (host + device header)
// ============================================================================
//
//  Declares GPU-side boundary kernels.  Concrete instantiations live in
//  src/backend/gpu_boundary.cu.

#ifdef OPENCAL_ENABLE_CUDA

#include <OpenCAL/backend/gpu_dynamics.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <cuda_runtime.h>
#include <vector>
#include <string>

namespace opencal::backend {

// ============================================================================
//  GpuBoundaryInfo — per-zone boundary data for GPU
// ============================================================================

struct GpuBoundaryInfo {
    std::string kind;                             // "BounceBack", "MovingWall", etc.
    std::vector<core::Index> host_indices;       // host copy of boundary node indices
    core::Index* d_indices = nullptr;             // device copy
    core::Index  N_indices = 0;
    core::Vector<core::real_t, 3> wall_velocity; // for MovingWall
};

// ============================================================================
//  GPU boundary kernel templates
// ============================================================================

template <typename Lattice>
__global__ void launch_bounce_back_kernel(
    core::real_t*       d_pdfs,
    const uint8_t*      d_flag,
    const core::Index*  d_wall_nodes,
    core::Index         N_wall,
    core::Index         N_total,
    int                 parity);

template <typename Lattice>
__global__ void launch_moving_wall_kernel(
    core::real_t*       d_pdfs,
    const core::real_t* d_macro,       // for density lookup
    const uint8_t*      d_flag,
    const core::Index*  d_wall_nodes,
    core::Index         N_wall,
    core::Index         N_total,
    core::Vector<core::real_t, 3> wall_u, // wall velocity (3 components)
    int                 parity);

/// Periodic boundary: copies PDFs from src nodes to dst nodes.
/// d_src_dst_map is interleaved: [src0, dst0, src1, dst1, ...].
template <typename Lattice>
__global__ void launch_periodic_kernel(
    core::real_t*       d_pdfs,
    const core::Index*  d_src_dst_map,
    core::Index         N_pairs,
    core::Index         N_total,
    int                 parity);

/// Zero-gradient outlet: every node copies its whole distribution from the
/// donor one node inside the domain, matching the host implementation.
template <typename Lattice>
__global__ void launch_zero_gradient_kernel(
    core::real_t*                     d_pdfs,
    const core::Index*                d_nodes,
    core::Index                       N_nodes,
    core::Index                       N_total,
    const DeviceZeroGradientParams*   params,
    int                               parity);

// ============================================================================
//  launch_gpu_boundary — host-callable dispatch
// ============================================================================

/// Launch GPU boundary kernel for one zone.  Dispatches on
/// (LatticeTag × boundary_kind).
void launch_gpu_boundary(
    LatticeTag             lattice_tag,
    const GpuBoundaryInfo& info,
    core::real_t*          d_pdfs,
    core::real_t*          d_macro,
    const uint8_t*         d_flags,
    core::Index            N_total,
    int                    parity,
    cudaStream_t           stream);

} // namespace opencal::backend

#endif // OPENCAL_ENABLE_CUDA
