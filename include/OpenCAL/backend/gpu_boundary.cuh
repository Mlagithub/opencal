#pragma once
// ============================================================================
//  gpu_boundary.cuh — GPU boundary condition kernels (host + device header)
// ============================================================================
//
//  Declares GPU-side boundary kernels.  Concrete instantiations live in
//  src/backend/gpu_boundary.cu.

#ifdef OPENCAL_ENABLE_CUDA

#include <OpenCAL/backend/gpu_dynamics.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/core/types.hpp>

#include <cuda_runtime.h>

#include <string>
#include <vector>

namespace opencal::backend
{

    // ============================================================================
    //  GpuWallTopology — 壁面扫部查邻居所需的块拓扑
    // ============================================================================

    /// 与宿主 BlockDomain::per_x/per_y/per_z 同义；壁面节点在周期轴上要回绕，
    /// 非周期轴越界则视为没有流体邻居。nx/ny/nz 是本块（不是全局）网格。
    struct GpuWallTopology
    {
        core::Index nx = 1;
        core::Index ny = 1;
        core::Index nz = 1;
        bool per_x = false;
        bool per_y = false;
        bool per_z = false;
    };

    // ============================================================================
    //  GpuBoundaryInfo — per-zone boundary data for GPU
    // ============================================================================

    struct GpuBoundaryInfo
    {
        std::string kind;                      // "BounceBack", "MovingWall", etc.
        std::vector<core::Index> host_indices; // host copy of boundary node indices
        core::Index *d_indices = nullptr;      // device copy
        core::Index N_indices = 0;
        core::Vector<core::real_t, 3> wall_velocity; // for MovingWall
    };

    // ============================================================================
    //  GPU boundary kernel templates
    // ============================================================================

    template <typename Lattice>
    __global__ void launch_bounce_back_kernel(core::real_t *d_pdfs, const uint8_t *d_flag,
                                              const core::Index *d_wall_nodes, core::Index N_wall,
                                              core::Index N_total, GpuWallTopology topology,
                                              int parity);

    template <typename Lattice>
    __global__ void launch_moving_wall_kernel(
        core::real_t *d_pdfs,
        const core::real_t *d_macro, // for density lookup
        const uint8_t *d_flag, const core::Index *d_wall_nodes, core::Index N_wall,
        core::Index N_total, core::Vector<core::real_t, 3> wall_u, // wall velocity (3 components)
        GpuWallTopology topology, int parity);

    /// Periodic boundary: copies PDFs from source nodes to destination nodes.
    /// d_pair_map is interleaved: [source0, destination0, source1, destination1, ...].
    template <typename Lattice>
    __global__ void launch_periodic_kernel(core::real_t *d_pdfs, const core::Index *d_pair_map,
                                           core::Index N_pairs, core::Index N_total, int parity);

    /// Zero-gradient outlet: every node copies its whole distribution from the
    /// donor one node inside the domain, matching the host implementation.
    template <typename Lattice>
    __global__ void launch_zero_gradient_kernel(core::real_t *d_pdfs, const core::Index *d_nodes,
                                                core::Index N_nodes, core::Index N_total,
                                                const DeviceZeroGradientParams *params, int parity);

} // namespace opencal::backend

#endif // OPENCAL_ENABLE_CUDA
