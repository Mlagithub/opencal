#pragma once
// ============================================================================
//  gpu_ibm.cuh — GPU Multi-Direct Forcing IBM & Moving IBB refill kernels
// ============================================================================

#ifdef OPENCAL_ENABLE_CUDA

#include <OpenCAL/core/enums.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/core/types.hpp>

#include <cuda_runtime.h>

#include <cstdint>

namespace opencal::backend
{

    /// Device-side Lagrangian marker POD (matches dynamics::ibm::LagrangianMarker).
    struct DeviceIbmMarker
    {
        core::real_t pos[3];
        core::real_t target_vel[3];
        core::real_t force[3];
        core::real_t volume_weight;
    };

    /// Run `iterations` passes of Roma 3-point Multi-Direct Forcing IBM on GPU.
    /// Reads/updates `d_macro` (SoA: `[rho, ux, uy, uz]` with stride `N_stride`)
    /// and accumulates into `d_force` (SoA: `[fx, fy, fz]` with stride `N_stride`).
    void launch_gpu_ibm_multi_direct_forcing(DeviceIbmMarker *d_markers, core::Index num_markers,
                                             int dimension, core::Index nx, core::Index ny,
                                             core::Index nz, core::Index N_stride,
                                             core::real_t *d_macro, core::real_t *d_force,
                                             core::real_t dt, int iterations,
                                             cudaStream_t stream);

    /// Moving IBB fresh-fluid-node refill kernel: reconstructs `d_pdfs` and
    /// `d_macro` at each `solid_to_fluid` node index in `d_fresh_nodes` from
    /// equilibrium plus average neighbor non-equilibrium parts.
    void launch_gpu_fresh_node_refill(LatticeTag lattice_tag, const core::Index *d_fresh_nodes,
                                      core::Index num_fresh, const std::uint8_t *d_flags,
                                      core::real_t *d_pdfs, core::real_t *d_macro, core::Index nx,
                                      core::Index ny, core::Index nz, core::Index N_stride,
                                      bool per_x, bool per_y, bool per_z, int parity,
                                      cudaStream_t stream);

} // namespace opencal::backend

#endif // OPENCAL_ENABLE_CUDA
