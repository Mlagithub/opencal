#pragma once
// ============================================================================
//  gpu_moving_wall.hpp — GPU MovingWall boundary registration (Phase 2)
// ============================================================================

#ifdef OPENCAL_ENABLE_CUDA

#include <OpenCAL/backend/gpu_boundary.cuh>
#include <OpenCAL/backend/gpu_boundary_registry.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>

namespace opencal::boundaries::pdf::wall
{

    /// Launcher that extracts wall velocity from d_params (host pointer) and launches the kernel.
    /// The velocity is stored in HOST memory because the kernel receives wall_u BY VALUE;
    /// the CUDA runtime copies kernel parameters from host to device automatically.
    template <typename Lattice>
    void launch_gpu_moving_wall(const backend::GpuBoundaryLaunchArgs &args, cudaStream_t stream)
    {
        const auto *vel = static_cast<const core::Vector<core::real_t, 3> *>(args.d_params);
        int threads = (Lattice::Q <= 9) ? 128 : 256;
        int blocks = (static_cast<int>(args.N_indices) + threads - 1) / threads;
        // 壁面查邻居必须看到与宿主相同的周期拓扑。
        backend::GpuWallTopology topology{args.nx,    args.ny,    args.nz,
                                          args.per_x, args.per_y, args.per_z};
        backend::launch_moving_wall_kernel<Lattice><<<blocks, threads, 0, stream>>>(
            args.d_pdfs, args.d_macro, args.d_flags, args.d_indices, args.N_indices, args.N_total,
            *vel, topology, args.parity);
    }

} // namespace opencal::boundaries::pdf::wall

// NOLINTBEGIN(cert-err58-cpp)
OPENCAL_REGISTER_GPU_BOUNDARY(
    MovingWall, D2Q9, mw_d2q9,
    opencal::boundaries::pdf::wall::launch_gpu_moving_wall<opencal::core::lattice::D2Q9>);
OPENCAL_REGISTER_GPU_BOUNDARY(
    MovingWall, D3Q19, mw_d3q19,
    opencal::boundaries::pdf::wall::launch_gpu_moving_wall<opencal::core::lattice::D3Q19>);
OPENCAL_REGISTER_GPU_BOUNDARY(
    MovingWall, D3Q27, mw_d3q27,
    opencal::boundaries::pdf::wall::launch_gpu_moving_wall<opencal::core::lattice::D3Q27>);
// NOLINTEND(cert-err58-cpp)

#endif // OPENCAL_ENABLE_CUDA
