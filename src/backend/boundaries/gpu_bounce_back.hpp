#pragma once
// ============================================================================
//  gpu_bounce_back.hpp — GPU BounceBack boundary registration (Phase 2)
// ============================================================================

#ifdef OPENCAL_ENABLE_CUDA

#include <OpenCAL/backend/gpu_boundary.cuh>
#include <OpenCAL/backend/gpu_boundary_registry.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>

namespace opencal::boundaries::pdf::wall
{

    template <typename Lattice>
    void launch_gpu_bounce_back(const backend::GpuBoundaryLaunchArgs &args, cudaStream_t stream)
    {
        int threads = (Lattice::Q <= 9) ? 128 : 256;
        int blocks = (static_cast<int>(args.N_indices) + threads - 1) / threads;
        // 壁面查邻居必须看到与宿主相同的周期拓扑。
        backend::GpuWallTopology topology{args.nx,    args.ny,    args.nz,
                                          args.per_x, args.per_y, args.per_z};
        backend::launch_bounce_back_kernel<Lattice>
            <<<blocks, threads, 0, stream>>>(args.d_pdfs, args.d_flags, args.d_indices,
                                             args.N_indices, args.N_total, topology, args.parity);
    }

} // namespace opencal::boundaries::pdf::wall

// NOLINTBEGIN(cert-err58-cpp)
OPENCAL_REGISTER_GPU_BOUNDARY(
    BounceBack, D2Q9, bb_d2q9,
    opencal::boundaries::pdf::wall::launch_gpu_bounce_back<opencal::core::lattice::D2Q9>);
OPENCAL_REGISTER_GPU_BOUNDARY(
    BounceBack, D3Q19, bb_d3q19,
    opencal::boundaries::pdf::wall::launch_gpu_bounce_back<opencal::core::lattice::D3Q19>);
OPENCAL_REGISTER_GPU_BOUNDARY(
    BounceBack, D3Q27, bb_d3q27,
    opencal::boundaries::pdf::wall::launch_gpu_bounce_back<opencal::core::lattice::D3Q27>);
// NOLINTEND(cert-err58-cpp)

#endif // OPENCAL_ENABLE_CUDA
