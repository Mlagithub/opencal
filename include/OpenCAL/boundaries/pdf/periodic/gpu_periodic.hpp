#pragma once
// ============================================================================
//  gpu_periodic.hpp — GPU Periodic boundary registration (Phase 2)
// ============================================================================

#ifdef OPENCAL_ENABLE_CUDA

#include <OpenCAL/backend/gpu_boundary_registry.hpp>
#include <OpenCAL/backend/gpu_boundary.cuh>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>

namespace opencal::boundaries::pdf::periodic {

template <typename Lattice>
void launch_gpu_periodic(const backend::GpuBoundaryLaunchArgs& args, cudaStream_t stream) {
    int threads = (Lattice::Q <= 9) ? 128 : 256;
    // d_indices is interleaved [src0, dst0, src1, dst1, ...], so N_pairs = N_indices / 2
    int blocks = (static_cast<int>(args.N_indices / 2) + threads - 1) / threads;
    backend::launch_periodic_kernel<Lattice><<<blocks, threads, 0, stream>>>(
        args.d_pdfs, args.d_indices, args.N_indices / 2,
        args.N_total, args.parity);
}

} // namespace opencal::boundaries::pdf::periodic

// NOLINTBEGIN(cert-err58-cpp)
OPENCAL_REGISTER_GPU_BOUNDARY("Periodic", D2Q9,  per_d2q9,
    opencal::boundaries::pdf::periodic::launch_gpu_periodic<opencal::core::lattice::D2Q9>);
OPENCAL_REGISTER_GPU_BOUNDARY("Periodic", D3Q19, per_d3q19,
    opencal::boundaries::pdf::periodic::launch_gpu_periodic<opencal::core::lattice::D3Q19>);
OPENCAL_REGISTER_GPU_BOUNDARY("Periodic", D3Q27, per_d3q27,
    opencal::boundaries::pdf::periodic::launch_gpu_periodic<opencal::core::lattice::D3Q27>);
// NOLINTEND(cert-err58-cpp)

#endif // OPENCAL_ENABLE_CUDA
