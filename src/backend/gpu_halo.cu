// ============================================================================
//  gpu_halo.cu — GPU halo pack / unpack kernel implementations
// ============================================================================
//
//  NOTE: This file intentionally lacks host-callable dispatch wrappers.
//  The pack/unpack kernels are launched from GpuHaloExchange (halo_exchange.hpp).
//  cudaGetLastError() checks belong in the caller after <<<>>> launches.

#ifdef OPENCAL_ENABLE_CUDA

#include <OpenCAL/communication/halo_pack.hpp>
#include <OpenCAL/backend/gpu_lattice.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>

namespace opencal::communication {

// ============================================================================
//  launch_pack_halo_kernel
// ============================================================================

template <typename Lattice>
__global__ void launch_pack_halo_kernel(
    const core::Index* d_send_map,
    core::Index         N_face,
    const core::real_t* d_pdfs,
    core::real_t*       d_send_buf,
    core::Index         N_total,
    int                 Q,
    int                 parity)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N_face) return;

    core::Index local_idx = d_send_map[idx];
    // Coalesced read: consecutive threads read from consecutive
    // d_send_map entries → scatter-gather through the SoA layout.
    int base = parity * Q * static_cast<int>(N_total);
    for (int q = 0; q < Q; ++q) {
        d_send_buf[idx * Q + q] = d_pdfs[base + q * static_cast<int>(N_total) + static_cast<int>(local_idx)];
    }
}

// ============================================================================
//  launch_unpack_halo_kernel
// ============================================================================

template <typename Lattice>
__global__ void launch_unpack_halo_kernel(
    const core::Index* d_recv_map,
    core::Index         N_face,
    const core::real_t* d_recv_buf,
    core::real_t*       d_pdfs,
    core::Index         N_total,
    int                 Q,
    int                 parity)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N_face) return;

    core::Index local_idx = d_recv_map[idx];
    int base = parity * Q * static_cast<int>(N_total);
    for (int q = 0; q < Q; ++q) {
        d_pdfs[base + q * static_cast<int>(N_total) + static_cast<int>(local_idx)]
            = d_recv_buf[idx * Q + q];
    }
}

// ── Explicit instantiations ────────────────────────────────────────────────

template __global__ void launch_pack_halo_kernel<core::lattice::D2Q9>(
    const core::Index*, core::Index, const core::real_t*, core::real_t*,
    core::Index, int, int);
template __global__ void launch_unpack_halo_kernel<core::lattice::D2Q9>(
    const core::Index*, core::Index, const core::real_t*, core::real_t*,
    core::Index, int, int);

template __global__ void launch_pack_halo_kernel<core::lattice::D3Q19>(
    const core::Index*, core::Index, const core::real_t*, core::real_t*,
    core::Index, int, int);
template __global__ void launch_unpack_halo_kernel<core::lattice::D3Q19>(
    const core::Index*, core::Index, const core::real_t*, core::real_t*,
    core::Index, int, int);

template __global__ void launch_pack_halo_kernel<core::lattice::D3Q27>(
    const core::Index*, core::Index, const core::real_t*, core::real_t*,
    core::Index, int, int);
template __global__ void launch_unpack_halo_kernel<core::lattice::D3Q27>(
    const core::Index*, core::Index, const core::real_t*, core::real_t*,
    core::Index, int, int);

} // namespace opencal::communication

#endif // OPENCAL_ENABLE_CUDA
