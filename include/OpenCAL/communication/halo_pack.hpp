#pragma once
// ============================================================================
//  halo_pack.hpp — GPU halo pack / unpack kernel declarations
// ============================================================================

#ifdef OPENCAL_ENABLE_CUDA

#include <OpenCAL/core/types.hpp>

namespace opencal::communication {

// ============================================================================
//  Pack kernel: gather face nodes' PDF → contiguous send buffer
// ============================================================================
//
//  For each node in send_nodes, copies all Q distribution values for the
//  current parity into d_send_buf.  SoA layout ensures coalesced reads.

template <typename Lattice>
__global__ void launch_pack_halo_kernel(
    const core::Index* d_send_map,   // [N_face] local node indices
    core::Index         N_face,
    const core::real_t* d_pdfs,      // SoA: [2][Q][N_local]
    core::real_t*       d_send_buf,  // contiguous output [N_face * Q]
    core::Index         N_total,
    int                 Q,
    int                 parity);

// ============================================================================
//  Unpack kernel: contiguous recv buffer → scatter to PDF
// ============================================================================

template <typename Lattice>
__global__ void launch_unpack_halo_kernel(
    const core::Index* d_recv_map,   // [N_face] local node indices
    core::Index         N_face,
    const core::real_t* d_recv_buf,  // contiguous input [N_face * Q]
    core::real_t*       d_pdfs,      // SoA: [2][Q][N_local]
    core::Index         N_total,
    int                 Q,
    int                 parity);

} // namespace opencal::communication

#endif // OPENCAL_ENABLE_CUDA
