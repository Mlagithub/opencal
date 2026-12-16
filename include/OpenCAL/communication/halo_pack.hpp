#pragma once
// ============================================================================
//  halo_pack.hpp — GPU halo pack / unpack kernels and their launch wrappers
// ============================================================================
//
//  缓冲区布局与宿主 codec 一致：每个面节点的一段是 SoA（[q][node]），这样
//  同一份 halo 缓冲在两种后端下的含义相同。
//
//  内核模板只在这里声明、在 .cu 里实例化；宿主侧（codec）通过下面的
//  launch_halo_* 入口调用，避免把 CUDA 语法带进宿主 TU。

#ifdef OPENCAL_ENABLE_CUDA

#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/core/types.hpp>

#include <cuda_runtime.h>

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
    core::real_t*       d_send_buf,  // contiguous output [Q][N_face]
    core::Index         N_total,
    int                 Q,
    int                 parity);

// ============================================================================
//  Unpack kernel: contiguous recv buffer → scatter to PDF (+ macro)
// ============================================================================
//
//  宿主 codec 解包后会把面节点的 rho/u 一并更新，设备端必须同样更新：观测与
//  力/通量积分读的是宏观量，只写分布函数会让这些节点停在旧值上。

template <typename Lattice>
__global__ void launch_unpack_halo_kernel(
    const core::Index* d_recv_map,   // [N_face] local node indices
    core::Index         N_face,
    const core::real_t* d_recv_buf,  // contiguous input [Q][N_face]
    core::real_t*       d_pdfs,      // SoA: [2][Q][N_local]
    core::real_t*       d_macro,     // [4][N_total] rho,ux,uy,uz; may be null
    core::Index         N_total,
    int                 Q,
    int                 parity);

// ============================================================================
//  Host-callable launch wrappers
// ============================================================================

/// 是否存在该格子的设备 halo 内核。交换器在装配期据此拒绝无法在设备上交换
/// 的分布，而不是悄悄跳过。
bool has_halo_kernel(LatticeTag tag);

void launch_halo_pack(LatticeTag tag,
                      const core::Index* d_nodes, core::Index n,
                      const core::real_t* d_pdfs, core::real_t* d_send,
                      core::Index n_total, int q, int parity,
                      cudaStream_t stream);

void launch_halo_unpack(LatticeTag tag,
                        const core::Index* d_nodes, core::Index n,
                        const core::real_t* d_recv, core::real_t* d_pdfs,
                        core::real_t* d_macro,
                        core::Index n_total, int q, int parity,
                        cudaStream_t stream);

} // namespace opencal::communication

#endif // OPENCAL_ENABLE_CUDA
