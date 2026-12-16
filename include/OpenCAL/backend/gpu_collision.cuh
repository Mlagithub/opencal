#pragma once
// ============================================================================
//  gpu_collision.cuh — GPU collision kernel templates (host + device header)
// ============================================================================
//
//  Phase 1: Device*Relax removed; shared __host__ __device__ relaxation ops
//  from dynamics/relaxation/ are used instead.
//
//  Declares the collision kernel template.  Concrete instantiations live in
//  src/backend/gpu_collision.cu.

#ifdef OPENCAL_ENABLE_CUDA

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/backend/gpu_memory.hpp>
#include <OpenCAL/backend/gpu_dynamics.hpp>

namespace opencal::backend {

// ============================================================================
//  Stability guard bit definitions
// ============================================================================

static constexpr uint64_t GPU_ERR_NEGATIVE_DENSITY = 1ULL << 0;
static constexpr uint64_t GPU_ERR_NAN_DENSITY       = 1ULL << 1;
static constexpr uint64_t GPU_ERR_MACH_EXCEEDED     = 1ULL << 2;

// ============================================================================
//  GpuGatherConfig — how a kernel turns a node into its Q neighbour indices
// ============================================================================
//
//  内侧节点用 __constant__ 里的 gather 偏移（一次加法）；外侧节点贴着数组
//  边界，必须按坐标回绕或在越界方向退化成半程反弹，与宿主
//  gather_then_collapse 的无偏移路径逐行同义。两套语义放在同一个核里，
//  由启动参数选择，避免两份碰撞代码各自演化。

struct GpuGatherConfig {
    enum Mode : int {
        Offsets = 0,        ///< idx + d_gather_offset（要求 Q 个邻居都在数组内）
        BoundsChecked = 1,  ///< 坐标回绕 + 越界方向半程反弹
    };

    core::Index nx = 1;
    core::Index ny = 1;
    core::Index nz = 1;
    int per_x = 0;
    int per_y = 0;
    int per_z = 0;
    int mode = Offsets;
    /// 标志场（设备指针）。BoundsChecked 分支用它识别物理面包络：包络没有
    /// 发送方，读到它等于读到一块无人更新的内存，必须与越界一样走壁面闭合。
    const uint8_t* flags = nullptr;
};

// ============================================================================
//  Composed collision kernel (unified 6-param combinator path)
// ============================================================================
//
//  ComposedCollision must be default-constructible and provide:
//    __device__ void operator()(f_in, rho, u, force, d_params, f_out) const
//    static real_t get_tau(const void* d_params)
//    static real_t get_body_force(const void* d_params)

template <typename Lattice, typename ComposedCollision>
__global__ void
#ifdef __CUDACC__
__launch_bounds__(256, 2)
#endif
launch_composed_collision_kernel(
    core::real_t*       d_pdfs,
    core::real_t*       d_macro,
    const core::real_t* d_force,
    const void*         d_params,
    uint64_t*           d_global_err_mask,
    const core::Index*  d_indices,
    core::Index         N_nodes,
    core::Index         N_stride,
    int                 parity,
    GpuGatherConfig     gather);

// ============================================================================
//  launch_gpu_collision — host-callable kernel dispatch
// ============================================================================

void launch_gpu_collision(
    LatticeTag             lattice_tag,
    const std::string&     collision_type,
    core::real_t*          d_pdfs,
    core::real_t*          d_macro,
    const core::real_t*    d_force,
    const void*            d_params,
    uint64_t*              d_err_mask,
    const core::Index*     d_indices,
    core::Index            N_nodes,
    core::Index            N_stride,
    int                    parity,
    GpuGatherConfig        gather,
    cudaStream_t           stream);

} // namespace opencal::backend

#endif // OPENCAL_ENABLE_CUDA
