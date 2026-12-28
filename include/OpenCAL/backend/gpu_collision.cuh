#pragma once
// ============================================================================
//  gpu_collision.cuh — GPU collision kernel templates (host + device header)
// ============================================================================
//
//  使用 dynamics/relaxation/ 中共享的 __host__ __device__ 松弛操作，不再维护
//  独立的设备端 Relax 实现。
//
//  Declares the collision kernel template.  Concrete instantiations live in
//  src/backend/gpu_collision.cu.

#ifdef OPENCAL_ENABLE_CUDA

#include <OpenCAL/backend/gpu_dynamics.hpp>
#include <OpenCAL/backend/gpu_memory.hpp>
#include <OpenCAL/core/enums.hpp>
#include <OpenCAL/core/lattice_slot.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/block_transform.hpp>

namespace opencal::backend
{

    // ============================================================================
    //  Stability guard bit definitions
    // ============================================================================

    static constexpr uint64_t GPU_ERR_NEGATIVE_DENSITY = 1ULL << 0;
    static constexpr uint64_t GPU_ERR_NAN_DENSITY = 1ULL << 1;
    static constexpr uint64_t GPU_ERR_MACH_EXCEEDED = 1ULL << 2;

    // ============================================================================
    //  GpuGatherConfig — how a kernel turns a node into its Q neighbour indices
    // ============================================================================
    //
    //  每个块把自己的几何变换作为值参数传进内核，邻居偏移由该块的局部尺寸推导，
    //  因此同一进程里的不同尺寸块各自使用自己的变换，不依赖进程级共享表。
    //  内侧节点按块内偏移做一次加法；外侧节点贴着数组边界，必须按坐标回绕或在
    //  越界方向退化成半程反弹，与宿主 gather_then_collapse 的无偏移路径逐行同义。
    //  两套语义放在同一个核里，由启动参数选择，避免两份碰撞代码各自演化。

    struct GpuGatherConfig
    {
        enum Mode : int
        {
            Offsets = 0,       ///< 按块内偏移取邻居（要求 Q 个邻居都在本块数组内）
            BoundsChecked = 1, ///< 坐标回绕 + 越界方向半程反弹
        };

        domain::BlockTransform transform{};
        int mode = Offsets;
        /// 标志场（设备指针）。BoundsChecked 分支用它识别物理面包络：包络没有
        /// 发送方，读到它等于读到一块无人更新的内存，必须与越界一样走壁面闭合。
        const uint8_t *flags = nullptr;
        /// Fused pull mode: read the pre-step parity slots of the source neighbours
        /// directly instead of consuming streamed next-parity slots.  Removes the
        /// separate in-place streaming pass from the GPU step.
        bool fused_stream = false;
        /// Output buffer for the fused mode.  Null keeps the legacy in-place write;
        /// the ping-pong path points it at the other device buffer so reads of the
        /// pre-step slots cannot race with writes of the next-parity slots.
        core::real_t *d_pdfs_out = nullptr;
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
            launch_composed_collision_kernel(core::real_t *d_pdfs, core::real_t *d_macro,
                                             const core::real_t *d_force, const void *d_params,
                                             uint64_t *d_global_err_mask,
                                             const core::Index *d_indices, core::Index N_nodes,
                                             core::Index N_stride, int parity,
                                             GpuGatherConfig gather);

    // ============================================================================
    //  GpuStreamConfig — geometry needed by the in-place streaming pass
    // ============================================================================

    struct GpuStreamConfig
    {
        domain::BlockTransform transform{};
        const uint8_t *flags = nullptr;
        const uint8_t *inner_mask = nullptr;
    };

    /// Move one phase of a distribution from the current parity layout to the
    /// streamed next parity layout in place. Must run on the compute stream before
    /// the collision kernel that consumes that phase.
    void launch_gpu_pdf_stream(LatticeTag tag, core::real_t *d_pdfs, core::Index N_total,
                               GpuStreamConfig config, int parity, PdfStreamPhase phase,
                               cudaStream_t stream);

    // ============================================================================
    //  launch_gpu_collision — host-callable kernel dispatch
    // ============================================================================

    void launch_gpu_collision(LatticeTag lattice_tag, const std::string &collision_type,
                              core::real_t *d_pdfs, core::real_t *d_macro,
                              const core::real_t *d_force, const void *d_params,
                              uint64_t *d_err_mask, const core::Index *d_indices,
                              core::Index N_nodes, core::Index N_stride, int parity,
                              GpuGatherConfig gather, cudaStream_t stream);

} // namespace opencal::backend

#endif // OPENCAL_ENABLE_CUDA
