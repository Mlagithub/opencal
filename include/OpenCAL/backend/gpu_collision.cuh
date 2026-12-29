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
    //  Composed collision kernel (unified 6-param combinator path)
    // ============================================================================
    //
    //  The single-buffer distribution stores every direction in its parity slot;
    //  the in-place streaming pass has already moved the streamed values into the
    //  next-parity slots of each node, so the kernel reads and writes only the
    //  node's own slots and needs no neighbour geometry.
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
                                             core::Index N_stride, int parity);

    // ============================================================================
    //  GpuStreamConfig — geometry needed by the in-place streaming pass
    // ============================================================================

    struct GpuStreamConfig
    {
        domain::BlockTransform transform{};
        const uint8_t *flags = nullptr;
        const uint8_t *inner_mask = nullptr;
    };

    // ============================================================================
    //  launch_gpu_collision — host-callable kernel dispatch
    // ============================================================================

    void launch_gpu_collision(LatticeTag lattice_tag, const std::string &collision_type,
                              core::real_t *d_pdfs, core::real_t *d_macro,
                              const core::real_t *d_force, const void *d_params,
                              uint64_t *d_err_mask, const core::Index *d_indices,
                              core::Index N_nodes, core::Index N_stride, int parity,
                              cudaStream_t stream);

    /// In-place AA-pattern streaming pass for the single-buffer distribution.
    /// `stream_phase` selects the edges: 0 = inner-inner edges (overlaps the halo
    /// wait), 1 = all remaining edges (runs after the boundary stage).
    void launch_gpu_stream(LatticeTag lattice_tag, core::real_t *d_pdfs, core::Index N_total,
                           const GpuStreamConfig &config, int parity, int stream_phase,
                           cudaStream_t stream);

} // namespace opencal::backend

#endif // OPENCAL_ENABLE_CUDA
