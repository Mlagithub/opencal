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
    int                 parity);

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
    cudaStream_t           stream);

} // namespace opencal::backend

#endif // OPENCAL_ENABLE_CUDA
