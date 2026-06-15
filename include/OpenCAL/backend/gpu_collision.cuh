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
#include <OpenCAL/dynamics/relaxation/bgk_relax_op.hpp>
#include <OpenCAL/dynamics/relaxation/trt_relax_op.hpp>
#include <OpenCAL/dynamics/relaxation/mrt_relax_op.hpp>
#include <OpenCAL/dynamics/relaxation/cumulant_relax_op.hpp>
#include <OpenCAL/dynamics/relaxation/regularized_relax_op.hpp>
#include <OpenCAL/dynamics/relaxation/smagorinsky_relax_op.hpp>
#include <OpenCAL/dynamics/relaxation/wale_relax_op.hpp>

namespace opencal::backend {

// ============================================================================
//  Stability guard bit definitions
// ============================================================================

static constexpr uint64_t GPU_ERR_NEGATIVE_DENSITY = 1ULL << 0;
static constexpr uint64_t GPU_ERR_NAN_DENSITY       = 1ULL << 1;
static constexpr uint64_t GPU_ERR_MACH_EXCEEDED     = 1ULL << 2;

// ============================================================================
//  Generic collision kernel (uses shared RelaxOp)
// ============================================================================
//
//  RelaxOp must be default-constructible and provide:
//    __device__ void operator()(f_in, rho, u, d_params, f_out) const

template <typename Lattice, typename RelaxOp>
__global__ void
#ifdef __CUDACC__
__launch_bounds__(256, 2)
#endif
launch_generic_collision_kernel(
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
