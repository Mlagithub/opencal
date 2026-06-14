#pragma once
// ============================================================================
//  gpu_collision.cuh — GPU collision kernel templates (host + device header)
// ============================================================================
//
//  Declares the collision kernel templates.  Concrete instantiations live in
//  src/backend/gpu_collision.cu and gpu_collision_inst.cu.

#ifdef OPENCAL_ENABLE_CUDA

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/backend/gpu_memory.hpp>
#include <OpenCAL/backend/gpu_dynamics.hpp>

namespace opencal::backend {

// ============================================================================
//  Stability guard bit definitions (mirror relaxation_kernel.hpp)
// ============================================================================

static constexpr uint64_t GPU_ERR_NEGATIVE_DENSITY = 1ULL << 0;
static constexpr uint64_t GPU_ERR_NAN_DENSITY       = 1ULL << 1;
static constexpr uint64_t GPU_ERR_MACH_EXCEEDED     = 1ULL << 2;

// ============================================================================
//  Generic collision kernel (BGK / TRT / MRT / Cumulant / Regularized)
// ============================================================================
//
//  RelaxOp must provide:
//    __device__ void relax(f_in, rho, u, d_params, f_out) const

/// GPU_THREADS_PER_BLOCK: 128 for D2Q9 (low reg pressure), 256 for 3D lattices.
/// Set at compile time; the kernel launch in gpu_collision.cu uses the same value.
template <typename Lattice, typename RelaxOp>
__global__ void
#ifdef __CUDACC__
__launch_bounds__(256, 2)  // max 256 threads, min 2 blocks per SM
#endif
launch_generic_collision_kernel(
    core::real_t*       d_pdfs,
    core::real_t*       d_macro,
    const core::real_t* d_force,
    const void*         d_params,
    uint64_t*           d_global_err_mask,
    const core::Index*  d_indices,     // inner-node global indices
    core::Index         N_nodes,       // number of inner nodes to process
    core::Index         N_stride,      // total nodes per component (array stride)
    int                 parity);

// ============================================================================
//  Relax functors (device) — one per collision model
// ============================================================================

template <typename Lattice>
struct DeviceBgkRelax {
    __device__ void operator()(
        const core::real_t* f_in, core::real_t rho,
        const core::Vector<core::real_t, Lattice::D>& u,
        const void* d_params, core::real_t* f_out) const;
};

template <typename Lattice>
struct DeviceTrtRelax {
    __device__ void operator()(
        const core::real_t* f_in, core::real_t rho,
        const core::Vector<core::real_t, Lattice::D>& u,
        const void* d_params, core::real_t* f_out) const;
};

template <typename Lattice>
struct DeviceMrtRelax {
    __device__ void operator()(
        const core::real_t* f_in, core::real_t rho,
        const core::Vector<core::real_t, Lattice::D>& u,
        const void* d_params, core::real_t* f_out) const;
};

template <typename Lattice>
struct DeviceCumulantRelax {
    __device__ void operator()(
        const core::real_t* f_in, core::real_t rho,
        const core::Vector<core::real_t, Lattice::D>& u,
        const void* d_params, core::real_t* f_out) const;
};

template <typename Lattice>
struct DeviceRegularizedRelax {
    __device__ void operator()(
        const core::real_t* f_in, core::real_t rho,
        const core::Vector<core::real_t, Lattice::D>& u,
        const void* d_params, core::real_t* f_out) const;
};

// ============================================================================
//  compute_feq_lattice — device-compatible equilibrium helper
// ============================================================================

template <typename Lattice>
__device__ core::real_t compute_feq_lattice(
    int i, core::real_t rho, const core::Vector<core::real_t, Lattice::D>& u);

// ============================================================================
//  launch_gpu_collision — host-callable kernel dispatch
// ============================================================================
//  Runtime dispatch over (LatticeTag × collision_type).  The <<<>>>
//  syntax lives in gpu_collision.cu; this declaration is safe for host code.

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
