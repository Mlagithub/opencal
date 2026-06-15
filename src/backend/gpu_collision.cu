// ============================================================================
//  gpu_collision.cu — Generic collision kernel + GPU dispatch
// ============================================================================
//  Phase 1: Uses shared __host__ __device__ RelaxOp functors from
//  dynamics/relaxation/ and Lattice::c_at/w_at/opp_at (device-compatible).

#include <OpenCAL/backend/gpu_collision.cuh>

#ifdef OPENCAL_ENABLE_CUDA

#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/core/constants.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/dynamics/relaxation/smagorinsky_relax_op.hpp>
#include <OpenCAL/dynamics/relaxation/wale_relax_op.hpp>

namespace opencal::backend {

using namespace opencal::dynamics::relaxation;

// ============================================================================
//  CollisionParamExtractor — compile-time traits for model parameters
// ============================================================================

template <typename RelaxOp, typename Lattice>
struct CollisionParamExtractor {
    __device__ static inline core::real_t get_tau(const void* d_params) {
        const auto* p = static_cast<const DeviceBgkParams*>(d_params);
        return p->tau;
    }
    __device__ static inline core::Vector<core::real_t, 3> get_body_force(const void* d_params) {
        const auto* p = static_cast<const DeviceBgkParams*>(d_params);
        return p->body_force;
    }
};

template <typename Lattice>
struct CollisionParamExtractor<SmagorinskyRelaxOp<Lattice>, Lattice> {
    __device__ static inline core::real_t get_tau(const void* d_params) {
        const auto* p = static_cast<const DeviceSmagorinskyParams*>(d_params);
        return p->base_tau;
    }
    __device__ static inline core::Vector<core::real_t, 3> get_body_force(const void* /*d_params*/) {
        return core::Vector<core::real_t, 3>{};
    }
};

template <typename Lattice>
struct CollisionParamExtractor<TrtRelaxOp<Lattice>, Lattice> {
    __device__ static inline core::real_t get_tau(const void* d_params) {
        const auto* p = static_cast<const DeviceTrtParams*>(d_params);
        return core::real_t(1.0) / p->omega_plus;
    }
    __device__ static inline core::Vector<core::real_t, 3> get_body_force(const void* /*d_params*/) {
        return core::Vector<core::real_t, 3>{};
    }
};

template <typename Lattice>
struct CollisionParamExtractor<MrtRelaxOp<Lattice>, Lattice> {
    __device__ static inline core::real_t get_tau(const void* d_params) {
        const auto* p = static_cast<const DeviceMrtParams*>(d_params);
        return core::real_t(1.0) / p->s[7];
    }
    __device__ static inline core::Vector<core::real_t, 3> get_body_force(const void* /*d_params*/) {
        return core::Vector<core::real_t, 3>{};
    }
};

template <typename Lattice>
struct CollisionParamExtractor<CumulantRelaxOp<Lattice>, Lattice> {
    __device__ static inline core::real_t get_tau(const void* d_params) {
        const auto* p = static_cast<const DeviceCumulantParams*>(d_params);
        return core::real_t(1.0) / p->omega_nu;
    }
    __device__ static inline core::Vector<core::real_t, 3> get_body_force(const void* /*d_params*/) {
        return core::Vector<core::real_t, 3>{};
    }
};

template <typename Lattice>
struct CollisionParamExtractor<RegularizedRelaxOp<Lattice>, Lattice> {
    __device__ static inline core::real_t get_tau(const void* d_params) {
        const auto* p = static_cast<const DeviceRegularizedParams*>(d_params);
        return core::real_t(1.0) / p->omega;
    }
    __device__ static inline core::Vector<core::real_t, 3> get_body_force(const void* /*d_params*/) {
        return core::Vector<core::real_t, 3>{};
    }
};

template <typename Lattice>
struct CollisionParamExtractor<WaleRelaxOp<Lattice>, Lattice> {
    __device__ static inline core::real_t get_tau(const void* d_params) {
        const auto* p = static_cast<const DeviceWaleParams*>(d_params);
        return p->base_tau;
    }
    __device__ static inline core::Vector<core::real_t, 3> get_body_force(const void* /*d_params*/) {
        return core::Vector<core::real_t, 3>{};
    }
};

// ============================================================================
//  launch_generic_collision_kernel
// ============================================================================

template <typename Lattice, typename RelaxOp>
__global__ void launch_generic_collision_kernel(
    core::real_t*       d_pdfs,
    core::real_t*       d_macro,
    const core::real_t* d_force,
    const void*         d_params,
    uint64_t*           d_global_err_mask,
    const core::Index*  d_indices,
    core::Index         N_nodes,
    core::Index         N_stride,
    int                 parity)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N_nodes) return;

    core::Index idx = d_indices[tid];
    constexpr int Q = Lattice::Q;
    constexpr int D = Lattice::D;
    int next_parity = 1 - parity;

    // ── GATHER ──
    core::real_t f_in[Q];
    #pragma unroll
    for (int i = 0; i < Q; ++i) {
        core::Index nei = idx + d_gather_offset<Lattice>(i);
        f_in[i] = d_pdfs[parity * Q * N_stride + i * N_stride + nei];
    }

    // ── Macroscopic ──
    core::real_t rho = 0;
    core::Vector<core::real_t, D> u{};
    #pragma unroll
    for (int i = 0; i < Q; ++i) {
        core::real_t fi = f_in[i];
        rho += fi;
        #pragma unroll
        for (int d = 0; d < D; ++d)
            u[d] += fi * static_cast<core::real_t>(Lattice::c_at(i, d));
    }
    #pragma unroll
    for (int d = 0; d < D; ++d)
        u[d] /= rho;

    // ── Stability guard ──
    uint64_t err = 0;
    err |= (rho <= 0) ? GPU_ERR_NEGATIVE_DENSITY : 0;
    err |= isnan(rho) ? GPU_ERR_NAN_DENSITY : 0;
    err |= (u.norm_sq() >= Lattice::cs_sq) ? GPU_ERR_MACH_EXCEEDED : 0;

    uint32_t err_lo = static_cast<uint32_t>(err & 0xFFFFFFFFULL);
    uint32_t err_hi = static_cast<uint32_t>(err >> 32);

    unsigned active_mask = __activemask();
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        err_lo |= __shfl_down_sync(active_mask, err_lo, offset);
        err_hi |= __shfl_down_sync(active_mask, err_hi, offset);
    }
    if ((threadIdx.x & 31) == 0) {
        uint64_t warp_err = (static_cast<uint64_t>(err_hi) << 32) | err_lo;
        atomicOr(d_global_err_mask, warp_err);
    }

    // ── Guo force shift ──
    core::real_t tau = CollisionParamExtractor<RelaxOp, Lattice>::get_tau(d_params);
    core::Vector<core::real_t, 3> bf = CollisionParamExtractor<RelaxOp, Lattice>::get_body_force(d_params);
    core::real_t u_eff[3] = {0, 0, 0};
    #pragma unroll
    for (int d = 0; d < D; ++d) {
        core::real_t Fd = (d_force != nullptr) ? d_force[d * N_stride + idx] : bf[d];
        u_eff[d] = u[d] + tau * Fd / rho;
    }

    // ── Write MacroView ──
    d_macro[0 * N_stride + idx] = rho;
    #pragma unroll
    for (int d = 0; d < D; ++d)
        d_macro[(1 + d) * N_stride + idx] = u_eff[d];

    // ── Collision (shared RelaxOp) ──
    RelaxOp relax_op;
    core::real_t f_out[Q];
    relax_op(f_in, rho, u_eff, d_params, f_out);

    // ── SCATTER ──
    #pragma unroll
    for (int i = 0; i < Q; ++i) {
        d_pdfs[next_parity * Q * N_stride + i * N_stride + idx] = f_out[i];
    }
}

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
    cudaStream_t           stream)
{
    int threads = 256;
    int blocks = (static_cast<int>(N_nodes) + threads - 1) / threads;

#define LAUNCH(LAT, RELAX) \
    launch_generic_collision_kernel<core::lattice::LAT, RELAX<core::lattice::LAT>> \
        <<<blocks, threads, 0, stream>>>( \
            d_pdfs, d_macro, d_force, d_params, d_err_mask, \
            d_indices, N_nodes, N_stride, parity)

    if (collision_type == "BGK") {
        switch (lattice_tag) {
            case LatticeTag::D2Q9:  LAUNCH(D2Q9,  BgkRelaxOp); break;
            case LatticeTag::D3Q19: LAUNCH(D3Q19, BgkRelaxOp); break;
            case LatticeTag::D3Q27: LAUNCH(D3Q27, BgkRelaxOp); break;
            default: OPENCAL_ERROR("launch_gpu_collision: unsupported lattice for BGK"); break;
        }
    } else if (collision_type == "TRT") {
        switch (lattice_tag) {
            case LatticeTag::D2Q9:  LAUNCH(D2Q9,  TrtRelaxOp); break;
            case LatticeTag::D3Q19: LAUNCH(D3Q19, TrtRelaxOp); break;
            case LatticeTag::D3Q27: LAUNCH(D3Q27, TrtRelaxOp); break;
            default: OPENCAL_ERROR("launch_gpu_collision: unsupported lattice for TRT"); break;
        }
    } else if (collision_type == "MRT") {
        switch (lattice_tag) {
            case LatticeTag::D2Q9:  LAUNCH(D2Q9,  MrtRelaxOp); break;
            case LatticeTag::D3Q19: LAUNCH(D3Q19, MrtRelaxOp); break;
            case LatticeTag::D3Q27: LAUNCH(D3Q27, MrtRelaxOp); break;
            default: OPENCAL_ERROR("launch_gpu_collision: unsupported lattice for MRT"); break;
        }
    } else if (collision_type == "Cumulant") {
        switch (lattice_tag) {
            case LatticeTag::D2Q9:  LAUNCH(D2Q9,  CumulantRelaxOp); break;
            case LatticeTag::D3Q19: LAUNCH(D3Q19, CumulantRelaxOp); break;
            case LatticeTag::D3Q27: LAUNCH(D3Q27, CumulantRelaxOp); break;
            default: OPENCAL_ERROR("launch_gpu_collision: unsupported lattice for Cumulant"); break;
        }
    } else if (collision_type == "Regularized") {
        switch (lattice_tag) {
            case LatticeTag::D2Q9:  LAUNCH(D2Q9,  RegularizedRelaxOp); break;
            case LatticeTag::D3Q19: LAUNCH(D3Q19, RegularizedRelaxOp); break;
            case LatticeTag::D3Q27: LAUNCH(D3Q27, RegularizedRelaxOp); break;
            default: OPENCAL_ERROR("launch_gpu_collision: unsupported lattice for Regularized"); break;
        }
    } else if (collision_type == "Smagorinsky") {
        switch (lattice_tag) {
            case LatticeTag::D2Q9:  LAUNCH(D2Q9,  SmagorinskyRelaxOp); break;
            case LatticeTag::D3Q19: LAUNCH(D3Q19, SmagorinskyRelaxOp); break;
            case LatticeTag::D3Q27: LAUNCH(D3Q27, SmagorinskyRelaxOp); break;
            default: OPENCAL_ERROR("launch_gpu_collision: unsupported lattice for Smagorinsky"); break;
        }
    } else if (collision_type == "Wale") {
        switch (lattice_tag) {
            case LatticeTag::D2Q9:  LAUNCH(D2Q9,  WaleRelaxOp); break;
            case LatticeTag::D3Q19: LAUNCH(D3Q19, WaleRelaxOp); break;
            case LatticeTag::D3Q27: LAUNCH(D3Q27, WaleRelaxOp); break;
            default: OPENCAL_ERROR("launch_gpu_collision: unsupported lattice for Wale"); break;
        }
    } else {
        OPENCAL_INFO("launch_gpu_collision: '", collision_type,
                     "' not directly supported on GPU, falling back to BGK kernel");
        switch (lattice_tag) {
            case LatticeTag::D2Q9:  LAUNCH(D2Q9,  BgkRelaxOp); break;
            case LatticeTag::D3Q19: LAUNCH(D3Q19, BgkRelaxOp); break;
            case LatticeTag::D3Q27: LAUNCH(D3Q27, BgkRelaxOp); break;
            default: OPENCAL_ERROR("launch_gpu_collision: unsupported lattice for fallback"); break;
        }
    }

#undef LAUNCH

    cudaError_t launch_err = cudaGetLastError();
    if (launch_err != cudaSuccess) {
        OPENCAL_ERROR("launch_gpu_collision: kernel launch failed: ", cudaGetErrorString(launch_err));
    }
}

// ============================================================================
//  Explicit template instantiations
// ============================================================================

// BGK
template __global__ void launch_generic_collision_kernel<
    core::lattice::D2Q9, BgkRelaxOp<core::lattice::D2Q9>>(
    core::real_t*, core::real_t*, const core::real_t*,
    const void*, uint64_t*, const core::Index*, core::Index, core::Index, int);
template __global__ void launch_generic_collision_kernel<
    core::lattice::D3Q19, BgkRelaxOp<core::lattice::D3Q19>>(
    core::real_t*, core::real_t*, const core::real_t*,
    const void*, uint64_t*, const core::Index*, core::Index, core::Index, int);
template __global__ void launch_generic_collision_kernel<
    core::lattice::D3Q27, BgkRelaxOp<core::lattice::D3Q27>>(
    core::real_t*, core::real_t*, const core::real_t*,
    const void*, uint64_t*, const core::Index*, core::Index, core::Index, int);

// TRT
template __global__ void launch_generic_collision_kernel<
    core::lattice::D2Q9, TrtRelaxOp<core::lattice::D2Q9>>(
    core::real_t*, core::real_t*, const core::real_t*,
    const void*, uint64_t*, const core::Index*, core::Index, core::Index, int);
template __global__ void launch_generic_collision_kernel<
    core::lattice::D3Q19, TrtRelaxOp<core::lattice::D3Q19>>(
    core::real_t*, core::real_t*, const core::real_t*,
    const void*, uint64_t*, const core::Index*, core::Index, core::Index, int);
template __global__ void launch_generic_collision_kernel<
    core::lattice::D3Q27, TrtRelaxOp<core::lattice::D3Q27>>(
    core::real_t*, core::real_t*, const core::real_t*,
    const void*, uint64_t*, const core::Index*, core::Index, core::Index, int);

// MRT
template __global__ void launch_generic_collision_kernel<
    core::lattice::D2Q9, MrtRelaxOp<core::lattice::D2Q9>>(
    core::real_t*, core::real_t*, const core::real_t*,
    const void*, uint64_t*, const core::Index*, core::Index, core::Index, int);
template __global__ void launch_generic_collision_kernel<
    core::lattice::D3Q19, MrtRelaxOp<core::lattice::D3Q19>>(
    core::real_t*, core::real_t*, const core::real_t*,
    const void*, uint64_t*, const core::Index*, core::Index, core::Index, int);
template __global__ void launch_generic_collision_kernel<
    core::lattice::D3Q27, MrtRelaxOp<core::lattice::D3Q27>>(
    core::real_t*, core::real_t*, const core::real_t*,
    const void*, uint64_t*, const core::Index*, core::Index, core::Index, int);

// Cumulant
template __global__ void launch_generic_collision_kernel<
    core::lattice::D2Q9, CumulantRelaxOp<core::lattice::D2Q9>>(
    core::real_t*, core::real_t*, const core::real_t*,
    const void*, uint64_t*, const core::Index*, core::Index, core::Index, int);
template __global__ void launch_generic_collision_kernel<
    core::lattice::D3Q19, CumulantRelaxOp<core::lattice::D3Q19>>(
    core::real_t*, core::real_t*, const core::real_t*,
    const void*, uint64_t*, const core::Index*, core::Index, core::Index, int);
template __global__ void launch_generic_collision_kernel<
    core::lattice::D3Q27, CumulantRelaxOp<core::lattice::D3Q27>>(
    core::real_t*, core::real_t*, const core::real_t*,
    const void*, uint64_t*, const core::Index*, core::Index, core::Index, int);

// Regularized
template __global__ void launch_generic_collision_kernel<
    core::lattice::D2Q9, RegularizedRelaxOp<core::lattice::D2Q9>>(
    core::real_t*, core::real_t*, const core::real_t*,
    const void*, uint64_t*, const core::Index*, core::Index, core::Index, int);
template __global__ void launch_generic_collision_kernel<
    core::lattice::D3Q19, RegularizedRelaxOp<core::lattice::D3Q19>>(
    core::real_t*, core::real_t*, const core::real_t*,
    const void*, uint64_t*, const core::Index*, core::Index, core::Index, int);
template __global__ void launch_generic_collision_kernel<
    core::lattice::D3Q27, RegularizedRelaxOp<core::lattice::D3Q27>>(
    core::real_t*, core::real_t*, const core::real_t*,
    const void*, uint64_t*, const core::Index*, core::Index, core::Index, int);

// Smagorinsky SGS
template __global__ void launch_generic_collision_kernel<
    core::lattice::D2Q9, SmagorinskyRelaxOp<core::lattice::D2Q9>>(
    core::real_t*, core::real_t*, const core::real_t*,
    const void*, uint64_t*, const core::Index*, core::Index, core::Index, int);
template __global__ void launch_generic_collision_kernel<
    core::lattice::D3Q19, SmagorinskyRelaxOp<core::lattice::D3Q19>>(
    core::real_t*, core::real_t*, const core::real_t*,
    const void*, uint64_t*, const core::Index*, core::Index, core::Index, int);
template __global__ void launch_generic_collision_kernel<
    core::lattice::D3Q27, SmagorinskyRelaxOp<core::lattice::D3Q27>>(
    core::real_t*, core::real_t*, const core::real_t*,
    const void*, uint64_t*, const core::Index*, core::Index, core::Index, int);

// WALE SGS
template __global__ void launch_generic_collision_kernel<
    core::lattice::D2Q9, WaleRelaxOp<core::lattice::D2Q9>>(
    core::real_t*, core::real_t*, const core::real_t*,
    const void*, uint64_t*, const core::Index*, core::Index, core::Index, int);
template __global__ void launch_generic_collision_kernel<
    core::lattice::D3Q19, WaleRelaxOp<core::lattice::D3Q19>>(
    core::real_t*, core::real_t*, const core::real_t*,
    const void*, uint64_t*, const core::Index*, core::Index, core::Index, int);
template __global__ void launch_generic_collision_kernel<
    core::lattice::D3Q27, WaleRelaxOp<core::lattice::D3Q27>>(
    core::real_t*, core::real_t*, const core::real_t*,
    const void*, uint64_t*, const core::Index*, core::Index, core::Index, int);

} // namespace opencal::backend

#endif // OPENCAL_ENABLE_CUDA
