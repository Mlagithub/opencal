// ============================================================================
//  gpu_collision.cu — Generic collision kernel + GPU dispatch
// ============================================================================
//  Phase 1: Uses shared __host__ __device__ RelaxOp functors from
//  dynamics/relaxation/ and Lattice::c_at/w_at/opp_at (device-compatible).

#include <OpenCAL/backend/gpu_collision.cuh>
#include <OpenCAL/backend/gpu_collision_registry.hpp>

#ifdef OPENCAL_ENABLE_CUDA

#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/core/constants.hpp>
#include <OpenCAL/core/enums.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/dynamics/collision/pdf/bgk_collision.hpp>
#include <OpenCAL/dynamics/collision/pdf/regularized_collision.hpp>
#include <OpenCAL/dynamics/transform/cumulant_transform.hpp>
#include <OpenCAL/dynamics/transform/central_moment_transform.hpp>
#include <OpenCAL/dynamics/force/guo_force.hpp>
#include <OpenCAL/dynamics/combinator/add_source.hpp>
#include <OpenCAL/dynamics/sgs/smagorinsky_sgs.hpp>
#include <OpenCAL/dynamics/sgs/wale_sgs.hpp>
#include <OpenCAL/dynamics/combinator/add_sgs.hpp>
#include <OpenCAL/dynamics/transform/mrt_transform.hpp>
#include <OpenCAL/dynamics/transform/trt_transform.hpp>
#include <OpenCAL/dynamics/combinator/lift_to_moment_space.hpp>

namespace opencal::backend {

using namespace opencal::dynamics;

// ============================================================================
//  launch_composed_collision_kernel — combinator GPU kernel
// ============================================================================
//
//  与 launch_generic_collision_kernel 的区别:
//    - 使用统一 6 参数签名调用组合子: collision(f_in, rho, u, force, d_params, f_out)
//    - Guo 力偏移由 AddSource 组合子内部处理 (而非 kernel 硬编码)
//    - 不使用 CollisionParamExtractor; 参数查询通过组合子的静态方法
// ============================================================================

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
    GpuGatherConfig     gather)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N_nodes) return;

    core::Index idx = d_indices[tid];
    constexpr int Q = Lattice::Q;
    constexpr int D = Lattice::D;
    int next_parity = 1 - parity;
    const std::size_t cur_base = static_cast<std::size_t>(parity) * Q * N_stride;

    // ── GATHER (SoA: direction * N_stride + node_index) ──
    core::real_t f_in[Q];
    if (gather.mode == GpuGatherConfig::BoundsChecked) {
        // 与宿主无偏移路径同义：邻居按坐标回绕（周期轴），越界方向用本点的
        // 反向分布做半程反弹。这里手写换算而不用 BlockDomain::neighbor_static，
        // 是因为后者返回 std::optional，它的成员函数不是 __device__ 函数。
        const core::Index nx = gather.nx;
        const core::Index ny = gather.ny;
        const core::Index nz = gather.nz;
        const long long xi = static_cast<long long>(idx % nx);
        const long long yi = static_cast<long long>((idx / nx) % ny);
        const long long zi = static_cast<long long>(idx / (nx * ny));

        #pragma unroll
        for (int i = 0; i < Q; ++i) {
            const int gd = Lattice::opp_at(i);
            long long tx = xi + Lattice::c_at(gd, 0);
            long long ty = yi + Lattice::c_at(gd, 1);
            long long tz = zi + Lattice::c_at(gd, 2);
            bool in_range = true;

            if (gather.per_x) { tx = ((tx % nx) + nx) % nx; }
            else if (tx < 0 || tx >= static_cast<long long>(nx)) { in_range = false; }
            if (gather.per_y) { ty = ((ty % ny) + ny) % ny; }
            else if (ty < 0 || ty >= static_cast<long long>(ny)) { in_range = false; }
            if (gather.per_z) { tz = ((tz % nz) + nz) % nz; }
            else if (tz < 0 || tz >= static_cast<long long>(nz)) { in_range = false; }

            if (in_range) {
                const core::Index nei =
                    static_cast<core::Index>(tx) +
                    static_cast<core::Index>(ty) * nx +
                    static_cast<core::Index>(tz) * nx * ny;
                if (gather.flags != nullptr &&
                    static_cast<int>(gather.flags[nei]) ==
                        static_cast<int>(NodeFlag::PHYSICAL_ENVELOPE))
                    in_range = false;
                else
                    f_in[i] = d_pdfs[cur_base + static_cast<std::size_t>(i) * N_stride + nei];
            }
            if (!in_range) {
                f_in[i] = d_pdfs[cur_base +
                                 static_cast<std::size_t>(Lattice::opp_at(i)) * N_stride + idx];
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < Q; ++i) {
            core::Index nei = idx + d_gather_offset<Lattice>(i);
            f_in[i] = d_pdfs[cur_base + static_cast<std::size_t>(i) * N_stride + nei];
        }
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

    // ── Force (SoA: d_force[d * N_stride + idx]) ──
    core::real_t force[D] = {0};
    if constexpr (ComposedCollision::has_force) {
        if (d_force != nullptr) {
            #pragma unroll
            for (int d = 0; d < D; ++d)
                force[d] = d_force[d * N_stride + idx];
        } else {
            auto bf = ComposedCollision::get_body_force(d_params);
            #pragma unroll
            for (int d = 0; d < D; ++d) force[d] = bf[d];
        }
    } else {
        // 即使 has_force=false, 也传递 force={0} 给 combinator (统一签名)
        (void)d_force; // suppress unused warning
    }

    // ── Collision (统一 6 参数) ──
    ComposedCollision collision{};
    core::real_t u_collide[D];
    #pragma unroll
    for (int d = 0; d < D; ++d) u_collide[d] = u[d];
    core::real_t f_out[Q];
    collision(f_in, rho, u_collide, force, d_params, f_out);

    // ── Write MacroView (SoA: component * N_stride + idx) ──
    // Match CPU's gather_then_collapse: u_phy = u + force / (2 * rho)
    d_macro[0 * N_stride + idx] = rho;
    #pragma unroll
    for (int d = 0; d < D; ++d)
        d_macro[(1 + d) * N_stride + idx] = u[d] + force[d] / (2.0 * rho);

    // ── SCATTER ──
    #pragma unroll
    for (int i = 0; i < Q; ++i) {
        d_pdfs[next_parity * Q * N_stride + i * N_stride + idx] = f_out[i];
    }
}

// ============================================================================
//  launch_gpu_collision — host-callable kernel dispatch (Phase 2: Registry)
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
    cudaStream_t           stream)
{
    // Phase 2: lookup in the registry (self-registered by per-model headers)
    auto entry = find_gpu_collision(collision_type.c_str(), lattice_tag);

    // Fallback: unsupported collision types use BGK
    if (!entry) {
        entry = find_gpu_collision("BGK", lattice_tag);
    }

    if (entry) {
        GpuCollisionLaunchArgs args{};
        args.d_pdfs     = d_pdfs;
        args.d_macro    = d_macro;
        args.d_force    = d_force;
        args.d_params   = d_params;
        args.d_err_mask = d_err_mask;
        args.d_indices  = d_indices;
        args.N_nodes    = N_nodes;
        args.N_stride   = N_stride;
        args.parity     = parity;
        args.gather     = gather;
        entry->launcher(args, stream);
    } else {
        OPENCAL_ERROR("launch_gpu_collision: no registered launcher for '",
                      collision_type, "' lattice=", static_cast<int>(lattice_tag));
    }
}

// ============================================================================
//  Composed collision kernel — explicit instantiations
// ============================================================================

// BgkCollision (all lattice sizes)
template __global__ void launch_composed_collision_kernel<
    core::lattice::D2Q5,
    opencal::dynamics::BgkCollision<core::lattice::D2Q5>>(
    core::real_t*, core::real_t*, const core::real_t*, const void*,
    uint64_t*, const core::Index*, core::Index, core::Index, int, GpuGatherConfig);
template __global__ void launch_composed_collision_kernel<
    core::lattice::D3Q7,
    opencal::dynamics::BgkCollision<core::lattice::D3Q7>>(
    core::real_t*, core::real_t*, const core::real_t*, const void*,
    uint64_t*, const core::Index*, core::Index, core::Index, int, GpuGatherConfig);
template __global__ void launch_composed_collision_kernel<
    core::lattice::D2Q9,
    opencal::dynamics::BgkCollision<core::lattice::D2Q9>>(
    core::real_t*, core::real_t*, const core::real_t*, const void*,
    uint64_t*, const core::Index*, core::Index, core::Index, int, GpuGatherConfig);
template __global__ void launch_composed_collision_kernel<
    core::lattice::D3Q19,
    opencal::dynamics::BgkCollision<core::lattice::D3Q19>>(
    core::real_t*, core::real_t*, const core::real_t*, const void*,
    uint64_t*, const core::Index*, core::Index, core::Index, int, GpuGatherConfig);
template __global__ void launch_composed_collision_kernel<
    core::lattice::D3Q27,
    opencal::dynamics::BgkCollision<core::lattice::D3Q27>>(
    core::real_t*, core::real_t*, const core::real_t*, const void*,
    uint64_t*, const core::Index*, core::Index, core::Index, int, GpuGatherConfig);

// AddSource<Bgk, Guo>
template __global__ void launch_composed_collision_kernel<
    core::lattice::D2Q9,  AddSource<BgkCollision<core::lattice::D2Q9>,  GuoForce<core::lattice::D2Q9>,  core::lattice::D2Q9>>(core::real_t*, core::real_t*, const core::real_t*, const void*, uint64_t*, const core::Index*, core::Index, core::Index, int, GpuGatherConfig);
template __global__ void launch_composed_collision_kernel<
    core::lattice::D3Q19, AddSource<BgkCollision<core::lattice::D3Q19>, GuoForce<core::lattice::D3Q19>, core::lattice::D3Q19>>(core::real_t*, core::real_t*, const core::real_t*, const void*, uint64_t*, const core::Index*, core::Index, core::Index, int, GpuGatherConfig);
template __global__ void launch_composed_collision_kernel<
    core::lattice::D3Q27, AddSource<BgkCollision<core::lattice::D3Q27>, GuoForce<core::lattice::D3Q27>, core::lattice::D3Q27>>(core::real_t*, core::real_t*, const core::real_t*, const void*, uint64_t*, const core::Index*, core::Index, core::Index, int, GpuGatherConfig);

// AddSGS<Bgk, Smagorinsky>
template __global__ void launch_composed_collision_kernel<
    core::lattice::D2Q9,  AddSGS<BgkCollision<core::lattice::D2Q9>,  SmagorinskySgs, core::lattice::D2Q9>>(core::real_t*, core::real_t*, const core::real_t*, const void*, uint64_t*, const core::Index*, core::Index, core::Index, int, GpuGatherConfig);
template __global__ void launch_composed_collision_kernel<
    core::lattice::D3Q19, AddSGS<BgkCollision<core::lattice::D3Q19>, SmagorinskySgs, core::lattice::D3Q19>>(core::real_t*, core::real_t*, const core::real_t*, const void*, uint64_t*, const core::Index*, core::Index, core::Index, int, GpuGatherConfig);
template __global__ void launch_composed_collision_kernel<
    core::lattice::D3Q27, AddSGS<BgkCollision<core::lattice::D3Q27>, SmagorinskySgs, core::lattice::D3Q27>>(core::real_t*, core::real_t*, const core::real_t*, const void*, uint64_t*, const core::Index*, core::Index, core::Index, int, GpuGatherConfig);

// AddSGS<AddSource<Bgk, Guo>, Smagorinsky> (全组合)
template __global__ void launch_composed_collision_kernel<
    core::lattice::D2Q9,  AddSGS<AddSource<BgkCollision<core::lattice::D2Q9>,  GuoForce<core::lattice::D2Q9>,  core::lattice::D2Q9>,  SmagorinskySgs, core::lattice::D2Q9>>(core::real_t*, core::real_t*, const core::real_t*, const void*, uint64_t*, const core::Index*, core::Index, core::Index, int, GpuGatherConfig);
template __global__ void launch_composed_collision_kernel<
    core::lattice::D3Q19, AddSGS<AddSource<BgkCollision<core::lattice::D3Q19>, GuoForce<core::lattice::D3Q19>, core::lattice::D3Q19>, SmagorinskySgs, core::lattice::D3Q19>>(core::real_t*, core::real_t*, const core::real_t*, const void*, uint64_t*, const core::Index*, core::Index, core::Index, int, GpuGatherConfig);
template __global__ void launch_composed_collision_kernel<
    core::lattice::D3Q27, AddSGS<AddSource<BgkCollision<core::lattice::D3Q27>, GuoForce<core::lattice::D3Q27>, core::lattice::D3Q27>, SmagorinskySgs, core::lattice::D3Q27>>(core::real_t*, core::real_t*, const core::real_t*, const void*, uint64_t*, const core::Index*, core::Index, core::Index, int, GpuGatherConfig);

// ── MRT (LiftToMomentSpace) (LiftToMomentSpace<BgkCollision, MrtTransform>) ─────────────
template __global__ void launch_composed_collision_kernel<
    core::lattice::D2Q9,
    LiftToMomentSpace<BgkCollision<core::lattice::D2Q9>, MrtTransform<core::lattice::D2Q9>>>(
    core::real_t*, core::real_t*, const core::real_t*, const void*,
    uint64_t*, const core::Index*, core::Index, core::Index, int, GpuGatherConfig);
template __global__ void launch_composed_collision_kernel<
    core::lattice::D3Q19,
    LiftToMomentSpace<BgkCollision<core::lattice::D3Q19>, MrtTransform<core::lattice::D3Q19>>>(
    core::real_t*, core::real_t*, const core::real_t*, const void*,
    uint64_t*, const core::Index*, core::Index, core::Index, int, GpuGatherConfig);
template __global__ void launch_composed_collision_kernel<
    core::lattice::D3Q27,
    LiftToMomentSpace<BgkCollision<core::lattice::D3Q27>, MrtTransform<core::lattice::D3Q27>>>(
    core::real_t*, core::real_t*, const core::real_t*, const void*,
    uint64_t*, const core::Index*, core::Index, core::Index, int, GpuGatherConfig);

// ── TRT (LiftToMomentSpace) (LiftToMomentSpace<BgkCollision, TrtTransform>) ─────────────
template __global__ void launch_composed_collision_kernel<
    core::lattice::D2Q9,
    LiftToMomentSpace<BgkCollision<core::lattice::D2Q9>, TrtTransform<core::lattice::D2Q9>>>(
    core::real_t*, core::real_t*, const core::real_t*, const void*,
    uint64_t*, const core::Index*, core::Index, core::Index, int, GpuGatherConfig);
template __global__ void launch_composed_collision_kernel<
    core::lattice::D3Q19,
    LiftToMomentSpace<BgkCollision<core::lattice::D3Q19>, TrtTransform<core::lattice::D3Q19>>>(
    core::real_t*, core::real_t*, const core::real_t*, const void*,
    uint64_t*, const core::Index*, core::Index, core::Index, int, GpuGatherConfig);
template __global__ void launch_composed_collision_kernel<
    core::lattice::D3Q27,
    LiftToMomentSpace<BgkCollision<core::lattice::D3Q27>, TrtTransform<core::lattice::D3Q27>>>(
    core::real_t*, core::real_t*, const core::real_t*, const void*,
    uint64_t*, const core::Index*, core::Index, core::Index, int, GpuGatherConfig);

// ── CentralMoment (LiftToMomentSpace + CentralMomentTransform) ──────────
template __global__ void launch_composed_collision_kernel<
    core::lattice::D2Q9,
    LiftToMomentSpace<BgkCollision<core::lattice::D2Q9>, CentralMomentTransform<core::lattice::D2Q9>>>(
    core::real_t*, core::real_t*, const core::real_t*, const void*,
    uint64_t*, const core::Index*, core::Index, core::Index, int, GpuGatherConfig);
template __global__ void launch_composed_collision_kernel<
    core::lattice::D3Q19,
    LiftToMomentSpace<BgkCollision<core::lattice::D3Q19>, CentralMomentTransform<core::lattice::D3Q19>>>(
    core::real_t*, core::real_t*, const core::real_t*, const void*,
    uint64_t*, const core::Index*, core::Index, core::Index, int, GpuGatherConfig);
template __global__ void launch_composed_collision_kernel<
    core::lattice::D3Q27,
    LiftToMomentSpace<BgkCollision<core::lattice::D3Q27>, CentralMomentTransform<core::lattice::D3Q27>>>(
    core::real_t*, core::real_t*, const core::real_t*, const void*,
    uint64_t*, const core::Index*, core::Index, core::Index, int, GpuGatherConfig);

// ── Cumulant (LiftToMomentSpace + CumulantTransform) ────────────────────
template __global__ void launch_composed_collision_kernel<
    core::lattice::D2Q9,
    LiftToMomentSpace<BgkCollision<core::lattice::D2Q9>, CumulantTransform<core::lattice::D2Q9>>>(
    core::real_t*, core::real_t*, const core::real_t*, const void*,
    uint64_t*, const core::Index*, core::Index, core::Index, int, GpuGatherConfig);
template __global__ void launch_composed_collision_kernel<
    core::lattice::D3Q19,
    LiftToMomentSpace<BgkCollision<core::lattice::D3Q19>, CumulantTransform<core::lattice::D3Q19>>>(
    core::real_t*, core::real_t*, const core::real_t*, const void*,
    uint64_t*, const core::Index*, core::Index, core::Index, int, GpuGatherConfig);
template __global__ void launch_composed_collision_kernel<
    core::lattice::D3Q27,
    LiftToMomentSpace<BgkCollision<core::lattice::D3Q27>, CumulantTransform<core::lattice::D3Q27>>>(
    core::real_t*, core::real_t*, const core::real_t*, const void*,
    uint64_t*, const core::Index*, core::Index, core::Index, int, GpuGatherConfig);

// ── Regularized_v2 ──────────────────────────────────────────────────────
template __global__ void launch_composed_collision_kernel<
    core::lattice::D2Q9,
    RegularizedCollision<core::lattice::D2Q9>>(
    core::real_t*, core::real_t*, const core::real_t*, const void*,
    uint64_t*, const core::Index*, core::Index, core::Index, int, GpuGatherConfig);
template __global__ void launch_composed_collision_kernel<
    core::lattice::D3Q19,
    RegularizedCollision<core::lattice::D3Q19>>(
    core::real_t*, core::real_t*, const core::real_t*, const void*,
    uint64_t*, const core::Index*, core::Index, core::Index, int, GpuGatherConfig);
template __global__ void launch_composed_collision_kernel<
    core::lattice::D3Q27,
    RegularizedCollision<core::lattice::D3Q27>>(
    core::real_t*, core::real_t*, const core::real_t*, const void*,
    uint64_t*, const core::Index*, core::Index, core::Index, int, GpuGatherConfig);

// ── MRT_Smag_v2 (D2Q9) ─────────────────────────────────────────────────
template __global__ void launch_composed_collision_kernel<
    core::lattice::D2Q9,
    AddSGS<LiftToMomentSpace<BgkCollision<core::lattice::D2Q9>, MrtTransform<core::lattice::D2Q9>>,
           SmagorinskySgs, core::lattice::D2Q9>>(
    core::real_t*, core::real_t*, const core::real_t*, const void*,
    uint64_t*, const core::Index*, core::Index, core::Index, int, GpuGatherConfig);

// ── AddSGS<Bgk, Wale> ─────────────────────────────────────────────────
template __global__ void launch_composed_collision_kernel<
    core::lattice::D2Q9,  AddSGS<BgkCollision<core::lattice::D2Q9>,  WaleSgs, core::lattice::D2Q9>>(core::real_t*, core::real_t*, const core::real_t*, const void*, uint64_t*, const core::Index*, core::Index, core::Index, int, GpuGatherConfig);
template __global__ void launch_composed_collision_kernel<
    core::lattice::D3Q19, AddSGS<BgkCollision<core::lattice::D3Q19>, WaleSgs, core::lattice::D3Q19>>(core::real_t*, core::real_t*, const core::real_t*, const void*, uint64_t*, const core::Index*, core::Index, core::Index, int, GpuGatherConfig);
template __global__ void launch_composed_collision_kernel<
    core::lattice::D3Q27, AddSGS<BgkCollision<core::lattice::D3Q27>, WaleSgs, core::lattice::D3Q27>>(core::real_t*, core::real_t*, const core::real_t*, const void*, uint64_t*, const core::Index*, core::Index, core::Index, int, GpuGatherConfig);

// ── AddSGS<MRT, Wale> (D2Q9) ──────────────────────────────────────────
template __global__ void launch_composed_collision_kernel<
    core::lattice::D2Q9,
    AddSGS<LiftToMomentSpace<BgkCollision<core::lattice::D2Q9>, MrtTransform<core::lattice::D2Q9>>,
           WaleSgs, core::lattice::D2Q9>>(
    core::real_t*, core::real_t*, const core::real_t*, const void*,
    uint64_t*, const core::Index*, core::Index, core::Index, int, GpuGatherConfig);

} // namespace opencal::backend

#endif // OPENCAL_ENABLE_CUDA
