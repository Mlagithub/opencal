// ============================================================================
//  gpu_collision.cu — Generic collision kernel + BGK relax implementation
// ============================================================================

#include <OpenCAL/backend/gpu_collision.cuh>
#include <OpenCAL/backend/gpu_lattice.hpp>

#ifdef OPENCAL_ENABLE_CUDA

#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/core/constants.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <OpenCAL/dynamics/macroscopic.hpp>
#include <OpenCAL/io/logger.hpp>

namespace opencal::backend {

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

    core::Index idx = d_indices[tid];  // global index of this inner node
    constexpr int Q = Lattice::Q;
    constexpr int D = Lattice::D;
    int next_parity = 1 - parity;

    // ── GATHER: Pull from neighbours (fast path — pure addition) ──
    core::real_t f_in[Q];
    #pragma unroll
    for (int i = 0; i < Q; ++i) {
        core::Index nei = idx + d_gather_offset<Lattice>(i);
        f_in[i] = d_pdfs[parity * Q * N_stride + i * N_stride + nei];
    }



    // ── COLLAPSE: macroscopic → stability → relax → write ──

    // Compute macroscopic state
    core::real_t rho = 0;
    core::Vector<core::real_t, D> u{};
    #pragma unroll
    for (int i = 0; i < Q; ++i) {
        core::real_t fi = f_in[i];
        rho += fi;
        #pragma unroll
        for (int d = 0; d < D; ++d)
            u[d] += fi * static_cast<core::real_t>(gpu::lattice_c<Lattice>(i, d));
    }
    #pragma unroll
    for (int d = 0; d < D; ++d)
        u[d] /= rho;



    // Stability guard: warp-shuffle OR reduction (zero shared memory)
    uint64_t err = 0;
    err |= (rho <= 0) ? GPU_ERR_NEGATIVE_DENSITY : 0;
    err |= isnan(rho) ? GPU_ERR_NAN_DENSITY : 0;
    err |= (u.norm_sq() >= Lattice::cs_sq) ? GPU_ERR_MACH_EXCEEDED : 0;

    uint32_t err_lo = static_cast<uint32_t>(err & 0xFFFFFFFFULL);
    uint32_t err_hi = static_cast<uint32_t>(err >> 32);

    // Warp shuffle OR reduction with active-thread-aware mask.
    // Using 0xFFFFFFFF is UB for partial warps (tail blocks where
    // N_nodes % 32 ≠ 0, e.g. cavity_2d: 10000 % 32 = 16).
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

    // Guo force shift: u_eff = u + τ * F / ρ
    // Note: reads tau and body_force from d_params.  For BGK the layout is
    // DeviceBgkParams.  Non-BGK models (TRT/MRT/Cumulant/Regularized) embed
    // compatible tau/body_force fields at the same offsets; the relax functor
    // reads its own model-specific parameters from the same d_params pointer.
    const auto* bgk_params = static_cast<const DeviceBgkParams*>(d_params);
    core::real_t tau = bgk_params->tau;
    core::real_t u_eff[3] = {0, 0, 0};
    #pragma unroll
    for (int d = 0; d < D; ++d) {
        core::real_t Fd = (d_force != nullptr) ? d_force[d * N_stride + idx] : bgk_params->body_force[d];
        u_eff[d] = u[d] + tau * Fd / rho;
    }

    // Write MacroView (SoA)
    d_macro[0 * N_stride + idx] = rho;
    #pragma unroll
    for (int d = 0; d < D; ++d)
        d_macro[(1 + d) * N_stride + idx] = u_eff[d];

    // Collision operator: f_in → f_out
    RelaxOp relax_op;
    core::real_t f_out[Q];
    relax_op(f_in, rho,
             *reinterpret_cast<const core::Vector<core::real_t, D>*>(u_eff),
             d_params, f_out);

    // Write to next parity
    #pragma unroll
    for (int i = 0; i < Q; ++i) {
        d_pdfs[next_parity * Q * N_stride + i * N_stride + idx] = f_out[i];
    }
}

// ============================================================================
//  DeviceBgkRelax
// ============================================================================

template <typename Lattice>
__device__ void DeviceBgkRelax<Lattice>::operator()(
    const core::real_t* f_in,
    core::real_t rho,
    const core::Vector<core::real_t, Lattice::D>& u,
    const void* d_params,
    core::real_t* f_out) const
{
    const auto* p = static_cast<const DeviceBgkParams*>(d_params);
    core::real_t omega = p->omega;

    #pragma unroll
    for (int i = 0; i < Lattice::Q; ++i) {
        core::real_t feq = compute_feq_lattice<Lattice>(i, rho, u);
        f_out[i] = f_in[i] - omega * (f_in[i] - feq);
    }
}

// ============================================================================
//  compute_feq_lattice — explicit non-constexpr helper for device
// ============================================================================

template <typename Lattice>
__device__ core::real_t compute_feq_lattice(
    int i, core::real_t rho, const core::Vector<core::real_t, Lattice::D>& u)
{
    core::real_t cu = 0;
    core::real_t u2 = 0;
    #pragma unroll
    for (int d = 0; d < Lattice::D; ++d) {
        core::real_t ud = u[d];
        cu += static_cast<core::real_t>(gpu::lattice_c<Lattice>(i, d)) * ud;
        u2 += ud * ud;
    }
    core::real_t w = gpu::lattice_w<Lattice>(i);
    core::real_t cs2 = Lattice::cs_sq;
    return rho * w * (1.0 + cu / cs2 + 0.5 * (cu * cu) / (cs2 * cs2) - 0.5 * u2 / cs2);
}

// ============================================================================
//  DeviceTrtRelax
// ============================================================================

template <typename Lattice>
__device__ void DeviceTrtRelax<Lattice>::operator()(
    const core::real_t* f_in,
    core::real_t rho,
    const core::Vector<core::real_t, Lattice::D>& u,
    const void* d_params,
    core::real_t* f_out) const
{
    const auto* p = static_cast<const DeviceTrtParams*>(d_params);
    core::real_t omega_plus  = p->omega_plus;
    core::real_t omega_minus = p->omega_minus;

    #pragma unroll
    for (int i = 0; i < Lattice::Q; ++i) {
        int o = gpu::lattice_opp<Lattice>(i);
        core::real_t f_plus  = 0.5 * (f_in[i] + f_in[o]);
        core::real_t f_minus = 0.5 * (f_in[i] - f_in[o]);
        core::real_t feq_plus  = 0.5 * (compute_feq_lattice<Lattice>(i, rho, u)
                                      + compute_feq_lattice<Lattice>(o, rho, u));
        core::real_t feq_minus = 0.5 * (compute_feq_lattice<Lattice>(i, rho, u)
                                      - compute_feq_lattice<Lattice>(o, rho, u));
        f_out[i] = f_in[i]
                 - omega_plus  * (f_plus  - feq_plus)
                 - omega_minus * (f_minus - feq_minus);
    }
}

// ============================================================================
//  DeviceMrtRelax
// ============================================================================
//
//  Multiple Relaxation Time (MRT) — collision in moment space.
//  Self-contained device implementation: uses hardcoded forward/inverse
//  transforms for D2Q9 (Lallemand & Luo 2000) and a simplified Hermite-
//  reconstruction fallback for D3Q19/D3Q27.
//
//  Note: MomentTransform<Lattice> is NOT used here because its static
//  constexpr data members (M, M_inv) and the Lattice::c/Lattice::w arrays
//  are not directly accessible from __device__ code without further
//  annotation of those host-side data structures.
//
//  Relaxation:  m[k] -= s[k] * (m[k] - m_eq[k])
//  Conserved moments (ρ, jx, jy [,jz]) use s=0 (m stays unchanged).

template <typename Lattice>
__device__ void DeviceMrtRelax<Lattice>::operator()(
    const core::real_t* f_in,
    core::real_t rho,
    const core::Vector<core::real_t, Lattice::D>& u,
    const void* d_params,
    core::real_t* f_out) const
{
    const auto* p = static_cast<const DeviceMrtParams*>(d_params);
    constexpr int Q = Lattice::Q;
    constexpr int D = Lattice::D;

    if constexpr (Q == 9 && D == 2) {
        // ── D2Q9 MRT (Lallemand & Luo 2000) ──
        // Hardcoded forward transform, relaxation, and inverse transform.
        core::real_t f[9];
        #pragma unroll
        for (int i = 0; i < 9; ++i) f[i] = f_in[i];

        // Forward transform: f → m  (unscaled D'Humières basis)
        core::real_t m[9];
        m[0] = f[0]+f[1]+f[2]+f[3]+f[4]+f[5]+f[6]+f[7]+f[8];        // ρ
        m[1] = -4*f[0] - f[1] - f[2] - f[3] - f[4]
               + 2*(f[5] + f[6] + f[7] + f[8]);                      // e
        m[2] = 4*f[0] - 2*(f[1]+f[2]+f[3]+f[4])
               + (f[5]+f[6]+f[7]+f[8]);                               // ε
        m[3] = f[1] - f[3] + f[5] - f[6] - f[7] + f[8];             // jx
        m[4] = -2*(f[1] - f[3]) + f[5] - f[6] - f[7] + f[8];        // qx
        m[5] = f[2] - f[4] + f[5] + f[6] - f[7] - f[8];             // jy
        m[6] = -2*(f[2] - f[4]) + f[5] + f[6] - f[7] - f[8];        // qy
        m[7] = f[1] + f[3] - f[2] - f[4];                             // pxx
        m[8] = f[5] - f[6] + f[7] - f[8];                             // pxy

        // Equilibrium moments at velocity u
        core::real_t inv_rho = core::real_t(1.0) / rho;
        core::real_t jx = rho * u[0], jy = rho * u[1];
        core::real_t j2 = (jx*jx + jy*jy) * inv_rho;
        core::real_t m_eq[9];
        m_eq[0] = rho;
        m_eq[1] = core::real_t(-2.0)*rho + core::real_t(3.0)*j2;
        m_eq[2] = rho - core::real_t(3.0)*j2;
        m_eq[3] = jx;
        m_eq[4] = -jx;
        m_eq[5] = jy;
        m_eq[6] = -jy;
        m_eq[7] = (jx*jx - jy*jy) * inv_rho;
        m_eq[8] = jx*jy * inv_rho;

        // Relax
        #pragma unroll
        for (int k = 0; k < 9; ++k)
            m[k] -= p->s[k] * (m[k] - m_eq[k]);

        // Inverse transform: f = M⁻¹·m
        // M⁻¹[i][k] = M[k][i] / ||M_k||²  (unweighted orthogonal basis)
        // Row norms: {9,36,36,6,12,6,12,4,4}
        f_out[0] = (m[0] - m[1] + m[2]) / core::real_t(9.0);
        f_out[1] = m[0]/9 - m[1]/36 - m[2]/18 + m[3]/6 - m[4]/6 + m[7]/4;
        f_out[2] = m[0]/9 - m[1]/36 - m[2]/18 + m[5]/6 - m[6]/6 - m[7]/4;
        f_out[3] = m[0]/9 - m[1]/36 - m[2]/18 - m[3]/6 + m[4]/6 + m[7]/4;
        f_out[4] = m[0]/9 - m[1]/36 - m[2]/18 - m[5]/6 + m[6]/6 - m[7]/4;
        f_out[5] = m[0]/9 + m[1]/18 + m[2]/36 + m[3]/6 - m[4]/12
                 + m[5]/6 - m[6]/12 + m[8]/4;
        f_out[6] = m[0]/9 + m[1]/18 + m[2]/36 - m[3]/6 + m[4]/12
                 + m[5]/6 - m[6]/12 - m[8]/4;
        f_out[7] = m[0]/9 + m[1]/18 + m[2]/36 - m[3]/6 + m[4]/12
                 - m[5]/6 + m[6]/12 + m[8]/4;
        f_out[8] = m[0]/9 + m[1]/18 + m[2]/36 + m[3]/6 - m[4]/12
                 - m[5]/6 + m[6]/12 - m[8]/4;
    } else {
        // ── 3D MRT fallback: Regularized-style with s[] relaxation ──
        // Full 3D MRT requires MomentTransform device porting (Phase 2).
        // Approximate: compute non-equilibrium stress, relax with s[1],
        // reconstruct via Hermite projection.
        constexpr core::real_t cs_sq = Lattice::cs_sq;
        constexpr core::real_t inv_cs4 = core::real_t(1.0) / (cs_sq * cs_sq);

        // Equilibrium
        core::real_t feq[Q];
        #pragma unroll
        for (int i = 0; i < Q; ++i)
            feq[i] = compute_feq_lattice<Lattice>(i, rho, u);

        // Non-equilibrium stress Π_{αβ}
        core::real_t Pi[3][3] = {};
        #pragma unroll
        for (int i = 0; i < Q; ++i) {
            core::real_t f_neq = f_in[i] - feq[i];
            #pragma unroll
            for (int a = 0; a < D; ++a) {
                core::real_t ca = static_cast<core::real_t>(gpu::lattice_c<Lattice>(i, a));
                #pragma unroll
                for (int b = 0; b < D; ++b) {
                    Pi[a][b] += ca * static_cast<core::real_t>(gpu::lattice_c<Lattice>(i, b)) * f_neq;
                }
            }
        }

        // Relax stress with s[1] (primary shear rate — valid approx for 3D)
        core::real_t omega_eff = p->s[1];
        if (omega_eff < core::real_t(0.001))
            omega_eff = core::real_t(1.0);
        core::real_t one_minus_omega = core::real_t(1.0) - omega_eff;
        core::real_t scale = core::real_t(0.5) * inv_cs4;

        #pragma unroll
        for (int i = 0; i < Q; ++i) {
            core::real_t sum = 0;
            #pragma unroll
            for (int a = 0; a < D; ++a) {
                core::real_t ca = static_cast<core::real_t>(gpu::lattice_c<Lattice>(i, a));
                #pragma unroll
                for (int b = 0; b < D; ++b) {
                    core::real_t Q_ab = ca * static_cast<core::real_t>(gpu::lattice_c<Lattice>(i, b));
                    if (a == b) Q_ab -= cs_sq;
                    sum += Q_ab * Pi[a][b];
                }
            }
            core::real_t f_neq = gpu::lattice_w<Lattice>(i) * scale * sum;
            f_out[i] = feq[i] + one_minus_omega * f_neq;
        }
    }
}

// ============================================================================
//  DeviceCumulantRelax
// ============================================================================
//
//  Cumulant collision (Geier et al. 2015).  Collision is performed in cumulant
//  space — the statistically-independent logarithm of the moment-generating
//  function.  Uses central moments shifted by the local velocity u (Galilean
//  invariant), then converts to cumulants via moment-to-cumulant relations.
//
//  2D (D2Q9): 2nd-order cumulants C_20, C_02, C_11 relaxed with omega_nu.
//  3D:        2nd-order cumulants C_xx..C_yz relaxed; trace correction applied.
//
//  Body-force shift (u → u + τ·F/ρ) is applied by the kernel BEFORE calling
//  this functor, so the `u` parameter is already u_eff.

template <typename Lattice>
__device__ void DeviceCumulantRelax<Lattice>::operator()(
    const core::real_t* f_in,
    core::real_t rho,
    const core::Vector<core::real_t, Lattice::D>& u,
    const void* d_params,
    core::real_t* f_out) const
{
    const auto* p = static_cast<const DeviceCumulantParams*>(d_params);
    constexpr int Q = Lattice::Q;
    constexpr int D = Lattice::D;
    constexpr core::real_t cs_sq = Lattice::cs_sq;

    core::real_t inv_rho = core::real_t(1.0) / rho;
    core::real_t omega_nu   = p->omega_nu;
    core::real_t omega_bulk = p->omega_bulk;
    core::real_t omega_3    = p->omega_3;
    (void)omega_3;  // 3rd-order cumulants computed but not fed back (Phase 3)

    if constexpr (D == 2) {
        // ── 2D Cumulant (D2Q9) ──
        core::real_t ux = u[0], uy = u[1];
        core::real_t ux2 = ux * ux, uy2 = uy * uy;

        // Raw moments up to 3rd order
        core::real_t k00 = 0, k10 = 0, k01 = 0;
        core::real_t k20 = 0, k02 = 0, k11 = 0;
        core::real_t k21 = 0, k12 = 0;

        #pragma unroll
        for (int i = 0; i < Q; ++i) {
            core::real_t fi = f_in[i];
            core::real_t cx = static_cast<core::real_t>(gpu::lattice_c<Lattice>(i, 0));
            core::real_t cy = static_cast<core::real_t>(gpu::lattice_c<Lattice>(i, 1));
            core::real_t cx2 = cx * cx, cy2 = cy * cy;

            k00 += fi;
            k10 += fi * cx;   k01 += fi * cy;
            k20 += fi * cx2;  k02 += fi * cy2;
            k11 += fi * cx * cy;
            k21 += fi * cx2 * cy;
            k12 += fi * cx * cy2;
        }

        // Central moments: k̃_{pq} = Σ (c_x-u_x)^p (c_y-u_y)^q f_i
        core::real_t kc_10 = k10 - ux * k00;
        core::real_t kc_01 = k01 - uy * k00;
        core::real_t kc_20 = k20 - 2*ux*k10 + ux2*k00;
        core::real_t kc_02 = k02 - 2*uy*k01 + uy2*k00;
        core::real_t kc_11 = k11 - ux*k01 - uy*k10 + ux*uy*k00;
        core::real_t kc_21 = k21 - 2*ux*k11 - uy*k20 + ux2*k01 + 2*ux*uy*k10 - ux2*uy*k00;
        core::real_t kc_12 = k12 - 2*uy*k11 - ux*k02 + uy2*k10 + 2*ux*uy*k01 - ux*uy2*k00;

        // Cumulants from central moments
        core::real_t inv_rho2 = inv_rho * inv_rho;
        core::real_t inv_rho3 = inv_rho2 * inv_rho;

        core::real_t C_20 = kc_20 * inv_rho - kc_10 * kc_10 * inv_rho2;
        core::real_t C_02 = kc_02 * inv_rho - kc_01 * kc_01 * inv_rho2;
        core::real_t C_11 = kc_11 * inv_rho - kc_10 * kc_01 * inv_rho2;
        core::real_t C_21 = kc_21 * inv_rho
                          - (kc_20 * kc_01 + 2 * kc_11 * kc_10) * inv_rho2
                          + 2 * kc_10 * kc_10 * kc_01 * inv_rho3;
        core::real_t C_12 = kc_12 * inv_rho
                          - (kc_02 * kc_10 + 2 * kc_11 * kc_01) * inv_rho2
                          + 2 * kc_01 * kc_01 * kc_10 * inv_rho3;

        // Equilibrium cumulants: only diagonal 2nd-order are non-zero (= cs²)
        core::real_t C_20_eq = cs_sq, C_02_eq = cs_sq;
        core::real_t C_11_eq = 0;
        core::real_t C_21_eq = 0, C_12_eq = 0;

        // Relax
        core::real_t C_20_p = C_20 - omega_nu   * (C_20 - C_20_eq);
        core::real_t C_02_p = C_02 - omega_nu   * (C_02 - C_02_eq);
        core::real_t C_11_p = C_11 - omega_nu   * (C_11 - C_11_eq);
        // 3rd-order: relaxed but not fed back into 2nd-order reconstruction
        // (void)(C_21 - omega_3 * (C_21 - C_21_eq));

        // Post-collision cumulants → central moments
        core::real_t kcp_20 = rho * C_20_p + kc_10 * kc_10 * inv_rho;
        core::real_t kcp_02 = rho * C_02_p + kc_01 * kc_01 * inv_rho;
        core::real_t kcp_11 = rho * C_11_p + kc_10 * kc_01 * inv_rho;

        // Non-equilibrium stress from cumulants
        core::real_t Pi_xx = kcp_20 - cs_sq * rho;
        core::real_t Pi_yy = kcp_02 - cs_sq * rho;
        core::real_t Pi_xy = kcp_11;

        // Reconstruct: f_out[i] = f_eq[i] + f_neq[i]
        constexpr core::real_t inv_cs4 = core::real_t(1.0) / (cs_sq * cs_sq);
        constexpr core::real_t half_inv_cs4 = core::real_t(0.5) * inv_cs4;

        #pragma unroll
        for (int i = 0; i < Q; ++i) {
            core::real_t feq = compute_feq_lattice<Lattice>(i, rho, u);
            core::real_t cx = static_cast<core::real_t>(gpu::lattice_c<Lattice>(i, 0));
            core::real_t cy = static_cast<core::real_t>(gpu::lattice_c<Lattice>(i, 1));
            core::real_t Qxx = cx * cx - cs_sq;
            core::real_t Qyy = cy * cy - cs_sq;
            core::real_t Qxy = cx * cy;
            core::real_t f_neq = gpu::lattice_w<Lattice>(i) * half_inv_cs4 *
                (Qxx * Pi_xx + Qyy * Pi_yy + core::real_t(2.0) * Qxy * Pi_xy);
            f_out[i] = feq + f_neq;
        }
    } else {
        // ── 3D Cumulant (D3Q19, D3Q27) ──
        core::real_t ux = u[0], uy = u[1], uz = u[2];

        // Raw 2nd-order moments
        core::real_t kx = 0, ky = 0, kz = 0;
        core::real_t kxx = 0, kyy = 0, kzz = 0, kxy = 0, kxz = 0, kyz = 0;

        #pragma unroll
        for (int i = 0; i < Q; ++i) {
            core::real_t fi = f_in[i];
            core::real_t cx = static_cast<core::real_t>(gpu::lattice_c<Lattice>(i, 0));
            core::real_t cy = static_cast<core::real_t>(gpu::lattice_c<Lattice>(i, 1));
            core::real_t cz = static_cast<core::real_t>(gpu::lattice_c<Lattice>(i, 2));

            kx += fi * cx;  ky += fi * cy;  kz += fi * cz;
            kxx += fi * cx * cx;  kyy += fi * cy * cy;  kzz += fi * cz * cz;
            kxy += fi * cx * cy;  kxz += fi * cx * cz;  kyz += fi * cy * cz;
        }

        // Central moments
        core::real_t kc_xx = kxx - 2*ux*kx + ux*ux*rho;
        core::real_t kc_yy = kyy - 2*uy*ky + uy*uy*rho;
        core::real_t kc_zz = kzz - 2*uz*kz + uz*uz*rho;
        core::real_t kc_xy = kxy - ux*ky - uy*kx + ux*uy*rho;
        core::real_t kc_xz = kxz - ux*kz - uz*kx + ux*uz*rho;
        core::real_t kc_yz = kyz - uy*kz - uz*ky + uy*uz*rho;

        // Cumulants from central moments
        core::real_t C_xx = kc_xx * inv_rho;
        core::real_t C_yy = kc_yy * inv_rho;
        core::real_t C_zz = kc_zz * inv_rho;
        core::real_t C_xy = kc_xy * inv_rho;
        core::real_t C_xz = kc_xz * inv_rho;
        core::real_t C_yz = kc_yz * inv_rho;

        // Equilibrium cumulants
        core::real_t C_xx_eq = cs_sq, C_yy_eq = cs_sq, C_zz_eq = cs_sq;
        core::real_t C_xy_eq = 0, C_xz_eq = 0, C_yz_eq = 0;

        // Trace (bulk) relaxation
        core::real_t C_tr = C_xx + C_yy + C_zz;
        core::real_t C_tr_eq = core::real_t(3.0) * cs_sq;
        core::real_t C_tr_p = C_tr - omega_bulk * (C_tr - C_tr_eq);

        // Deviatoric relaxation
        core::real_t C_xx_p = C_xx - omega_nu * (C_xx - C_xx_eq);
        core::real_t C_yy_p = C_yy - omega_nu * (C_yy - C_yy_eq);
        core::real_t C_zz_p = C_zz - omega_nu * (C_zz - C_zz_eq);
        core::real_t C_xy_p = C_xy - omega_nu * (C_xy - C_xy_eq);
        core::real_t C_xz_p = C_xz - omega_nu * (C_xz - C_xz_eq);
        core::real_t C_yz_p = C_yz - omega_nu * (C_yz - C_yz_eq);

        // Enforce trace on post-collision cumulants
        core::real_t C_tr_current = C_xx_p + C_yy_p + C_zz_p;
        core::real_t trace_corr = (C_tr_p - C_tr_current) / core::real_t(3.0);
        C_xx_p += trace_corr;  C_yy_p += trace_corr;  C_zz_p += trace_corr;

        // → Central moments
        core::real_t kcp_xx = rho * C_xx_p;  core::real_t kcp_yy = rho * C_yy_p;
        core::real_t kcp_zz = rho * C_zz_p;
        core::real_t kcp_xy = rho * C_xy_p;  core::real_t kcp_xz = rho * C_xz_p;
        core::real_t kcp_yz = rho * C_yz_p;

        // Non-equilibrium stress
        core::real_t Pi_xx = kcp_xx - cs_sq * rho;
        core::real_t Pi_yy = kcp_yy - cs_sq * rho;
        core::real_t Pi_zz = kcp_zz - cs_sq * rho;
        core::real_t Pi_xy = kcp_xy;
        core::real_t Pi_xz = kcp_xz;
        core::real_t Pi_yz = kcp_yz;

        // Reconstruct populations
        constexpr core::real_t inv_cs4 = core::real_t(1.0) / (cs_sq * cs_sq);
        constexpr core::real_t half_inv_cs4 = core::real_t(0.5) * inv_cs4;

        #pragma unroll
        for (int i = 0; i < Q; ++i) {
            core::real_t feq = compute_feq_lattice<Lattice>(i, rho, u);
            core::real_t cx = static_cast<core::real_t>(gpu::lattice_c<Lattice>(i, 0));
            core::real_t cy = static_cast<core::real_t>(gpu::lattice_c<Lattice>(i, 1));
            core::real_t cz = static_cast<core::real_t>(gpu::lattice_c<Lattice>(i, 2));
            core::real_t Qxx = cx * cx - cs_sq;
            core::real_t Qyy = cy * cy - cs_sq;
            core::real_t Qzz = cz * cz - cs_sq;
            core::real_t Qxy = cx * cy;
            core::real_t Qxz = cx * cz;
            core::real_t Qyz = cy * cz;

            core::real_t f_neq = gpu::lattice_w<Lattice>(i) * half_inv_cs4 *
                (Qxx * Pi_xx + Qyy * Pi_yy + Qzz * Pi_zz
                 + core::real_t(2.0) * (Qxy * Pi_xy + Qxz * Pi_xz + Qyz * Pi_yz));
            f_out[i] = feq + f_neq;
        }
    }
}

// ============================================================================
//  DeviceRegularizedRelax
// ============================================================================
//
//  Regularized collision (Latt & Chopard 2006):
//    1. f_eq[i]  = equilibrium(rho, u)
//    2. Π_{αβ}   = Σ_i c_{iα} c_{iβ} (f_in[i] - f_eq[i])    [non-eq stress]
//    3. f_neq[i] = w_i / (2·cs⁴) · (c_{iα}c_{iβ} - cs²·δ_{αβ}) · Π_{αβ}
//    4. f_out[i] = f_eq[i] + (1 - ω) · f_neq[i]
//
//  Body-force shift (u → u + τ·F/ρ) is applied by the kernel BEFORE calling
//  this functor, so the `u` parameter is already u_eff.

template <typename Lattice>
__device__ void DeviceRegularizedRelax<Lattice>::operator()(
    const core::real_t* f_in,
    core::real_t rho,
    const core::Vector<core::real_t, Lattice::D>& u,
    const void* d_params,
    core::real_t* f_out) const
{
    const auto* p = static_cast<const DeviceRegularizedParams*>(d_params);
    constexpr int Q = Lattice::Q;
    constexpr int D = Lattice::D;
    constexpr core::real_t cs_sq  = Lattice::cs_sq;
    constexpr core::real_t inv_cs4 = core::real_t(1.0) / (cs_sq * cs_sq);
    core::real_t omega = p->omega;

    // Step 1: Compute equilibrium for all directions
    core::real_t feq[Q];
    #pragma unroll
    for (int i = 0; i < Q; ++i) {
        feq[i] = compute_feq_lattice<Lattice>(i, rho, u);
    }

    // Step 2: Non-equilibrium stress Π_{αβ} = Σ_i c_{iα} c_{iβ} (f_in - f_eq)
    core::real_t Pi[3][3] = {};  // D ≤ 3; compiler will DCE unused elements
    #pragma unroll
    for (int i = 0; i < Q; ++i) {
        core::real_t f_neq = f_in[i] - feq[i];
        #pragma unroll
        for (int a = 0; a < D; ++a) {
            core::real_t ca = static_cast<core::real_t>(gpu::lattice_c<Lattice>(i, a));
            #pragma unroll
            for (int b = 0; b < D; ++b) {
                Pi[a][b] += ca * static_cast<core::real_t>(gpu::lattice_c<Lattice>(i, b)) * f_neq;
            }
        }
    }

    // Step 3: Hermite reconstruction + relaxation
    // f_neq[i] = (w_i / (2·cs⁴)) · Σ_{αβ} (c_{iα}c_{iβ} - cs²·δ_{αβ}) · Π_{αβ}
    // f_out[i] = f_eq[i] + (1 - ω) · f_neq[i]
    core::real_t one_minus_omega = core::real_t(1.0) - omega;
    core::real_t scale = core::real_t(0.5) * inv_cs4;

    #pragma unroll
    for (int i = 0; i < Q; ++i) {
        core::real_t sum = 0;
        #pragma unroll
        for (int a = 0; a < D; ++a) {
            core::real_t ca = static_cast<core::real_t>(gpu::lattice_c<Lattice>(i, a));
            #pragma unroll
            for (int b = 0; b < D; ++b) {
                core::real_t Q_ab = ca * static_cast<core::real_t>(gpu::lattice_c<Lattice>(i, b));
                if (a == b) Q_ab -= cs_sq;  // traceless Hermite tensor
                sum += Q_ab * Pi[a][b];
            }
        }
        core::real_t f_neq = gpu::lattice_w<Lattice>(i) * scale * sum;
        f_out[i] = feq[i] + one_minus_omega * f_neq;
    }
}

// ============================================================================
//  Explicit template instantiations
// ============================================================================

// BGK
template __global__ void launch_generic_collision_kernel<
    core::lattice::D2Q9, DeviceBgkRelax<core::lattice::D2Q9>>(
    core::real_t*, core::real_t*, const core::real_t*,
    const void*, uint64_t*, const core::Index*, core::Index, core::Index, int);
template __global__ void launch_generic_collision_kernel<
    core::lattice::D3Q19, DeviceBgkRelax<core::lattice::D3Q19>>(
    core::real_t*, core::real_t*, const core::real_t*,
    const void*, uint64_t*, const core::Index*, core::Index, core::Index, int);
template __global__ void launch_generic_collision_kernel<
    core::lattice::D3Q27, DeviceBgkRelax<core::lattice::D3Q27>>(
    core::real_t*, core::real_t*, const core::real_t*,
    const void*, uint64_t*, const core::Index*, core::Index, core::Index, int);

// TRT
template __global__ void launch_generic_collision_kernel<
    core::lattice::D2Q9, DeviceTrtRelax<core::lattice::D2Q9>>(
    core::real_t*, core::real_t*, const core::real_t*,
    const void*, uint64_t*, const core::Index*, core::Index, core::Index, int);
template __global__ void launch_generic_collision_kernel<
    core::lattice::D3Q19, DeviceTrtRelax<core::lattice::D3Q19>>(
    core::real_t*, core::real_t*, const core::real_t*,
    const void*, uint64_t*, const core::Index*, core::Index, core::Index, int);
template __global__ void launch_generic_collision_kernel<
    core::lattice::D3Q27, DeviceTrtRelax<core::lattice::D3Q27>>(
    core::real_t*, core::real_t*, const core::real_t*,
    const void*, uint64_t*, const core::Index*, core::Index, core::Index, int);

// MRT
template __global__ void launch_generic_collision_kernel<
    core::lattice::D2Q9, DeviceMrtRelax<core::lattice::D2Q9>>(
    core::real_t*, core::real_t*, const core::real_t*,
    const void*, uint64_t*, const core::Index*, core::Index, core::Index, int);
template __global__ void launch_generic_collision_kernel<
    core::lattice::D3Q19, DeviceMrtRelax<core::lattice::D3Q19>>(
    core::real_t*, core::real_t*, const core::real_t*,
    const void*, uint64_t*, const core::Index*, core::Index, core::Index, int);
template __global__ void launch_generic_collision_kernel<
    core::lattice::D3Q27, DeviceMrtRelax<core::lattice::D3Q27>>(
    core::real_t*, core::real_t*, const core::real_t*,
    const void*, uint64_t*, const core::Index*, core::Index, core::Index, int);

// Cumulant
template __global__ void launch_generic_collision_kernel<
    core::lattice::D2Q9, DeviceCumulantRelax<core::lattice::D2Q9>>(
    core::real_t*, core::real_t*, const core::real_t*,
    const void*, uint64_t*, const core::Index*, core::Index, core::Index, int);
template __global__ void launch_generic_collision_kernel<
    core::lattice::D3Q19, DeviceCumulantRelax<core::lattice::D3Q19>>(
    core::real_t*, core::real_t*, const core::real_t*,
    const void*, uint64_t*, const core::Index*, core::Index, core::Index, int);
template __global__ void launch_generic_collision_kernel<
    core::lattice::D3Q27, DeviceCumulantRelax<core::lattice::D3Q27>>(
    core::real_t*, core::real_t*, const core::real_t*,
    const void*, uint64_t*, const core::Index*, core::Index, core::Index, int);

// Regularized
template __global__ void launch_generic_collision_kernel<
    core::lattice::D2Q9, DeviceRegularizedRelax<core::lattice::D2Q9>>(
    core::real_t*, core::real_t*, const core::real_t*,
    const void*, uint64_t*, const core::Index*, core::Index, core::Index, int);
template __global__ void launch_generic_collision_kernel<
    core::lattice::D3Q19, DeviceRegularizedRelax<core::lattice::D3Q19>>(
    core::real_t*, core::real_t*, const core::real_t*,
    const void*, uint64_t*, const core::Index*, core::Index, core::Index, int);
template __global__ void launch_generic_collision_kernel<
    core::lattice::D3Q27, DeviceRegularizedRelax<core::lattice::D3Q27>>(
    core::real_t*, core::real_t*, const core::real_t*,
    const void*, uint64_t*, const core::Index*, core::Index, core::Index, int);

	// ============================================================================
	//  launch_gpu_collision — host-callable kernel dispatch (lattice × model)
	// ============================================================================
	//  Called from simulation.cpp (host C++).  The <<<>>> syntax requires nvcc,
	//  so this function lives in the .cu file.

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
	    // Adaptive thread count per lattice type (P3).
	    // D2Q9 has low register pressure → 128 threads/block allows more
	    // blocks per SM, improving occupancy on small domains.
	    // D3Q19/D3Q27 have 2-3× more directions → 256 threads/block
	    // balances register pressure against occupancy.
	    int threads = 256; // TODO: restore D2Q9→128 after boundary verification
	    int blocks = (static_cast<int>(N_nodes) + threads - 1) / threads;

	    #define LAUNCH(LAT, RELAX) \
	        launch_generic_collision_kernel<core::lattice::LAT, RELAX<core::lattice::LAT>> \
	            <<<blocks, threads, 0, stream>>>( \
	                d_pdfs, d_macro, d_force, d_params, d_err_mask, \
	                d_indices, N_nodes, N_stride, parity)

	    if (collision_type == "BGK") {
	        switch (lattice_tag) {
	            case LatticeTag::D2Q9:  LAUNCH(D2Q9,  DeviceBgkRelax); break;
	            case LatticeTag::D3Q19: LAUNCH(D3Q19, DeviceBgkRelax); break;
	            case LatticeTag::D3Q27: LAUNCH(D3Q27, DeviceBgkRelax); break;
	            default: OPENCAL_ERROR("launch_gpu_collision: unsupported lattice for BGK"); break;
	        }
	    } else if (collision_type == "TRT") {
	        switch (lattice_tag) {
	            case LatticeTag::D2Q9:  LAUNCH(D2Q9,  DeviceTrtRelax); break;
	            case LatticeTag::D3Q19: LAUNCH(D3Q19, DeviceTrtRelax); break;
		            case LatticeTag::D3Q27: LAUNCH(D3Q27, DeviceTrtRelax); break;
	            default: OPENCAL_ERROR("launch_gpu_collision: unsupported lattice for TRT"); break;
	        }
	    } else if (collision_type == "MRT") {
	        switch (lattice_tag) {
	            case LatticeTag::D2Q9:  LAUNCH(D2Q9,  DeviceMrtRelax); break;
	            case LatticeTag::D3Q19: LAUNCH(D3Q19, DeviceMrtRelax); break;
		            case LatticeTag::D3Q27: LAUNCH(D3Q27, DeviceMrtRelax); break;
	            default: OPENCAL_ERROR("launch_gpu_collision: unsupported lattice for MRT"); break;
	        }
	    } else if (collision_type == "Cumulant") {
	        switch (lattice_tag) {
	            case LatticeTag::D2Q9:  LAUNCH(D2Q9,  DeviceCumulantRelax); break;
	            case LatticeTag::D3Q19: LAUNCH(D3Q19, DeviceCumulantRelax); break;
		            case LatticeTag::D3Q27: LAUNCH(D3Q27, DeviceCumulantRelax); break;
	            default: OPENCAL_ERROR("launch_gpu_collision: unsupported lattice for Cumulant"); break;
	        }
	    } else if (collision_type == "Regularized") {
	        switch (lattice_tag) {
	            case LatticeTag::D2Q9:  LAUNCH(D2Q9,  DeviceRegularizedRelax); break;
	            case LatticeTag::D3Q19: LAUNCH(D3Q19, DeviceRegularizedRelax); break;
		            case LatticeTag::D3Q27: LAUNCH(D3Q27, DeviceRegularizedRelax); break;
	            default: OPENCAL_ERROR("launch_gpu_collision: unsupported lattice for Regularized"); break;
	        }
	    } else {
	        // SGS models (Smagorinsky, WALE) and unknowns → fallback BGK
	        OPENCAL_INFO("launch_gpu_collision: '", collision_type,
	                     "' not directly supported on GPU, falling back to BGK kernel");
	        switch (lattice_tag) {
	            case LatticeTag::D2Q9:  LAUNCH(D2Q9,  DeviceBgkRelax); break;
	            case LatticeTag::D3Q19: LAUNCH(D3Q19, DeviceBgkRelax); break;
	            case LatticeTag::D3Q27: LAUNCH(D3Q27, DeviceBgkRelax); break;
	            default: OPENCAL_ERROR("launch_gpu_collision: unsupported lattice for fallback"); break;
	        }
	    }

	    #undef LAUNCH

	    cudaError_t launch_err = cudaGetLastError();
	    if (launch_err != cudaSuccess) {
	        OPENCAL_ERROR("launch_gpu_collision: kernel launch failed: ", cudaGetErrorString(launch_err));
	    }
	}

} // namespace opencal::backend

#endif // OPENCAL_ENABLE_CUDA
