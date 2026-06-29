#pragma once

// Enable abort on pressure out-of-bounds (set to 1 to activate)
#ifndef ENABLE_PRESSURE_ABORT
#define ENABLE_PRESSURE_ABORT 0
#endif
// ============================================================================
//  phase_mrt_transform.hpp — Phase-field MRT Transform (D2Q9)
// ============================================================================
//
//  Reference: Zhan, Chai, Shi (2022), arXiv:2111.00847v1, Appendix D
//
//  Provides an extended_relax method that computes the ZCS consistent-
//  conservative equilibrium moments m_g^eq (Eq. MgMF1, manuscript.tex:867)
//  and force moments m_F, then relaxes in moment space with independent
//  rates per moment (s_g^k).
//
//  This Transform uses the same Lallemand & Luo (2000) orthogonal M matrix
//  as MrtTransform<D2Q9>.  The to_moments / to_populations are identical.
//
//  Usage via LiftToMomentSpace:
//    using PhaseMRT = LiftToMomentSpace<BgkCollision<D2Q9>,
//                                        PhaseMrtTransform<D2Q9>>;
// ============================================================================

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/backend/gpu_dynamics.hpp>
#include <OpenCAL/dynamics/collision_concepts.hpp>
#include <OpenCAL/dynamics/extra_data_view.hpp>
#include <OpenCAL/dynamics/extra_data_handles.hpp>
#include <OpenCAL/io/logger.hpp>

namespace opencal::dynamics {

template <typename Lattice>
struct PhaseMrtTransform;  // forward declaration — specialise per lattice

// ============================================================================
//  D2Q9 特化
// ============================================================================
template <>
struct PhaseMrtTransform<core::lattice::D2Q9> {
    using Lattice = core::lattice::D2Q9;
    using param_type = backend::DeviceMrtParams;
    static constexpr bool is_velocity_dependent = false;
    static constexpr int Q = 9;
    static constexpr int D = 2;

    // ── Propagated by LiftToMomentSpace → ComposedDynamics ──
    //     Zcs-variant triggers the ZCS macro-compute path (rho from
    //     MacroView, j from PDF).
    static constexpr ForceVariant force_variant = ForceVariant::Zcs;

    // ═════════════════════════════════════════════════════════════════
    //  to_moments / to_populations — same M / M⁻¹ as MrtTransform<D2Q9>
    // ═════════════════════════════════════════════════════════════════

    OPENCAL_HOST_DEV static void to_moments(const core::real_t f[],
                                             core::real_t m[]) {
        m[0]=f[0]+f[1]+f[2]+f[3]+f[4]+f[5]+f[6]+f[7]+f[8];
        m[1]=-4*f[0]-f[1]-f[2]-f[3]-f[4]+2*(f[5]+f[6]+f[7]+f[8]);
        m[2]=4*f[0]-2*(f[1]+f[2]+f[3]+f[4])+(f[5]+f[6]+f[7]+f[8]);
        m[3]=f[1]-f[3]+f[5]-f[6]-f[7]+f[8];
        m[4]=-2*(f[1]-f[3])+f[5]-f[6]-f[7]+f[8];
        m[5]=f[2]-f[4]+f[5]+f[6]-f[7]-f[8];
        m[6]=-2*(f[2]-f[4])+f[5]+f[6]-f[7]-f[8];
        m[7]=f[1]+f[3]-f[2]-f[4];
        m[8]=f[5]-f[6]+f[7]-f[8];
    }

    OPENCAL_HOST_DEV static void to_populations(const core::real_t m[],
                                                 core::real_t f[]) {
        f[0]=(m[0]-m[1]+m[2])/9.0;
        f[1]=m[0]/9-m[1]/36-m[2]/18+m[3]/6-m[4]/6+m[7]/4;
        f[2]=m[0]/9-m[1]/36-m[2]/18+m[5]/6-m[6]/6-m[7]/4;
        f[3]=m[0]/9-m[1]/36-m[2]/18-m[3]/6+m[4]/6+m[7]/4;
        f[4]=m[0]/9-m[1]/36-m[2]/18-m[5]/6+m[6]/6-m[7]/4;
        f[5]=m[0]/9+m[1]/18+m[2]/36+m[3]/6+m[4]/12+m[5]/6+m[6]/12+m[8]/4;
        f[6]=m[0]/9+m[1]/18+m[2]/36-m[3]/6-m[4]/12+m[5]/6+m[6]/12-m[8]/4;
        f[7]=m[0]/9+m[1]/18+m[2]/36-m[3]/6-m[4]/12-m[5]/6-m[6]/12+m[8]/4;
        f[8]=m[0]/9+m[1]/18+m[2]/36+m[3]/6+m[4]/12-m[5]/6-m[6]/12-m[8]/4;
    }

    // ═════════════════════════════════════════════════════════════════
    //  make_default_params — 论文推荐的 s_g^k
    // ═════════════════════════════════════════════════════════════════
    //
    //  Moment ordering (Lallemand & Luo 2000):
    //    [ρ₀, e, ε, jx, qx, jy, qy, pxx, pxy]
    //
    //  s[4], s[6] (ghost modes qx, qy) are the key stability knobs:
    //  set to 1.8 to damp high-order oscillations at the interface.
    OPENCAL_HOST_DEV static param_type make_default_params(core::real_t omega) {
        // ── Stability-optimized relaxation rates for ZCS multiphase ──
        // Energy modes (e, ε) at critical damping (s=1.0) prevent
        // pressure oscillation overshoot from the ZCS equilibrium mismatch.
        // Ghost modes (qx, qy) at s=1.0 avoid amplifying interface waves.
        // Shear modes (pxx, pxy) use omega for physical viscosity.
        param_type p{};
        p.s[0] = core::real_t(0);               // ρ₀ conserved
        p.s[1] = core::real_t(1.0);             // e   (energy — critical damping)
        p.s[2] = core::real_t(1.0);             // ε   (energy squared — critical)
        p.s[3] = core::real_t(0);               // jx  conserved
        p.s[4] = core::real_t(1.0);             // qx  (ghost — critical damping)
        p.s[5] = core::real_t(0);               // jy  conserved
        p.s[6] = core::real_t(1.0);             // qy  (ghost — critical damping)
        p.s[7] = omega;                         // pxx (shear)
        p.s[8] = omega;                         // pxy (shear)
        return p;
    }

    // ═════════════════════════════════════════════════════════════════
    //  Shear-aware interface (for potential AddSGS wrapping)
    // ═════════════════════════════════════════════════════════════════
    OPENCAL_HOST_DEV static core::real_t get_shear_tau(const param_type& p) {
        return core::real_t(1) / p.s[7];
    }
    OPENCAL_HOST_DEV static void modify_shear_params(param_type& p,
                                                      core::real_t tau_eff) {
        p.s[7] = p.s[8] = core::real_t(1) / tau_eff;
    }

    // ═════════════════════════════════════════════════════════════════
    //  extended_relax — ZCS equilibrium + force + relaxation in one pass
    // ═════════════════════════════════════════════════════════════════
    //
    //  Receives raw moments m = M · f_in, plus all collision context.
    //  The method:
    //    1. Reconstructs f_in from m (for pressure)
    //    2. Reads m^(φC), ∇ρ from ExtraDataView
    //    3. Computes pressure p (ZCS formula, Eq. 328)
    //    4. Computes equilibrium moments m_eq (Eq. MgMF1, line 867)
    //    5. Computes force moments m_F  (Eq. MgMF1, line 878, Remark 3)
    //    6. Relaxes:  m_out = m - S·(m - m_eq) + (I - S/2)·m_F
    OPENCAL_HOST_DEV static void extended_relax(
        const core::real_t m[],
        core::real_t rho,
        const core::real_t u[],
        const core::real_t force[],
        const param_type& p,
        core::real_t m_out[],
        [[maybe_unused]] core::Index idx,
        const ExtraDataView* extra)
    {
        core::real_t cs2 = Lattice::cs_sq;
        // For D2Q9 in lattice units: c = Δx/Δt = 1, c² = 3·c_s²
        core::real_t c2 = core::real_t(3) * cs2;   // c²

        // ── 1. Reconstruct f_in to compute pressure ──
        core::real_t f[Q];
        to_populations(m, f);

        // ── 2. Read m^(φC) and ∇ρ from ExtraDataView ──
        core::real_t m_phi_c[D] = {};
        core::real_t grad_rho[D] = {};
        if (extra) {
            #pragma unroll
for (int d = 0; d < D; ++d) {
    const core::real_t* ptr = extra->scalar_in_ptr(
        extra_handles::M_PHI_C + d);
    if (ptr) {
        core::real_t val = ptr[idx];
        if (std::isnan(val)) val = core::real_t(0);
        m_phi_c[d] = val;
    }
}
#pragma unroll
for (int d = 0; d < D; ++d) {
    const core::real_t* ptr = extra->scalar_in_ptr(
        extra_handles::GRAD_RHO + d);
    if (ptr) {
        core::real_t val = ptr[idx];
        if (std::isnan(val)) val = core::real_t(0);
        grad_rho[d] = val;
    }
}
        }

        // ── 3. Compute pressure (ZCS Eq. 328, H=0, Δt=1) ──
        //     Reconstruct physical velocity j/rho
        core::real_t jx = core::real_t(0), jy = core::real_t(0);
        #pragma unroll
        for (int i = 0; i < Q; ++i) {
            jx += f[i] * static_cast<core::real_t>(Lattice::c_at(i, 0));
            jy += f[i] * static_cast<core::real_t>(Lattice::c_at(i, 1));
        }

        // ── Guard ρ: prevent division by zero / negative density ──
        const core::real_t rho_min = core::real_t(1e-4);
        if (rho < rho_min) {
            OPENCAL_WARN("rho too small ({}) → clamping to {}", rho, rho_min);
            rho = rho_min;
        }
        if (std::isnan(rho) || std::isinf(rho)) {
            OPENCAL_WARN("rho is NaN/inf → resetting to 1.0");
            rho = core::real_t(1.0);
        }

        core::real_t inv_rho = core::real_t(1) / rho;
        core::real_t u_phys_x = jx * inv_rho;
        core::real_t u_phys_y = jy * inv_rho;

        // ── Guard u_phys against NaN/inf from corrupted j ──
        if (std::isnan(u_phys_x) || std::isinf(u_phys_x)) {
            OPENCAL_WARN("u_phys_x invalid ({}) → resetting to 0", u_phys_x);
            u_phys_x = core::real_t(0);
        }
        if (std::isnan(u_phys_y) || std::isinf(u_phys_y)) {
            OPENCAL_WARN("u_phys_y invalid ({}) → resetting to 0", u_phys_y);
            u_phys_y = core::real_t(0);
        }

        core::real_t sum_nonzero = core::real_t(0);
        #pragma unroll
        for (int i = 1; i < Q; ++i) sum_nonzero += f[i];

        core::real_t u_dot_grad_rho =
            u_phys_x * grad_rho[0] + u_phys_y * grad_rho[1];

        // s_0 = -w_0 (ρ|u|² + m^(φC)·u) / (2c_s²)
        core::real_t w0 = Lattice::w_at(0);
        core::real_t u2 = u_phys_x * u_phys_x + u_phys_y * u_phys_y;
        core::real_t m_dot_u = m_phi_c[0] * u_phys_x
                             + m_phi_c[1] * u_phys_y;
        core::real_t s0 = -w0 * (rho * u2 + m_dot_u)
                         / (core::real_t(2) * cs2);

        core::real_t half_plus_H = core::real_t(0.5);  // H=0 (BGK limit)
        core::real_t bracket = sum_nonzero
                             + half_plus_H * u_dot_grad_rho + s0;
        // ---- Safety clamps -------------------------------------------------
        if (std::isnan(bracket) || std::isinf(bracket) || std::abs(bracket) > core::real_t(1e3)) {
            OPENCAL_WARN("Bracket out of range ({}) → resetting to 0. "
                         "rho={}, j=[{},{}], sum_nonzero={}, u·∇ρ={}, s0={}",
                         bracket, rho, jx, jy, sum_nonzero, u_dot_grad_rho, s0);
            bracket = core::real_t(0);
        }
        core::real_t pressure = cs2 / (core::real_t(1) - w0) * bracket;
        // Clamp pressure to a reasonable interval
        const core::real_t p_min = core::real_t(-1.0);
        const core::real_t p_max = core::real_t( 1.0);
        if (pressure < p_min || pressure > p_max) {
            OPENCAL_WARN("Pressure out of bounds ({}) → clamping to [{}, {}]",
                         pressure, p_min, p_max);
#if ENABLE_PRESSURE_ABORT
            OPENCAL_ERROR("Pressure out of bounds critical abort. pressure={}, rho={}, ux={}, uy={}, mx={}, my={}, grad_rho=[{},{}], u·∇ρ={}, s0={}",
                         pressure, rho, u[0], u[1], m_phi_c[0], m_phi_c[1], grad_rho[0], grad_rho[1], u_dot_grad_rho, s0);
            std::exit(EXIT_FAILURE);
#else
            pressure = std::clamp(pressure, p_min, p_max);
#endif
        }
        // Early abort on first NaN/inf to pinpoint failure
        if (std::isnan(pressure) || std::isinf(pressure)) {
            OPENCAL_ERROR("Pressure became invalid ({}). rho={}, ux={}, uy={}, mx={}, my={}, grad_rho=[{},{}], u·∇ρ={}, s0={}",
                         pressure, rho, u[0], u[1], m_phi_c[0], m_phi_c[1], grad_rho[0], grad_rho[1], u_dot_grad_rho, s0);
            std::exit(EXIT_FAILURE);
        }
        // OPENCAL_DEBUG("Pressure: {}", pressure);  // disabled: too verbose


        // ── 4. Equilibrium moments m_eq (Eq. MgMF1, line 867) ──
        //     Notation: u = (u, v), m^(φC) = (mx, my), c = lattice speed
        core::real_t ux = u[0], uy = u[1];
        core::real_t mx = m_phi_c[0], my = m_phi_c[1];

        // ── Guard u (collision velocity) against NaN/inf ──
        if (std::isnan(ux) || std::isinf(ux)) ux = core::real_t(0);
        if (std::isnan(uy) || std::isinf(uy)) uy = core::real_t(0);

        core::real_t rho_u2 = rho * (ux * ux + uy * uy);
        core::real_t u_dot_m = ux * mx + uy * my;

        // Bug #1 FIX: m_eq[0] must be rho_0 = m[0] (constant reference density),
        // NOT the physical rho. In ZCS, sum(g_i) = rho_0 is a conserved invariant.
        // Using m_eq[0] = rho would accumulate (rho - rho_0) + u·∇ρ drift every step.
        // Since s[0]=0 (conserved), the only effect of m_eq[0] is through the force:
        //   m_out[0] = m[0] - 0*(m[0]-m_eq[0]) + (1-0)*m_F[0] = m[0] + u·∇ρ
        // Setting m_eq[0] = m[0] avoids the spurious (rho - rho_0) non-equilibrium term.
        // c = 1 in LB units → ρu/c = ρu, c_inv = 1
        m_out[0] = m[0];  // ρ₀ (constant reference density = m[0] in ZCS)
        m_out[1] = -core::real_t(4) * m[0]
                 + (core::real_t(6) * pressure
                    + core::real_t(3) * rho_u2
                    + core::real_t(3) * u_dot_m) / c2;
        m_out[2] = core::real_t(4) * m[0]
                 - (core::real_t(9) * pressure
                    + core::real_t(3) * rho_u2
                    + core::real_t(3) * u_dot_m) / c2;
        m_out[3] = rho * ux;
        m_out[4] = -rho * ux;
        m_out[5] = rho * uy;
        m_out[6] = -rho * uy;
        m_out[7] = (ux * mx - uy * my
                   + rho * (ux * ux - uy * uy)) / c2;
        m_out[8] = (ux * my + uy * mx
                   + core::real_t(2) * rho * ux * uy)
                  / (core::real_t(2) * c2);

        // Save m_eq for the relaxation step
        core::real_t m_eq[Q];
        #pragma unroll
        for (int k = 0; k < Q; ++k) m_eq[k] = m_out[k];

        // ── 5. Force moments m_F (Eq. MgMF1, line 878, Remark 3) ──
        //     Remark 3 "second way": M_2F ≈ uF + Fu (O(Ma·Δt + Ma²) error).
        //
        //     Bug #2 FIX: m_F[1,2] include ∂_t(u·m^φC) term from Eq. MgMF1 line 880:
        //       m_F[1] = [3∂_t(u·m^φC) + 6u·F] / c²
        //     Using Appendix B Remark 3 approximation:
        //       ∂_t(u·m^φC) ≈ (F/ρ)·m^φC  (since ∂_tρ≈0, ∂_t(m^φC)≈0 at leading order)
        //     So: 3∂_t(u·m^φC)/c² ≈ 3*(F·m^φC/ρ)/c²
        //
        //     Bug #3 FIX: m_F[7,8] include ∂_t(u m_x^φC - v m_y^φC) and similar:
        //       ∂_t(u m_α^φC) ≈ F_x m_α^φC/ρ  (Remark 3 approximation)
        core::real_t Fx = force[0], Fy = force[1];

        core::real_t u_dot_F = ux * Fx + uy * Fy;
        core::real_t u_dot_grad = ux * grad_rho[0] + uy * grad_rho[1];

        // ∂_t(u·m^φC) ≈ F·m^φC/ρ  (Remark 3 / Appendix B)
        // Note: inv_rho = 1/rho already defined above (line ~182)
        core::real_t F_dot_m = Fx * mx + Fy * my;
        core::real_t dt_u_dot_m = F_dot_m * inv_rho;  // ≈ ∂_t(u·m^φC)

        // ∂_t(u m_x^φC - v m_y^φC) ≈ Fx*mx/ρ - Fy*my/ρ
        core::real_t dt_pxx_m = (Fx * mx - Fy * my) * inv_rho;
        // ∂_t(u m_y^φC + v m_x^φC) ≈ Fx*my/ρ + Fy*mx/ρ
        core::real_t dt_pxy_m = (Fx * my + Fy * mx) * inv_rho;

        core::real_t m_F[Q];
        m_F[0] = u_dot_grad;
        // m_F[1] = [3∂_t(u·m^φC) + 6u·F] / c²  (Eq. MgMF1 line 880)
        m_F[1] = (core::real_t(3) * dt_u_dot_m
                  + core::real_t(6) * u_dot_F) / c2;
        // m_F[2] = -u·∇ρ - [3∂_t(u·m^φC) + 6u·F] / c²
        m_F[2] = -u_dot_grad
               - (core::real_t(3) * dt_u_dot_m
                  + core::real_t(6) * u_dot_F) / c2;
        m_F[3] = Fx;   // c_inv = 1 in LB units
        m_F[4] = -Fx;
        m_F[5] = Fy;
        m_F[6] = -Fy;
        // m_F[7] = (2/3)(u∂_xρ - v∂_yρ) + [2(uFx-vFy) + ∂_t(um_x^φC-vm_y^φC)] / c²
        m_F[7] = core::real_t(2) / core::real_t(3)
               * (ux * grad_rho[0] - uy * grad_rho[1])
               + (core::real_t(2) * (ux * Fx - uy * Fy)
                  + dt_pxx_m) / c2;
        // m_F[8] = (1/3)(u∂_yρ + v∂_xρ) + [2(uFy+vFx) + ∂_t(um_y^φC+vm_x^φC)] / (2c²)
        m_F[8] = core::real_t(1) / core::real_t(3)
               * (ux * grad_rho[1] + uy * grad_rho[0])
               + (core::real_t(2) * (ux * Fy + uy * Fx)
                  + dt_pxy_m)
                 / (core::real_t(2) * c2);

        // ── 6. Moment-space collision ──
        //     m_out[k] = m[k] - s[k]·(m[k] - m_eq[k])
        //              + (1 - s[k]/2)·m_F[k]
        #pragma unroll
        for (int k = 0; k < Q; ++k) {
            core::real_t df = m[k] - m_eq[k];
            core::real_t half_factor = core::real_t(1)
                                     - core::real_t(0.5) * p.s[k];
            m_out[k] = m[k] - p.s[k] * df + half_factor * m_F[k];
        }

        // ── Post-relaxation safety: clamp m_out to prevent NaN/inf ──
        //     propagation through to_populations into the PDF field.
        #pragma unroll
        for (int k = 0; k < Q; ++k) {
            if (std::isnan(m_out[k]) || std::isinf(m_out[k])) {
                OPENCAL_WARN("m_out[{}] is NaN/inf → resetting to m[{}]", k, k);
                m_out[k] = m[k];
            }
            // Clamp extreme moment values that would overflow to_populations
            if (std::abs(m_out[k]) > core::real_t(1e6)) {
                m_out[k] = std::clamp(m_out[k],
                                      core::real_t(-1e6),
                                      core::real_t( 1e6));
            }
        }
    }
};

} // namespace opencal::dynamics
