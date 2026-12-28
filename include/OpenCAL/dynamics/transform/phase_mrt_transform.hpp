#pragma once

// Enable abort on pressure out-of-bounds (set to 1 to activate)
#ifndef ENABLE_PRESSURE_ABORT
#define ENABLE_PRESSURE_ABORT 0
#endif
// ============================================================================
//  phase_mrt_transform.hpp — Phase-field MRT transform (D2Q9)
// ============================================================================
//
//  Moment-space collision for the ZCS phase-field model.  The transform keeps
//  the orthogonal D2Q9 moment basis and replaces the ideal-gas equilibrium
//  with the consistent-conservative one, which carries the phase-field mass
//  flux m^(φC) and the density gradient ∇ρ.
//
//  The collision is expressed as an equilibrium part plus a source part:
//    m_eq — consistent-conservative equilibrium moments;
//    m_F  — force moments, including the time derivatives of u·m^(φC) and of
//           the normal-stress projections of u⊗m^(φC).
//  relax() then evaluates a single contraction:
//    m_out = m − S·(m − m_eq) + (I − S/2)·m_F
//
//  Usage via LiftToMomentSpace:
//    using PhaseMRT = LiftToMomentSpace<BgkCollision<D2Q9>,
//                                        PhaseMrtTransform<D2Q9>>;
// ============================================================================

#include <OpenCAL/backend/gpu_dynamics.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/dynamics/channel.hpp>
#include <OpenCAL/dynamics/collision_concepts.hpp>
#include <OpenCAL/dynamics/transform/moment_transform.hpp>
#include <OpenCAL/io/logger.hpp>

namespace opencal::dynamics
{

    template <typename Lattice>
    struct PhaseMrtTransform; // forward declaration — specialise per lattice

    // ============================================================================
    //  D2Q9 特化
    // ============================================================================
    template <> struct PhaseMrtTransform<core::lattice::D2Q9>
    {
        using Lattice = core::lattice::D2Q9;
        using param_type = backend::DeviceMrtParams;
        static constexpr bool is_velocity_dependent = false;
        static constexpr int Q = 9;
        static constexpr int D = 2;

        // ── Propagated by LiftToMomentSpace → PullEngine ──
        //     zcs_macro 触发 ZCS 宏观量写出路径 (rho 来自 MacroView, j 来自 PDF)。
        static constexpr bool zcs_macro = true;

        // ── to_moments / to_populations — delegated to MomentTransform<D2Q9> ──
        //  (single source of truth for the orthogonal M / M⁻¹ matrices)

        OPENCAL_HOST_DEV static void to_moments(const core::real_t f[], core::real_t m[])
        {
            std::array<core::real_t, Q> fa, ma;
            for (int i = 0; i < Q; ++i)
                fa[i] = f[i];
            ma = dynamics::MomentTransform<Lattice>::to_moments(fa);
            for (int i = 0; i < Q; ++i)
                m[i] = ma[i];
        }

        OPENCAL_HOST_DEV static void to_populations(const core::real_t m[], core::real_t f[])
        {
            std::array<core::real_t, Q> ma, fa;
            for (int i = 0; i < Q; ++i)
                ma[i] = m[i];
            fa = dynamics::MomentTransform<Lattice>::to_populations(ma);
            for (int i = 0; i < Q; ++i)
                f[i] = fa[i];
        }

        // ═════════════════════════════════════════════════════════════════
        //  make_default_params — 推荐松弛率
        // ═════════════════════════════════════════════════════════════════
        //
        //  Moment ordering:
        //    [ρ₀, e, ε, jx, qx, jy, qy, pxx, pxy]
        //
        //  The energy modes (e, ε) and the ghost modes (qx, qy) are critically
        //  damped (s = 1).  The consistent-conservative equilibrium is recovered
        //  from the reconstructed populations, so a partially relaxed energy mode
        //  would leave an out-of-equilibrium pressure trace at the interface and
        //  feed back as an interface oscillation.  s = 1 removes that trace
        //  within one step instead of letting it accumulate.
        //  The shear modes (pxx, pxy) keep the physical viscosity through omega.
        OPENCAL_HOST_DEV static param_type make_default_params(core::real_t omega)
        {
            param_type p{};
            p.s[0] = core::real_t(0);   // ρ₀ conserved
            p.s[1] = core::real_t(1.0); // e   (energy — critical damping)
            p.s[2] = core::real_t(1.0); // ε   (energy squared — critical)
            p.s[3] = core::real_t(0);   // jx  conserved
            p.s[4] = core::real_t(1.0); // qx  (ghost — critical damping)
            p.s[5] = core::real_t(0);   // jy  conserved
            p.s[6] = core::real_t(1.0); // qy  (ghost — critical damping)
            p.s[7] = omega;             // pxx (shear)
            p.s[8] = omega;             // pxy (shear)
            return p;
        }

        /// Momentum is a conserved moment; the ZCS path applies its own force
        /// moments, so this value is only a fallback for generic composition.
        OPENCAL_HOST_DEV static core::real_t source_momentum_omega(const param_type &)
        {
            return core::real_t(0);
        }

        // ═════════════════════════════════════════════════════════════════
        //  Shear-rate interface — used by SGS wrappers
        // ═════════════════════════════════════════════════════════════════
        OPENCAL_HOST_DEV static core::real_t get_shear_tau(const param_type &p)
        {
            return core::real_t(1) / p.s[7];
        }
        OPENCAL_HOST_DEV static void modify_shear_params(param_type &p, core::real_t tau_eff)
        {
            p.s[7] = p.s[8] = core::real_t(1) / tau_eff;
        }

        // ═════════════════════════════════════════════════════════════════
        //  Inputs shared by the equilibrium and source-moment helpers
        // ═════════════════════════════════════════════════════════════════
        //
        //  The pressure reconstruction consumes the reconstructed populations
        //  and the two phase-field channels; the equilibrium and source terms
        //  both need the same guarded density and the same channel values.
        //  Keeping them in one stack value avoids re-reading the channels and
        //  guarantees that both terms see identical inputs.
        struct RelaxContext
        {
            core::real_t rho;         // guarded density
            core::real_t inv_rho;     // 1 / guarded density
            core::real_t pressure;    // consistent-conservative pressure
            core::real_t m_phi_c[D];  // m^(φC)
            core::real_t grad_rho[D]; // ∇ρ
        };

        // ═════════════════════════════════════════════════════════════════
        //  compute_pressure — reconstruct f, read channels, recover p
        // ═════════════════════════════════════════════════════════════════
        //
        //  The pressure is not an independent variable: it is recovered from the
        //  non-conserved part of the reconstructed populations so that the
        //  equilibrium stays consistent with the discrete density.  For the
        //  D2Q9 rest weight w0 and H = 0 (BGK limit, Δt = 1):
        //
        //    sum_nonzero = Σ_{i≠0} f_i
        //    s0          = -w0 (ρ|u|² + m^(φC)·u) / (2 c_s²)
        //    bracket     = sum_nonzero + (1/2) u·∇ρ + s0
        //    p           = c_s² / (1 - w0) · bracket
        //
        //  s0 removes the velocity-dependent part that the equilibrium rest
        //  population contributes, so the reconstructed pressure reflects the
        //  non-conserved moments rather than the raw population sum; the 1/2
        //  term is the half-step density-gradient correction.
        OPENCAL_HOST_DEV static RelaxContext compute_pressure(const core::real_t m[],
                                                              core::real_t rho,
                                                              const core::real_t u[],
                                                              core::Index idx,
                                                              const ChannelStorage *channels)
        {
            const core::real_t cs2 = Lattice::cs_sq;

            RelaxContext ctx{};

            // ── Reconstruct f_in to compute pressure ──
            core::real_t f[Q];
            to_populations(m, f);

            // ── Read m^(φC) and ∇ρ from ChannelStorage ──
            if (channels)
            {
#pragma unroll
                for (int d = 0; d < D; ++d)
                {
                    const core::real_t *ptr = channels->in_ptr<channel::MPhiC<Lattice::D>>(d);
                    if (ptr)
                    {
                        core::real_t val = ptr[idx];
                        if (std::isnan(val))
                            val = core::real_t(0);
                        ctx.m_phi_c[d] = val;
                    }
                }
#pragma unroll
                for (int d = 0; d < D; ++d)
                {
                    const core::real_t *ptr = channels->in_ptr<channel::GradRho<Lattice::D>>(d);
                    if (ptr)
                    {
                        core::real_t val = ptr[idx];
                        if (std::isnan(val))
                            val = core::real_t(0);
                        ctx.grad_rho[d] = val;
                    }
                }
            }

            // ── Reconstruct physical velocity j/rho ──
            core::real_t jx = core::real_t(0), jy = core::real_t(0);
#pragma unroll
            for (int i = 0; i < Q; ++i)
            {
                jx += f[i] * static_cast<core::real_t>(Lattice::c_at(i, 0));
                jy += f[i] * static_cast<core::real_t>(Lattice::c_at(i, 1));
            }

            // ── Guard ρ: prevent division by zero / negative density ──
            const core::real_t rho_min = core::real_t(1e-4);
            if (rho < rho_min)
            {
                OPENCAL_WARN("rho too small ({}) → clamping to {}", rho, rho_min);
                rho = rho_min;
            }
            if (std::isnan(rho) || std::isinf(rho))
            {
                OPENCAL_WARN("rho is NaN/inf → resetting to 1.0");
                rho = core::real_t(1.0);
            }

            const core::real_t inv_rho = core::real_t(1) / rho;
            core::real_t u_phys_x = jx * inv_rho;
            core::real_t u_phys_y = jy * inv_rho;

            // ── Guard u_phys against NaN/inf from corrupted j ──
            if (std::isnan(u_phys_x) || std::isinf(u_phys_x))
            {
                OPENCAL_WARN("u_phys_x invalid ({}) → resetting to 0", u_phys_x);
                u_phys_x = core::real_t(0);
            }
            if (std::isnan(u_phys_y) || std::isinf(u_phys_y))
            {
                OPENCAL_WARN("u_phys_y invalid ({}) → resetting to 0", u_phys_y);
                u_phys_y = core::real_t(0);
            }

            core::real_t sum_nonzero = core::real_t(0);
#pragma unroll
            for (int i = 1; i < Q; ++i)
                sum_nonzero += f[i];

            const core::real_t u_dot_grad_rho =
                u_phys_x * ctx.grad_rho[0] + u_phys_y * ctx.grad_rho[1];

            // s_0 = -w_0 (ρ|u|² + m^(φC)·u) / (2c_s²)
            const core::real_t w0 = Lattice::w_at(0);
            const core::real_t u2 = u_phys_x * u_phys_x + u_phys_y * u_phys_y;
            const core::real_t m_dot_u = ctx.m_phi_c[0] * u_phys_x + ctx.m_phi_c[1] * u_phys_y;
            const core::real_t s0 = -w0 * (rho * u2 + m_dot_u) / (core::real_t(2) * cs2);

            const core::real_t half_plus_H = core::real_t(0.5); // H=0
            core::real_t bracket = sum_nonzero + half_plus_H * u_dot_grad_rho + s0;
            // ---- Safety clamps -------------------------------------------------
            if (std::isnan(bracket) || std::isinf(bracket) || std::abs(bracket) > core::real_t(1e3))
            {
                OPENCAL_WARN("Bracket out of range ({}) → resetting to 0. "
                             "rho={}, j=[{},{}], sum_nonzero={}, u·∇ρ={}, s0={}",
                             bracket, rho, jx, jy, sum_nonzero, u_dot_grad_rho, s0);
                bracket = core::real_t(0);
            }
            core::real_t pressure = cs2 / (core::real_t(1) - w0) * bracket;
            // Clamp pressure to a reasonable interval
            const core::real_t p_min = core::real_t(-1.0);
            const core::real_t p_max = core::real_t(1.0);
            if (pressure < p_min || pressure > p_max)
            {
                OPENCAL_WARN("Pressure out of bounds ({}) → clamping to [{}, {}]", pressure, p_min,
                             p_max);
#if ENABLE_PRESSURE_ABORT
                OPENCAL_ERROR("Pressure out of bounds critical abort. pressure={}, rho={}, ux={}, "
                              "uy={}, mx={}, my={}, grad_rho=[{},{}], u·∇ρ={}, s0={}",
                              pressure, rho, u[0], u[1], ctx.m_phi_c[0], ctx.m_phi_c[1],
                              ctx.grad_rho[0], ctx.grad_rho[1], u_dot_grad_rho, s0);
                std::exit(EXIT_FAILURE);
#else
                pressure = std::clamp(pressure, p_min, p_max);
#endif
            }
            // A non-finite pressure cannot be relaxed away; stop at the source
            // instead of letting NaN propagate into the PDF field.
            if (std::isnan(pressure) || std::isinf(pressure))
            {
                OPENCAL_ERROR("Pressure became invalid ({}). rho={}, ux={}, uy={}, mx={}, my={}, "
                              "grad_rho=[{},{}], u·∇ρ={}, s0={}",
                              pressure, rho, u[0], u[1], ctx.m_phi_c[0], ctx.m_phi_c[1],
                              ctx.grad_rho[0], ctx.grad_rho[1], u_dot_grad_rho, s0);
                std::exit(EXIT_FAILURE);
            }

            ctx.rho = rho;
            ctx.inv_rho = inv_rho;
            ctx.pressure = pressure;
            return ctx;
        }

        // ═════════════════════════════════════════════════════════════════
        //  compute_equilibrium_moments — m_eq
        // ═════════════════════════════════════════════════════════════════
        //
        //  Notation: u = (ux, uy), m^(φC) = (mx, my), c = lattice speed.
        //
        //  m_eq[0] is the conserved reference density m[0], not the local ρ.
        //  Σg_i = ρ₀ is the invariant of the consistent-conservative
        //  formulation, so relaxing against ρ would inject a spurious
        //  (ρ − ρ₀) non-equilibrium term at every step.  With s[0] = 0 the
        //  equilibrium value of that moment never enters the collision; only
        //  the source term changes m[0].
        OPENCAL_HOST_DEV static void compute_equilibrium_moments(const core::real_t m[],
                                                                 const core::real_t u[],
                                                                 const RelaxContext &ctx,
                                                                 core::real_t m_eq[])
        {
            const core::real_t c2 = core::real_t(3) * Lattice::cs_sq;
            const core::real_t pressure = ctx.pressure;

            core::real_t ux = u[0], uy = u[1];
            const core::real_t mx = ctx.m_phi_c[0], my = ctx.m_phi_c[1];

            // ── Guard u (collision velocity) against NaN/inf ──
            if (std::isnan(ux) || std::isinf(ux))
                ux = core::real_t(0);
            if (std::isnan(uy) || std::isinf(uy))
                uy = core::real_t(0);

            const core::real_t rho_u2 = ctx.rho * (ux * ux + uy * uy);
            const core::real_t u_dot_m = ux * mx + uy * my;

            // c = 1 in lattice units → ρu/c = ρu, c_inv = 1
            m_eq[0] = m[0]; // ρ₀ (constant reference density = m[0])
            m_eq[1] =
                -core::real_t(4) * m[0] + (core::real_t(6) * pressure + core::real_t(3) * rho_u2 +
                                           core::real_t(3) * u_dot_m) /
                                              c2;
            m_eq[2] =
                core::real_t(4) * m[0] - (core::real_t(9) * pressure + core::real_t(3) * rho_u2 +
                                          core::real_t(3) * u_dot_m) /
                                             c2;
            m_eq[3] = ctx.rho * ux;
            m_eq[4] = -ctx.rho * ux;
            m_eq[5] = ctx.rho * uy;
            m_eq[6] = -ctx.rho * uy;
            m_eq[7] = (ux * mx - uy * my + ctx.rho * (ux * ux - uy * uy)) / c2;
            m_eq[8] =
                (ux * my + uy * mx + core::real_t(2) * ctx.rho * ux * uy) / (core::real_t(2) * c2);
        }

        // ═════════════════════════════════════════════════════════════════
        //  compute_source_moments — m_F
        // ═════════════════════════════════════════════════════════════════
        //
        //  The mass-flux and stress modes require the time derivative of
        //  u·m^(φC) and of the normal-stress projections of u⊗m^(φC).
        //  At leading order the density and m^(φC) are constant in time, so
        //    ∂_t(u·m^(φC))          ≈ (F·m^(φC)) / ρ
        //    ∂_t(u m_x^φC − v m_y^φC) ≈ (Fx m_x^φC − Fy m_y^φC) / ρ
        //    ∂_t(u m_y^φC + v m_x^φC) ≈ (Fx m_y^φC + Fy m_x^φC) / ρ
        //  These derivatives enter the energy and normal-stress source moments
        //  alongside the direct u·F and u⊗F contributions; omitting them would
        //  make the force response inconsistent with the mass-flux transport.
        OPENCAL_HOST_DEV static void compute_source_moments(const core::real_t u[],
                                                            const core::real_t force[],
                                                            const RelaxContext &ctx,
                                                            core::real_t m_F[])
        {
            const core::real_t c2 = core::real_t(3) * Lattice::cs_sq;
            const core::real_t inv_rho = ctx.inv_rho;

            core::real_t ux = u[0], uy = u[1];
            const core::real_t mx = ctx.m_phi_c[0], my = ctx.m_phi_c[1];
            if (std::isnan(ux) || std::isinf(ux))
                ux = core::real_t(0);
            if (std::isnan(uy) || std::isinf(uy))
                uy = core::real_t(0);

            const core::real_t Fx = force[0], Fy = force[1];

            const core::real_t u_dot_F = ux * Fx + uy * Fy;
            const core::real_t u_dot_grad = ux * ctx.grad_rho[0] + uy * ctx.grad_rho[1];

            const core::real_t F_dot_m = Fx * mx + Fy * my;
            const core::real_t dt_u_dot_m = F_dot_m * inv_rho;

            const core::real_t dt_pxx_m = (Fx * mx - Fy * my) * inv_rho;
            const core::real_t dt_pxy_m = (Fx * my + Fy * mx) * inv_rho;

            m_F[0] = u_dot_grad;
            // m_F[1] = [3∂_t(u·m^(φC)) + 6u·F] / c²
            m_F[1] = (core::real_t(3) * dt_u_dot_m + core::real_t(6) * u_dot_F) / c2;
            // m_F[2] = -u·∇ρ - [3∂_t(u·m^(φC)) + 6u·F] / c²
            m_F[2] = -u_dot_grad - (core::real_t(3) * dt_u_dot_m + core::real_t(6) * u_dot_F) / c2;
            m_F[3] = Fx; // c_inv = 1 in lattice units
            m_F[4] = -Fx;
            m_F[5] = Fy;
            m_F[6] = -Fy;
            // m_F[7] = (2/3)(u∂_xρ − v∂_yρ) + [2(uFx−vFy) + ∂_t(um_x^φC−vm_y^φC)] / c²
            m_F[7] =
                core::real_t(2) / core::real_t(3) * (ux * ctx.grad_rho[0] - uy * ctx.grad_rho[1]) +
                (core::real_t(2) * (ux * Fx - uy * Fy) + dt_pxx_m) / c2;
            // m_F[8] = (1/3)(u∂_yρ + v∂_xρ) + [2(uFy+vFx) + ∂_t(um_y^φC+vm_x^φC)] / (2c²)
            m_F[8] =
                core::real_t(1) / core::real_t(3) * (ux * ctx.grad_rho[1] + uy * ctx.grad_rho[0]) +
                (core::real_t(2) * (ux * Fy + uy * Fx) + dt_pxy_m) / (core::real_t(2) * c2);
        }

        // ═════════════════════════════════════════════════════════════════
        //  relax — equilibrium + source, then one relaxation contraction
        // ═════════════════════════════════════════════════════════════════
        //
        //  Receives raw moments m = M · f_in plus the collision context.
        //  The helper functions own the reconstruction of the consistent-
        //  conservative pressure, the equilibrium moments, and the force
        //  moments; this function only applies
        //    m_out = m − S·(m − m_eq) + (I − S/2)·m_F
        //  and rejects non-finite results.
        OPENCAL_HOST_DEV static void relax(const core::real_t m[], core::real_t rho,
                                           const core::real_t u[], const core::real_t force[],
                                           const param_type &p, core::real_t m_out[],
                                           core::Index idx, const ChannelStorage *channels)
        {
            const RelaxContext ctx = compute_pressure(m, rho, u, idx, channels);

            core::real_t m_eq[Q];
            compute_equilibrium_moments(m, u, ctx, m_eq);

            core::real_t m_F[Q];
            compute_source_moments(u, force, ctx, m_F);

// ── Moment-space collision ──
#pragma unroll
            for (int k = 0; k < Q; ++k)
            {
                core::real_t df = m[k] - m_eq[k];
                core::real_t half_factor = core::real_t(1) - core::real_t(0.5) * p.s[k];
                m_out[k] = m[k] - p.s[k] * df + half_factor * m_F[k];
            }

// ── Post-relaxation safety: clamp m_out to prevent NaN/inf ──
//     propagation through to_populations into the PDF field.
#pragma unroll
            for (int k = 0; k < Q; ++k)
            {
                if (std::isnan(m_out[k]) || std::isinf(m_out[k]))
                {
                    OPENCAL_WARN("m_out[{}] is NaN/inf → resetting to m[{}]", k, k);
                    m_out[k] = m[k];
                }
                // Clamp extreme moment values that would overflow to_populations
                if (std::abs(m_out[k]) > core::real_t(1e6))
                {
                    m_out[k] = std::clamp(m_out[k], core::real_t(-1e6), core::real_t(1e6));
                }
            }
        }
    };

} // namespace opencal::dynamics
