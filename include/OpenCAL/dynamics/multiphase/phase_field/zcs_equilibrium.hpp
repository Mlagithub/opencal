#pragma once
// ============================================================================
//  zcs_equilibrium.hpp — ZCS consistent-conservative equilibrium (Eq 178-183)
// ============================================================================
//
//  Reference: Zhan, Chai, Shi (2022), Phys. Rev. E / arXiv:2111.00847v1
//
//  The ZCS equilibrium differs from the standard compressible BGK equilibrium:
//
//    g_i^eq = α_i(p) + s_i(φ, u)           (Eq 178)
//
//    i = 0:  α_0 = (ω_0 - 1)·p/c_s² + ρ_0
//            s_0 = -ω_0·(ρ|u|² + m^(φC)·u) / (2c_s²)
//
//    i ≠ 0:  α_i = ω_i·p/c_s²
//            s_i = ω_i·[c_i·(ρu)/c_s²
//                      + (ρuu + m^(φC)u):(c_i c_i - c_s² I)/(2c_s⁴)]
//
//  The key difference from standard equilibrium: decoupled pressure α_i(p)
//  replaces w_i·ρ, and the second moment includes the m^(φC)·u correction.
//
//  Usage (via ZcsBgkCollision):
//    real_t feq = ZcsEquilibrium<L>::compute(i, rho, p, u, m_phi_c);
// ============================================================================

#include <OpenCAL/core/lattice/lattice_macros.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>

namespace opencal::dynamics
{

    template <typename Lattice> struct ZcsEquilibrium
    {
        static constexpr int Q = Lattice::Q;
        static constexpr int D = Lattice::D;

        /// Compute the ZCS equilibrium for direction i.
        ///
        /// @param i         Discrete velocity direction
        /// @param rho       Macroscopic density ρ(φ)
        /// @param p         Hydrodynamic pressure (computed via ZCS formula)
        /// @param u         Fluid velocity (D components)
        /// @param m_phi_c   Consistent mass flux correction m^(φC) (D components)
        /// @return          Equilibrium distribution g_i^eq
        OPENCAL_HOST_DEV static core::real_t compute(int i, core::real_t rho, core::real_t p,
                                                     const core::real_t u[],
                                                     const core::real_t m_phi_c[])
        {
            core::real_t cs2 = Lattice::cs_sq;
            core::real_t w_i = Lattice::w_at(i);

            // ── α_i(p): decoupled pressure contribution ──
            core::real_t alpha;
            if (i == 0)
            {
                // ω_0 = w_0 = 4/9 (D2Q9), 1/3 (D3Q19), ...
                // ρ_0 is a constant reference density that cancels out
                // in the incompressible formulation. We set ρ_0 = 0
                // for simplicity; the incompressible limit makes this
                // choice irrelevant.
                alpha = (w_i - core::real_t(1)) * p / cs2;
            }
            else
            {
                alpha = w_i * p / cs2;
            }

            // ── s_i(φ, u): momentum + stress contribution ──
            core::real_t s = compute_s<D>(i, rho, u, m_phi_c, w_i, cs2);

            return alpha + s;
        }

        /// Compute the zero-direction term s_0(φ,u) for pressure formula.
        OPENCAL_HOST_DEV static core::real_t s0_term(core::real_t rho, const core::real_t u[],
                                                     const core::real_t m_phi_c[])
        {
            core::real_t cs2 = Lattice::cs_sq;
            core::real_t w0 = Lattice::w_at(0);

            // s_0 = -w_0 (ρ|u|² + m^(φC)·u) / (2c_s²)
            core::real_t u2 = 0;
            core::real_t m_dot_u = 0;
#pragma unroll
            for (int d = 0; d < D; ++d)
            {
                u2 += u[d] * u[d];
                m_dot_u += m_phi_c[d] * u[d];
            }
            return -w0 * (rho * u2 + m_dot_u) / (core::real_t(2) * cs2);
        }

      private:
        /// Compute s_i(φ,u) for direction i (Eq 182).
        template <int Dim>
        OPENCAL_HOST_DEV static core::real_t compute_s(int i, core::real_t rho,
                                                       const core::real_t u[],
                                                       const core::real_t m_phi_c[],
                                                       core::real_t w_i, core::real_t cs2)
        {
            // ── c_i·(ρu) / c_s² ──
            core::real_t c_dot_ru = 0;
#pragma unroll
            for (int d = 0; d < Dim; ++d)
            {
                c_dot_ru += static_cast<core::real_t>(Lattice::c_at(i, d)) * rho * u[d];
            }

            // ── Q_αβ = ρ u_α u_β + m^(φC)_α u_β ──
            // (ρuu + m^(φC)u):(c_i c_i - c_s² I)
            core::real_t Q_cc = 0;    // Q : (c_i c_i)
            core::real_t Q_trace = 0; // tr(Q) = Q : I
#pragma unroll
            for (int a = 0; a < Dim; ++a)
            {
                core::real_t ua = u[a];
                core::real_t rho_ua = rho * ua;
                core::real_t mca = m_phi_c[a];
#pragma unroll
                for (int b = 0; b < Dim; ++b)
                {
                    core::real_t Q_ab = rho_ua * u[b] + mca * u[b];
                    core::real_t ca = static_cast<core::real_t>(Lattice::c_at(i, a));
                    core::real_t cb = static_cast<core::real_t>(Lattice::c_at(i, b));
                    Q_cc += Q_ab * ca * cb;
                    if (a == b)
                        Q_trace += Q_ab;
                }
            }

            core::real_t dev = Q_cc - cs2 * Q_trace;
            core::real_t cs4 = cs2 * cs2;

            return w_i * (c_dot_ru / cs2 + dev / (core::real_t(2) * cs4));
        }
    };

} // namespace opencal::dynamics
