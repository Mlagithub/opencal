#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <array>

namespace opencal::dynamics::force {

/**
 * @brief Guo forcing scheme for LBM (Guo, Zheng & Shi 2002).
 *
 * The Guo scheme adds a force source term S_i to the collision step:
 *
 *   S_i = (1 - ω/2) · w_i · [ (c_i - u)/cs² + (c_i·u)·c_i / cs⁴ ] · F
 *
 * where F is the body force vector (per unit volume).
 *
 * Additionally, the equilibrium velocity is shifted:
 *   u_eq = u + τ · F / ρ   (already handled by BGK's velocity shift)
 *
 * The total post-collision population is:
 *   f_out[i] = f_in[i] - ω·(f_in[i] - f_i^eq) + Δt · S_i
 *
 * Reference: Guo, Zheng & Shi (2002), "Discrete lattice effects on the
 * forcing term in the lattice Boltzmann method",
 * Phys. Rev. E 65, 046308.
 *
 * Usage:
 *   GuoForceScheme<Lattice> guo;
 *   guo.add_force_contribution(f_in, f_eq, rho, u, omega, body_force);
 */
template <typename Lattice>
struct GuoForceScheme {
    static constexpr int Q = Lattice::Q;
    static constexpr int D = Lattice::D;
    static constexpr core::real_t cs_sq = Lattice::cs_sq;
    static constexpr core::real_t inv_cs2 = 1.0 / cs_sq;
    static constexpr core::real_t inv_cs4 = 1.0 / (cs_sq * cs_sq);

    /**
     * @brief Compute the Guo force source term for all populations.
     *
     * @param u         Macroscopic velocity (before force shift).
     * @param omega     Relaxation frequency.
     * @param F         Body force vector (per unit volume).
     * @return Array of S_i for i = 0..Q-1.
     */
    static std::array<core::real_t, Q> source_term(
        const core::Vector<core::real_t, D>& u,
        core::real_t omega,
        const core::Vector<core::real_t, D>& F)
    {
        std::array<core::real_t, Q> S{};
        core::real_t prefactor = (1.0 - 0.5 * omega);  // (1 - ω/2)

        for (int i = 0; i < Q; ++i) {
            // Compute c_i·u, c_i·F, and (c_i - u)·F in one D-parameterized pass
            core::real_t cu = 0.0;
            core::real_t cF = 0.0;
            core::real_t c_minus_u_dot_F = 0.0;
            for (int d = 0; d < D; ++d) {
                core::real_t cd = static_cast<core::real_t>(Lattice::c[i][d]);
                cu += cd * u[d];
                cF += cd * F[d];
                c_minus_u_dot_F += (cd - u[d]) * F[d];
            }

            // S_i = (1 - ω/2) · w_i · [(c_i-u)·F/cs² + (c_i·u)(c_i·F)/cs⁴]
            S[i] = prefactor * Lattice::w[i]
                 * (c_minus_u_dot_F * inv_cs2 + cu * cF * inv_cs4);
        }

        return S;
    }

    /**
     * @brief Apply Guo force to post-collision populations.
     *
     * @param f_collided  Populations after BGK relaxation (before force).
     * @param u           Macroscopic velocity.
     * @param omega       Relaxation frequency.
     * @param F           Body force vector.
     * @return Populations with Guo force contribution added.
     */
    static std::array<core::real_t, Q> apply(
        const std::array<core::real_t, Q>& f_collided,
        const core::Vector<core::real_t, D>& u,
        core::real_t omega,
        const core::Vector<core::real_t, D>& F)
    {
        auto S = source_term(u, omega, F);
        std::array<core::real_t, Q> f_out;
        for (int i = 0; i < Q; ++i) {
            f_out[i] = f_collided[i] + S[i];
        }
        return f_out;
    }
};

} // namespace opencal::dynamics::force
