#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <array>

namespace opencal::lbm::dynamics::force {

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
            core::real_t cx = static_cast<core::real_t>(Lattice::cx[i]);
            core::real_t cy = static_cast<core::real_t>(Lattice::cy[i]);

            // (c_i - u)·F
            core::real_t c_minus_u_dot_F = (cx - u[0]) * F[0] + (cy - u[1]) * F[1];

            // c_i·u
            core::real_t cu = cx * u[0] + cy * u[1];

            // c_i·F
            core::real_t cF = cx * F[0] + cy * F[1];

            if constexpr (D >= 3) {
                core::real_t cz = static_cast<core::real_t>(Lattice::cz[i]);
                c_minus_u_dot_F += (cz - u[2]) * F[2];
                cu += cz * u[2];
                cF += cz * F[2];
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

} // namespace opencal::lbm::dynamics::force
