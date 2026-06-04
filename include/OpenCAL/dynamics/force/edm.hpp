#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <array>

namespace opencal::lbm::dynamics::force {

/**
 * @brief Exact Difference Method (EDM) forcing scheme.
 *
 * Proposed by Kupershtokh et al. (2009), the EDM adds the force
 * contribution as the difference of equilibrium distributions:
 *
 *   Δf_i = f_i^eq(ρ, u + Δu) - f_i^eq(ρ, u)
 *
 * where Δu = F · Δt / ρ is the momentum change due to the body force
 * over one time step.
 *
 * Total post-collision population:
 *   f_out[i] = f_in[i] - ω·(f_in[i] - f_i^eq(ρ, u)) + Δf_i
 *
 * Key properties:
 *   - Exact for steady body forces (recovers correct hydrodynamics)
 *   - Simple implementation: only requires two equilibrium evaluations
 *   - Well-suited for multiphase flows (Shan-Chen coupling)
 *
 * Reference: Kupershtokh, Medvedev & Karpov (2009),
 * "On equations of state in a lattice Boltzmann method",
 * Computers & Mathematics with Applications 58(5), 965–974.
 *
 * Usage:
 *   EdmForceScheme<Lattice> edm;
 *   auto f_out = edm.apply(f_collided, rho, u, F);
 */
template <typename Lattice>
struct EdmForceScheme {
    static constexpr int Q = Lattice::Q;
    static constexpr int D = Lattice::D;

    /**
     * @brief Compute the EDM force term Δf_i for all populations.
     *
     * @param rho   Macroscopic density.
     * @param u     Macroscopic velocity (before force).
     * @param F     Body force vector (per unit volume).
     * @return Array of Δf_i = f_eq(ρ, u+du) - f_eq(ρ, u).
     */
    static std::array<core::real_t, Q> delta_f(
        core::real_t rho,
        const core::Vector<core::real_t, D>& u,
        const core::Vector<core::real_t, D>& F)
    {
        // Δu = F / ρ  (Δt = 1 in lattice units)
        core::Vector<core::real_t, D> u_new = u;
        core::real_t inv_rho = 1.0 / rho;
        for (int d = 0; d < D; ++d) {
            u_new[d] += F[d] * inv_rho;
        }

        std::array<core::real_t, Q> df{};
        for (int i = 0; i < Q; ++i) {
            df[i] = compute_feq<Lattice>(i, rho, u_new)
                  - compute_feq<Lattice>(i, rho, u);
        }
        return df;
    }

    /**
     * @brief Apply EDM force to post-collision populations.
     *
     * @param f_collided  Populations after BGK relaxation (before force).
     * @param rho         Macroscopic density.
     * @param u           Macroscopic velocity (before force shift).
     * @param F           Body force vector.
     * @return Populations with EDM force contribution added.
     */
    static std::array<core::real_t, Q> apply(
        const std::array<core::real_t, Q>& f_collided,
        core::real_t rho,
        const core::Vector<core::real_t, D>& u,
        const core::Vector<core::real_t, D>& F)
    {
        auto df = delta_f(rho, u, F);
        std::array<core::real_t, Q> f_out;
        for (int i = 0; i < Q; ++i) {
            f_out[i] = f_collided[i] + df[i];
        }
        return f_out;
    }
};

} // namespace opencal::lbm::dynamics::force
