#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <array>

namespace opencal::lbm::dynamics::force {

/**
 * @brief Simple velocity-shift force scheme.
 *
 * The simplest body-force coupling: shifts the equilibrium velocity
 * by tau * F / rho before computing f_eq.  This is the scheme
 * historically embedded in BGK's relax() and is now extracted as a
 * standalone structure for use with ForceDecorator.
 *
 * f_out[i] = f_in[i] - omega * (f_in[i] - f_eq_i(rho, u + tau*F/rho))
 *
 * Suitable for steady body forces (e.g. gravity).  For transient
 * or multiphase forces, prefer GuoForceScheme or EdmForceScheme.
 */
template <typename Lattice>
struct VelocityShiftForce {
    static constexpr int Q = Lattice::Q;
    static constexpr int D = Lattice::D;

    /// Apply velocity-shift force to post-collision populations.
    /// Note: the velocity shift is applied to u BEFORE computing f_eq,
    /// so this is a pre-relaxation correction, not a post-collision term.
    static core::Vector<core::real_t, D> shift_velocity(
        const core::Vector<core::real_t, D>& u,
        core::real_t tau,
        const core::Vector<core::real_t, D>& F,
        core::real_t rho)
    {
        core::Vector<core::real_t, D> u_eq = u;
        core::real_t inv_rho = 1.0 / rho;
        for (int d = 0; d < D; ++d)
            u_eq[d] += tau * F[d] * inv_rho;
        return u_eq;
    }
};

} // namespace opencal::lbm::dynamics::force
