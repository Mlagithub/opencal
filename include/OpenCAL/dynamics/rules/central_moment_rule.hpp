#pragma once
// ============================================================================
//  central_moment_rule.hpp — traceless second-moment relaxation
// ============================================================================
//
//  The non-equilibrium second moment is split into its trace and its
//  deviatoric part, and only the deviatoric part is kept:
//
//      Pi_post = (1 - omega) * (Pi - tr(Pi) / D * I),   tr(Pi_post) = 0.
//
//  The diagonal entries are therefore relaxed towards their traceless
//  projection, while the shear entries relax like a single-rate model.  The
//  trace carries no viscous stress in this rule, so it is removed exactly
//  instead of being relaxed at a separate bulk rate.
//
//  The input and output are the compact upper triangle of a symmetric tensor
//  in row-major pair order, which is the layout the moment state stores and
//  every consumer indexes through its single mapping:
//    D=2: xx, xy, yy
//    D=3: xx, xy, xz, yy, yz, zz

#include <OpenCAL/core/lattice/lattice_macros.hpp>
#include <OpenCAL/core/types.hpp>

namespace opencal::dynamics::rules::central_moment
{

    template <class Lattice>
    OPENCAL_HOST_DEV inline void relax_pi(const core::real_t *pi, core::real_t omega,
                                          core::real_t *pi_post)
    {
        using real_t = core::real_t;
        const real_t relax = real_t(1) - omega;

        if constexpr (Lattice::D == 2)
        {
            const real_t xx = pi[0];
            const real_t yy = pi[2];
            pi_post[0] = real_t(0.5) * relax * (xx - yy);
            pi_post[1] = relax * pi[1];
            pi_post[2] = -pi_post[0];
        }
        else
        {
            static_assert(Lattice::D == 3, "central-moment relaxation supports D=2 and D=3");
            const real_t third = relax / real_t(3);
            const real_t xx = pi[0];
            const real_t yy = pi[3];
            const real_t zz = pi[5];
            pi_post[0] = third * (real_t(2) * xx - yy - zz);
            pi_post[3] = third * (real_t(2) * yy - xx - zz);
            pi_post[5] = third * (real_t(2) * zz - xx - yy);
            pi_post[1] = relax * pi[1];
            pi_post[2] = relax * pi[2];
            pi_post[4] = relax * pi[4];
        }
    }

} // namespace opencal::dynamics::rules::central_moment
