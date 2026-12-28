#pragma once
// ============================================================================
//  cumulant_rule.hpp — second-moment relaxation with a separate bulk rate
// ============================================================================
//
//  In two dimensions the whole second moment relaxes at the shear rate:
//
//      Pi_post = (1 - omega) * Pi.
//
//  In three dimensions the trace and the deviatoric part relax at different
//  rates, because the trace is the bulk mode:
//
//      Pi_post = (1 - omega) * (Pi - tr(Pi) / 3 * I)
//                + (1 - omega_bulk) * tr(Pi) / 3 * I.
//
//  The bulk rate is a property of this rule, so it is defined here and not
//  carried through the transform parameters.
//
//  The input and output are the compact upper triangle of a symmetric tensor
//  in row-major pair order:
//    D=2: xx, xy, yy
//    D=3: xx, xy, xz, yy, yz, zz

#include <OpenCAL/core/lattice/lattice_macros.hpp>
#include <OpenCAL/core/types.hpp>

namespace opencal::dynamics::rules::cumulant
{

    /// Bulk relaxation rate of the trace mode in three dimensions.
    inline constexpr core::real_t omega_bulk = core::real_t(1.19);

    template <class Lattice>
    OPENCAL_HOST_DEV inline void relax_pi(const core::real_t *pi, core::real_t omega,
                                          core::real_t *pi_post)
    {
        using real_t = core::real_t;
        const real_t relax = real_t(1) - omega;

        if constexpr (Lattice::D == 2)
        {
            pi_post[0] = relax * pi[0];
            pi_post[1] = relax * pi[1];
            pi_post[2] = relax * pi[2];
        }
        else
        {
            static_assert(Lattice::D == 3, "cumulant relaxation supports D=2 and D=3");
            constexpr real_t bulk_rate = omega_bulk;
            const real_t relax_bulk = real_t(1) - bulk_rate;
            const real_t trace = pi[0] + pi[3] + pi[5];
            // One isotropic shift turns the deviatoric update into the split
            // between the shear and bulk rates: (1 - w_b) tr/3 - (1 - w) tr/3.
            const real_t bulk = (relax_bulk - relax) * trace / real_t(3);

            pi_post[0] = relax * pi[0] + bulk;
            pi_post[3] = relax * pi[3] + bulk;
            pi_post[5] = relax * pi[5] + bulk;
            pi_post[1] = relax * pi[1];
            pi_post[2] = relax * pi[2];
            pi_post[4] = relax * pi[4];
        }
    }

} // namespace opencal::dynamics::rules::cumulant
