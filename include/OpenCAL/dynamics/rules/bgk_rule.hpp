#pragma once
// ============================================================================
//  bgk_rule.hpp — the BGK equilibrium and relaxation, defined once
// ============================================================================
//
//  Both representations need the same three operations: the second-order
//  equilibrium, the population update f - omega (f - feq), and the
//  non-equilibrium second moment update Pi - omega Pi.  Keeping them here, in
//  terms of the lattice only, makes the PDF and moment adapters agree by
//  construction instead of by two hand-maintained copies.
//
//  The functions are host/device callable and touch only scalars and flat
//  arrays, so the PDF node loop can inline them into its unrolled direction
//  loop and the moment kernel can call them per node.

#include <OpenCAL/core/lattice/lattice_macros.hpp>
#include <OpenCAL/core/types.hpp>

namespace opencal::dynamics::rules
{

    /// Equilibrium from the already-reduced moments cu = c.u and u2 = u.u.
    ///
    /// A caller that rebuilds every direction of one node computes u.u once and
    /// passes it in, so the direction loop carries only the projection c.u.  The
    /// expansion itself stays in this one function so both callers agree.
    ///
    /// `S` defaults to the compute precision; a vector type with elementwise
    /// arithmetic in the same shape lets one batch of cells use this same
    /// expression instead of a second copy of it.
    template <class Lattice, class S = core::real_t>
    OPENCAL_HD_FORCEINLINE S equilibrium_from(int i, S rho, S cu, S u2)
    {
        using real_t = core::real_t;
        const real_t cs2 = Lattice::cs_sq;
        const real_t inv_cs2 = real_t(1) / cs2;
        const real_t half_inv_cs4 = real_t(0.5) / (cs2 * cs2);
        const real_t half_inv_cs2 = real_t(0.5) / cs2;
        return rho * Lattice::w_at(i) *
               (real_t(1) + inv_cs2 * cu + half_inv_cs4 * cu * cu - half_inv_cs2 * u2);
    }

    /// Second-order equilibrium along direction i.
    ///
    /// The second-order coefficients are obtained from the lattice speed of sound
    /// (1/cs^2, 1/(2 cs^4), 1/(2 cs^2)) instead of being written as 3, 4.5 and
    /// 1.5, so a lattice with a different cs^2 keeps a consistent expansion.
    template <class Lattice>
    OPENCAL_HD_FORCEINLINE core::real_t equilibrium(int i, core::real_t rho, const core::real_t *u)
    {
        using real_t = core::real_t;
        constexpr int D = Lattice::D;

        real_t cu = real_t(0);
        real_t u2 = real_t(0);
#pragma unroll
        for (int d = 0; d < D; ++d)
        {
            const real_t ud = u[d];
            cu += static_cast<real_t>(Lattice::c_at(i, d)) * ud;
            u2 += ud * ud;
        }

        return equilibrium_from<Lattice>(i, rho, cu, u2);
    }

    /// Equilibrium for every direction.  A separate overload keeps the PDF fast
    /// path a single flat loop over Q.
    template <class Lattice>
    OPENCAL_HD_FORCEINLINE void equilibrium(core::real_t rho, const core::real_t *u,
                                            core::real_t *feq)
    {
#pragma unroll
        for (int i = 0; i < Lattice::Q; ++i)
            feq[i] = equilibrium<Lattice>(i, rho, u);
    }

    /// BGK population update in distribution space: f_post = f - omega (f - feq).
    /// This is what the PDF adapter uses; it is algebraically the same relaxation
    /// as relax_pi followed by reconstruction, but avoids the round trip through
    /// the second moment.
    template <class Lattice>
    OPENCAL_HD_FORCEINLINE void relax_populations(const core::real_t *f, const core::real_t *feq,
                                                  core::real_t omega, core::real_t *f_out)
    {
#pragma unroll
        for (int i = 0; i < Lattice::Q; ++i)
            f_out[i] = f[i] - omega * (f[i] - feq[i]);
    }

    /// BGK non-equilibrium second-moment update: Pi_post = (1 - omega) Pi.
    ///
    /// The input and output are the compact upper triangle of a symmetric tensor
    /// (D(D+1)/2 entries, row-major pairs), which is the layout the moment state
    /// stores and every consumer indexes through its single mapping.  The trace is
    /// relaxed together with the shear, because plain BGK has a single rate.
    template <class Lattice>
    OPENCAL_HD_FORCEINLINE void relax_pi(const core::real_t *pi, core::real_t omega,
                                         core::real_t *pi_post)
    {
        constexpr int n_pi = Lattice::D * (Lattice::D + 1) / 2;
        const core::real_t relax = core::real_t(1) - omega;
#pragma unroll
        for (int c = 0; c < n_pi; ++c)
            pi_post[c] = relax * pi[c];
    }

} // namespace opencal::dynamics::rules
