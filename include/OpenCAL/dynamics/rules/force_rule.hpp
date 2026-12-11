#pragma once
// ============================================================================
//  force_rule.hpp — Guo body-force convention, defined once
// ============================================================================
//
//  A node stores the momentum velocity u = sum_i c_i f_i / rho.  A body force
//  F changes the physical velocity by a half step inside one update, so the
//  velocity that enters the equilibrium and the force source is
//
//      u_phys = u + F / (2 rho)
//
//  and the velocity carried by the post-collision distribution is
//
//      u_post = u + F / rho.
//
//  The source applied to the populations has the Guo (2002) shape
//
//      S_i = (1 - r/2) w_i [ (c_i - u_phys) . F / cs^2
//                            + (c_i . u_phys) (c_i . F) / cs^4 ],
//
//  where r is the rate at which the base collision lets the momentum follow a
//  shifted equilibrium.  The collision contributes r F / 2 to the momentum and
//  the source contributes (1 - r/2) F, so together they add one full F per
//  step.  BGK has r = omega; a momentum-conserving MRT has r = 0; a rule that
//  rebuilds the distribution around the equilibrium has r = 1.  The source is
//  evaluated at u_phys so its velocity dependence matches the equilibrium; the
//  second moment of the source is (1 - r/2)(u_phys F + F u_phys).
//
//  All coefficients are derived from Lattice::cs_sq so the same code serves a
//  lattice whose speed of sound differs from 1/3.  The functions are host and
//  device callable, allocate nothing and touch only scalars and flat arrays.

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/lattice/lattice_macros.hpp>
#include <OpenCAL/representation/moment/storage.hpp>

namespace opencal::dynamics::rules {

/// Physical velocity u + F / (2 rho).  A non-positive density carries no
/// meaningful force, so its velocity is left unchanged instead of producing an
/// infinity that would propagate through the update.
template <class Lattice>
OPENCAL_HOST_DEV inline void effective_velocity(core::real_t rho,
                                                const core::real_t u[],
                                                const core::real_t force[],
                                                core::real_t u_phys[])
{
    constexpr int D = Lattice::D;
    const core::real_t inv2rho = rho > core::real_t(0)
                                     ? core::real_t(0.5) / rho
                                     : core::real_t(0);
    #pragma unroll
    for (int d = 0; d < D; ++d)
        u_phys[d] = u[d] + force[d] * inv2rho;
}

/// Velocity of the post-collision distribution: u + F / rho.  One full step
/// therefore adds F / rho to the physical velocity.
template <class Lattice>
OPENCAL_HOST_DEV OPENCAL_FORCEINLINE void post_velocity(core::real_t rho,
                                                        const core::real_t u[],
                                                        const core::real_t force[],
                                                        core::real_t u_post[])
{
    constexpr int D = Lattice::D;
    const core::real_t invrho = rho > core::real_t(0)
                                    ? core::real_t(1) / rho
                                    : core::real_t(0);
    #pragma unroll
    for (int d = 0; d < D; ++d)
        u_post[d] = u[d] + force[d] * invrho;
}

/// Guo source for every direction, written into S.  The caller decides
/// whether to add it to a distribution or to keep it separate.
template <class Lattice>
OPENCAL_HOST_DEV inline void population_source(const core::real_t u_phys[],
                                               const core::real_t force[],
                                               core::real_t omega,
                                               core::real_t S[])
{
    constexpr int Q = Lattice::Q;
    constexpr int D = Lattice::D;
    const core::real_t cs2 = Lattice::cs_sq;
    const core::real_t inv_cs2 = core::real_t(1) / cs2;
    const core::real_t inv_cs4 = inv_cs2 * inv_cs2;
    const core::real_t prefactor = core::real_t(1) - core::real_t(0.5) * omega;

    #pragma unroll
    for (int i = 0; i < Q; ++i) {
        core::real_t cu = core::real_t(0);
        core::real_t cF = core::real_t(0);
        core::real_t c_minus_u_dot_F = core::real_t(0);
        #pragma unroll
        for (int d = 0; d < D; ++d) {
            const core::real_t cd = static_cast<core::real_t>(Lattice::c_at(i, d));
            cu += cd * u_phys[d];
            cF += cd * force[d];
            c_minus_u_dot_F += (cd - u_phys[d]) * force[d];
        }
        S[i] = prefactor * Lattice::w_at(i) *
               (c_minus_u_dot_F * inv_cs2 + cu * cF * inv_cs4);
    }
}

/// Second moment of the Guo source in the compact upper-triangle layout used
/// by the moment state.  The returned entry is the symmetric tensor component,
/// not twice the off-diagonal value.
template <class Lattice>
OPENCAL_HOST_DEV inline void source_moments(const core::real_t u_phys[],
                                            const core::real_t force[],
                                            core::real_t omega,
                                            core::real_t pi_src[])
{
    constexpr int D = Lattice::D;
    using layout = opencal::representation::moment::MomentLayout<D>;
    const core::real_t prefactor = core::real_t(1) - core::real_t(0.5) * omega;

    #pragma unroll
    for (int a = 0; a < D; ++a) {
        #pragma unroll
        for (int b = a; b < D; ++b) {
            pi_src[layout::pi_index(a, b)] =
                prefactor * (u_phys[a] * force[b] + force[a] * u_phys[b]);
        }
    }
}

/// Increment the moment state adds to the relaxed Pi when a force is present.
///
/// The collision has already relaxed the non-equilibrium part.  Matching the
/// distribution-space Guo update point by point needs the additional tensor
///
///   rho [ (1 - omega) u u + omega u_phys u_phys - u_post u_post ]
///       + (1 - omega/2)(u_phys F + F u_phys),
///
/// which is the force part of the post-collision second moment after the
/// stored velocity has been advanced to u_post.  With no force every term
/// cancels and the caller can skip the pass.
template <class Lattice>
OPENCAL_HOST_DEV inline void moment_pi_increment(const core::real_t rho,
                                                 const core::real_t u[],
                                                 const core::real_t u_phys[],
                                                 const core::real_t u_post[],
                                                 const core::real_t force[],
                                                 core::real_t omega,
                                                 core::real_t pi_increment[])
{
    constexpr int D = Lattice::D;
    using layout = opencal::representation::moment::MomentLayout<D>;
    const core::real_t relax = core::real_t(1) - omega;
    const core::real_t half = core::real_t(1) - core::real_t(0.5) * omega;

    #pragma unroll
    for (int a = 0; a < D; ++a) {
        #pragma unroll
        for (int b = a; b < D; ++b) {
            const core::real_t velocity_part =
                relax * u[a] * u[b] +
                omega * u_phys[a] * u_phys[b] -
                u_post[a] * u_post[b];
            const core::real_t force_part =
                half * (u_phys[a] * force[b] + force[a] * u_phys[b]);
            pi_increment[layout::pi_index(a, b)] =
                rho * velocity_part + force_part;
        }
    }
}

/// Macro velocity written for observers: the raw momentum velocity plus the
/// half-force correction.  This is the single definition of the half-force
/// output; the PDF macro view and the moment macro view both call it.
template <class Lattice>
OPENCAL_HOST_DEV inline void macro_velocity(core::real_t rho,
                                            const core::real_t u_raw[],
                                            const core::real_t force[],
                                            core::real_t u_out[])
{
    effective_velocity<Lattice>(rho, u_raw, force, u_out);
}

} // namespace opencal::dynamics::rules
