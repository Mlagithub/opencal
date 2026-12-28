#pragma once
// ============================================================================
//  guo_force.hpp — Guo body-force scheme for the distribution path
// ============================================================================
//
//  The scheme combines the velocity the equilibrium sees with a source term.
//  Both pieces are defined in rules/force_rule.hpp; this type only plugs them
//  into the AddSource combinator.  The equilibrium uses the half-force
//  velocity u + F/(2 rho), and the source is evaluated at that same velocity
//  so the two half steps are not counted twice.

#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/dynamics/collision_concepts.hpp>
#include <OpenCAL/dynamics/rules/force_rule.hpp>

namespace opencal::dynamics
{

    template <typename Lattice> struct GuoForce
    {
        static constexpr ForceMode mode = ForceMode::VelocityShift;
        static constexpr ForceVariant variant = ForceVariant::Guo;
        static constexpr bool has_post_collision_source_term = true;

        /// Half-force velocity handed to the collision equilibrium.
        OPENCAL_HOST_DEV static void compute_effective_velocity(const core::real_t u[],
                                                                const core::real_t force[],
                                                                core::real_t rho,
                                                                core::real_t /*tau*/,
                                                                core::real_t u_eff[])
        {
            rules::effective_velocity<Lattice>(rho, u, force, u_eff);
        }

        /// Add the Guo source to the collided populations.  `u` is the physical
        /// velocity from compute_effective_velocity, which is what the source is
        /// defined against.
        OPENCAL_HOST_DEV static void compute_source_term(
            const core::real_t /*f_pre*/[], core::real_t /*rho*/, const core::real_t u[],
            const core::real_t force[], core::real_t omega, core::real_t f_post[],
            [[maybe_unused]] core::Index idx = 0,
            [[maybe_unused]] const ChannelStorage *extra = nullptr)
        {
            core::real_t source[Lattice::Q];
            rules::population_source<Lattice>(u, force, omega, source);
#pragma unroll
            for (int i = 0; i < Lattice::Q; ++i)
                f_post[i] += source[i];
        }
    };

} // namespace opencal::dynamics
