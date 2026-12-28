#pragma once
// ============================================================================
//  bgk_collision.hpp — BGK collision over populations (CPU + GPU)
// ============================================================================
//
//  Satisfies the CollisionOp and ShearAwareCollisionOp concepts.
//
//  Unified signature:
//    operator()(f_in, rho, u, force, d_params, f_out)
//  `force` is unused here: a body force is applied by the AddSource
//  combinator, not by the collision leaf.
//
//  The equilibrium and the population update come from rules/bgk_rule.hpp, so
//  the PDF and moment representations share one formula.  Keeping the update
//  in distribution space (instead of relaxing Pi and reconstructing) is what
//  keeps this loop at one pass over Q.
// ============================================================================

#include <OpenCAL/backend/gpu_dynamics.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/dynamics/bgk_param_interface.hpp>
#include <OpenCAL/dynamics/collision_concepts.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <OpenCAL/dynamics/macroscopic.hpp>
#include <OpenCAL/dynamics/rules/bgk_rule.hpp>

namespace opencal::dynamics
{

    template <typename Lattice>
    struct BgkCollision : BgkParamInterface<BgkCollision<Lattice>, Lattice>,
                          DefaultMacroCompute<Lattice>
    {
        using Base = BgkParamInterface<BgkCollision<Lattice>, Lattice>;
        using param_type = typename Base::param_type;
        using Base::get_body_force;
        using Base::get_omega;
        using Base::get_shear_tau;
        using Base::get_tau;
        using Base::make_default_params;
        using Base::make_device_params;
        using Base::modify_shear_params;

        static constexpr bool has_force = false;
        static constexpr bool has_sgs = false;
        static constexpr bool has_multiphase = false;
        static constexpr bool moment_space = false;
        static constexpr SgsVariant sgs_variant = SgsVariant::None;
        static constexpr ForceVariant force_variant = ForceVariant::None;

        core::real_t omega;

        OPENCAL_HOST_DEV BgkCollision() : omega(core::real_t(2.0))
        {
        }
        explicit OPENCAL_HOST_DEV BgkCollision(core::real_t omega_) : omega(omega_)
        {
        }

        /// Relaxation rate that acts on the momentum when the equilibrium sees a
        /// shifted velocity.  BGK relaxes every non-conserved moment with omega,
        /// so this is the rate the Guo source must use.
        OPENCAL_HOST_DEV core::real_t source_momentum_omega(const void *d_params) const
        {
            if (d_params != nullptr)
                return static_cast<const param_type *>(d_params)->omega;
            return omega;
        }

        // ---- 核心碰撞 (统一 8 参数) ----
        OPENCAL_HOST_DEV void operator()(
            const core::real_t f_in[], core::real_t rho, const core::real_t u[],
            [[maybe_unused]] const core::real_t force[], const void *d_params, core::real_t f_out[],
            [[maybe_unused]] core::Index idx = 0,
            [[maybe_unused]] const ChannelStorage *extra = nullptr) const
        {
            core::real_t omega_eff = omega;
            if (d_params != nullptr)
            {
                omega_eff = static_cast<const param_type *>(d_params)->omega;
            }
            core::real_t feq[Lattice::Q];
            rules::equilibrium<Lattice>(rho, u, feq);
            rules::relax_populations<Lattice>(f_in, feq, omega_eff, f_out);
        }
    };

} // namespace opencal::dynamics
