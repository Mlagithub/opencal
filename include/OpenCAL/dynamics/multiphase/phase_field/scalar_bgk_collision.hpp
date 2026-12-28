#pragma once
// ============================================================================
//  scalar_bgk_collision.hpp — BGK collision with linear scalar equilibrium
// ============================================================================
//
//  For phase-field / Allen-Cahn / Cahn-Hilliard scalar advection-diffusion
//  equations, the correct equilibrium is LINEAR in velocity:
//
//    g_i^eq = w_i * φ * (1 + c_i·u / cs²)
//
//  This differs from the standard compressible BGK equilibrium (compute_feq)
//  which includes quadratic velocity terms (ρuu) needed for Navier-Stokes
//  but NOT for scalar transport equations.
//
//  Usage:
//    using ScalarDynamics = scheme::PullEngine<D2Q5,
//        ComposedCollision<D2Q5,
//            AddSource<ScalarBgkCollision<D2Q5>,
//                      ChemicalPotentialSource<D2Q5>, D2Q5>>>;
// ============================================================================

#include <OpenCAL/backend/gpu_dynamics.hpp>
#include <OpenCAL/core/lattice/lattice_macros.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/dynamics/bgk_param_interface.hpp>
#include <OpenCAL/dynamics/collision_concepts.hpp>
#include <OpenCAL/dynamics/macroscopic.hpp>

namespace opencal::dynamics
{

    template <typename Lattice>
    struct ScalarBgkCollision : BgkParamInterface<ScalarBgkCollision<Lattice>, Lattice>,
                                DefaultMacroCompute<Lattice>
    {
        using Base = BgkParamInterface<ScalarBgkCollision<Lattice>, Lattice>;
        using param_type = typename Base::param_type;
        using Base::get_body_force;
        using Base::get_omega;
        using Base::get_shear_tau;
        using Base::get_tau;
        using Base::make_default_params;
        using Base::make_device_params;
        using Base::modify_shear_params;

        static constexpr int Q = Lattice::Q;
        static constexpr int D = Lattice::D;

        static constexpr bool has_force = false;
        static constexpr bool has_sgs = false;
        static constexpr bool has_multiphase = false;
        static constexpr bool moment_space = false;
        static constexpr SgsVariant sgs_variant = SgsVariant::None;
        static constexpr ForceVariant force_variant = ForceVariant::None;

        core::real_t omega;

        OPENCAL_HOST_DEV ScalarBgkCollision() : omega(core::real_t(2.0))
        {
        }
        explicit OPENCAL_HOST_DEV ScalarBgkCollision(core::real_t omega_) : omega(omega_)
        {
        }

        /// BGK collision with linear scalar equilibrium.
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
            core::real_t cs2 = Lattice::cs_sq;

#pragma unroll
            for (int i = 0; i < Q; ++i)
            {
                // Linear equilibrium: g_i^eq = w_i * φ * (1 + c_i·u / cs²)
                core::real_t c_dot_u = 0;
#pragma unroll
                for (int d = 0; d < D; ++d)
                {
                    c_dot_u += static_cast<core::real_t>(Lattice::c_at(i, d)) * u[d];
                }
                core::real_t geq = Lattice::w_at(i) * rho * (core::real_t(1) + c_dot_u / cs2);
                f_out[i] = f_in[i] - omega_eff * (f_in[i] - geq);
            }
        }
    };

} // namespace opencal::dynamics
