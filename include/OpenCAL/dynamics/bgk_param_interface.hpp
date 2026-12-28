#pragma once
// ============================================================================
//  bgk_param_interface.hpp — CRTP mixin for BGK-style parameter access
// ============================================================================
//
//  Provides the static parameter interface required by CollisionOp and
//  ShearAwareCollisionOp concepts for collision operators that use
//  DeviceBgkParams (tau + omega + body_force fields).
//
//  Inherited by: BgkCollision<L>, ZcsBgkCollision<L>
//  NOT inherited by: RegularizedCollision<L> (uses DeviceRegularizedParams,
//                     which has no tau/body_force fields).
//
//  Usage (CRTP):
//    template <typename L>
//    struct MyCollision : BgkParamInterface<MyCollision<L>, L> { ... };
// ============================================================================

#include <OpenCAL/backend/gpu_dynamics.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>

namespace opencal::dynamics
{

    template <typename Derived, typename Lattice> struct BgkParamInterface
    {
        using param_type = backend::DeviceBgkParams;

        // ── CollisionOp concept: parameter access ──────────────────────
        OPENCAL_HOST_DEV static core::real_t get_tau(const void *d_params)
        {
            if (d_params == nullptr)
                return core::real_t(0.5);
            return static_cast<const param_type *>(d_params)->tau;
        }
        OPENCAL_HOST_DEV static core::real_t get_omega(const void *d_params)
        {
            if (d_params == nullptr)
                return core::real_t(2.0);
            return static_cast<const param_type *>(d_params)->omega;
        }
        OPENCAL_HOST_DEV static core::Vector<core::real_t, Lattice::D> get_body_force(
            const void *d_params)
        {
            if (d_params == nullptr)
                return {};
            auto bf = static_cast<const param_type *>(d_params)->body_force;
            core::Vector<core::real_t, Lattice::D> result{};
            for (int d = 0; d < Lattice::D; ++d)
                result[d] = bf[d];
            return result;
        }

        // ── ShearAwareCollisionOp concept: shear-aware interface ───────
        // BGK single relaxation time: τ_shear = τ
        OPENCAL_HOST_DEV static core::real_t get_shear_tau(const void *d_params)
        {
            return get_tau(d_params);
        }
        OPENCAL_HOST_DEV static void modify_shear_params(param_type &p, core::real_t tau_eff)
        {
            p.tau = tau_eff;
            p.omega = core::real_t(1) / tau_eff;
        }

        // ── Device parameter construction ──────────────────────────────
        static param_type make_device_params(core::real_t omega,
                                             const core::Vector<core::real_t, 3> &body_force)
        {
            return {omega, core::real_t(1) / omega, body_force};
        }
        static param_type make_default_params(core::real_t omega)
        {
            return {omega, core::real_t(1) / omega, {}};
        }
    };

} // namespace opencal::dynamics
