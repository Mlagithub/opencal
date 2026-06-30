#pragma once
// ============================================================================
//  bgk_collision.hpp — BgkCollision 叶节点 (CPU + GPU)
// ============================================================================
//
//  满足 CollisionOp 和 ShearAwareCollisionOp 概念。
//  碰撞数学与 BgkRelaxOp 逐 bit 等价, 仅签名统一为 6 参数。
//
//  统一 6 参数签名:
//    operator()(f_in, rho, u, force, d_params, f_out)
//    force 标记为 [[maybe_unused]] — BGK 不使用力, 由 AddForce 组合子处理。
// ============================================================================

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/backend/gpu_dynamics.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <OpenCAL/dynamics/collision_concepts.hpp>
#include <OpenCAL/dynamics/bgk_param_interface.hpp>
#include <OpenCAL/dynamics/macroscopic.hpp>

namespace opencal::dynamics {

template <typename Lattice>
struct BgkCollision : BgkParamInterface<BgkCollision<Lattice>, Lattice>,
                      DefaultMacroCompute<Lattice> {
    using Base = BgkParamInterface<BgkCollision<Lattice>, Lattice>;
    using param_type = typename Base::param_type;
    using Base::get_tau;
    using Base::get_omega;
    using Base::get_body_force;
    using Base::get_shear_tau;
    using Base::modify_shear_params;
    using Base::make_device_params;
    using Base::make_default_params;

    static constexpr bool has_force       = false;
    static constexpr bool has_sgs         = false;
    static constexpr bool has_multiphase  = false;
    static constexpr bool moment_space    = false;
    static constexpr SgsVariant sgs_variant       = SgsVariant::None;
    static constexpr ForceVariant force_variant   = ForceVariant::None;

    core::real_t omega;

    OPENCAL_HOST_DEV BgkCollision() : omega(core::real_t(2.0)) {}
    explicit OPENCAL_HOST_DEV BgkCollision(core::real_t omega_) : omega(omega_) {}

    // ---- 核心碰撞 (统一 8 参数) ----
    OPENCAL_HOST_DEV void operator()(
        const core::real_t f_in[],
        core::real_t rho,
        const core::real_t u[],
        [[maybe_unused]] const core::real_t force[],
        const void* d_params,
        core::real_t f_out[],
        [[maybe_unused]] core::Index idx = 0,
        [[maybe_unused]] const ChannelStorage* extra = nullptr) const
    {
        core::real_t omega_eff = omega;
        if (d_params != nullptr) {
            omega_eff = static_cast<const param_type*>(d_params)->omega;
        }
        #pragma unroll
        for (int i = 0; i < Lattice::Q; ++i) {
            core::real_t feq = opencal::dynamics::compute_feq<Lattice>(i, rho, u);
            f_out[i] = f_in[i] - omega_eff * (f_in[i] - feq);
        }
    }
};

} // namespace opencal::dynamics
