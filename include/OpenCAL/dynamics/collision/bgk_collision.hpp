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

namespace opencal::dynamics {

template <typename Lattice>
struct BgkCollision {
    using param_type = backend::DeviceBgkParams;

    static constexpr bool has_force       = false;
    static constexpr bool has_sgs         = false;
    static constexpr bool has_multiphase  = false;
    static constexpr bool moment_space    = false;
    static constexpr SgsVariant sgs_variant       = SgsVariant::None;
    static constexpr ForceVariant force_variant   = ForceVariant::None;

    core::real_t omega;

    OPENCAL_HOST_DEV BgkCollision() : omega(core::real_t(2.0)) {}
    explicit BgkCollision(core::real_t omega_) : omega(omega_) {}

    // ---- 核心碰撞 (统一 6 参数) ----
    OPENCAL_HOST_DEV void operator()(
        const core::real_t f_in[],
        core::real_t rho,
        const core::real_t u[],
        [[maybe_unused]] const core::real_t force[],
        const void* d_params,
        core::real_t f_out[]) const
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

    // ---- 参数访问 ----
    OPENCAL_HOST_DEV static core::real_t get_tau(const void* d_params) {
        if (d_params == nullptr) return core::real_t(0.5);
        return static_cast<const param_type*>(d_params)->tau;
    }
    OPENCAL_HOST_DEV static core::real_t get_omega(const void* d_params) {
        if (d_params == nullptr) return core::real_t(2.0);
        return static_cast<const param_type*>(d_params)->omega;
    }
    OPENCAL_HOST_DEV static core::Vector<core::real_t, Lattice::D> get_body_force(
        const void* d_params)
    {
        if (d_params == nullptr) return {};
        auto bf = static_cast<const param_type*>(d_params)->body_force;
        core::Vector<core::real_t, Lattice::D> result{};
        for (int d = 0; d < Lattice::D; ++d) result[d] = bf[d];
        return result;
    }

    // ---- 剪切感知接口 ----
    OPENCAL_HOST_DEV static core::real_t get_shear_tau(const void* d_params) {
        return get_tau(d_params);
    }
    OPENCAL_HOST_DEV static void modify_shear_params(
        param_type& p, core::real_t tau_eff)
    {
        p.tau   = tau_eff;
        p.omega = core::real_t(1) / tau_eff;
    }

    // ---- 设备参数构造 (供 ComposedDynamics::device_params() 使用) ----
    static param_type make_device_params(
        core::real_t omega, const core::Vector<core::real_t, 3>& body_force)
    {
        return {omega, core::real_t(1) / omega, body_force};
    }

    // ---- 默认参数 (CPU 路径 d_params==nullptr 时使用) ----
    static param_type make_default_params(core::real_t omega) {
        return {omega, core::real_t(1) / omega, {}};
    }
};

} // namespace opencal::dynamics
