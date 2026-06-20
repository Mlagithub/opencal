#pragma once
// ============================================================================
//  add_force.hpp — AddForce 组合子 (CPU + GPU)
// ============================================================================
//
//  为任意 Base 碰撞算子添加力方案。
//  统一 6 参数签名: operator()(f_in, rho, u, force, d_params, f_out)
//
//  VelocityShift 模式 (如 Guo):
//    1. u_eff = u + tau * F / rho
//    2. Base::operator()(f_in, rho, u_eff, force, d_params, f_out)
//    3. 如有碰撞后源项: f_out += S(f_in, rho, u, force, omega)
//
//  SourceTerm 模式 (如 EDM):
//    1. Base::operator()(f_in, rho, u, force, d_params, f_out)
//    2. f_out += S(f_in, rho, u, force, omega)
// ============================================================================

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/dynamics/collision_concepts.hpp>

namespace opencal::dynamics {

template <typename BaseCollision, typename ForceScheme, typename Lattice>
struct AddForce : BaseCollision {
    using Base = BaseCollision;
    using param_type = typename Base::param_type;
    using Base::Base;

    static constexpr bool has_force = true;
    static constexpr ForceVariant force_variant = ForceScheme::variant;

    OPENCAL_HOST_DEV AddForce() : Base(core::real_t(2.0)) {}
    explicit AddForce(core::real_t omega) : Base(omega) {}

    // 统一 6 参数
    OPENCAL_HOST_DEV void operator()(
        const core::real_t f_in[],
        core::real_t rho,
        const core::real_t u[],
        const core::real_t force[],
        const void* d_params,
        core::real_t f_out[]) const
    {
        // CPU 路径 (d_params==nullptr): 使用成员 omega 计算 tau/omega
        // GPU 路径 (d_params!=nullptr): 从设备参数中读取
        core::real_t tau, omega;
        if (d_params != nullptr) {
            tau   = Base::get_tau(d_params);
            omega = Base::get_omega(d_params);
        } else {
            tau   = core::real_t(1) / this->omega;
            omega = this->omega;
        }

        if constexpr (ForceScheme::mode == ForceMode::VelocityShift) {
            // 1) 有效速度
            core::real_t u_eff[Lattice::D];
            ForceScheme::compute_effective_velocity(u, force, rho, tau, u_eff);

            // 2) 委托给 Base (6 参数 — Base 忽略 force)
            Base::operator()(f_in, rho, u_eff, force, d_params, f_out);

            // 3) 碰撞后源项
            if constexpr (ForceScheme::has_post_collision_source_term) {
                ForceScheme::compute_source_term(f_in, rho, u, force, omega, f_out);
            }
        } else {
            // SourceTerm 模式
            Base::operator()(f_in, rho, u, force, d_params, f_out);
            ForceScheme::compute_source_term(f_in, rho, u, force, omega, f_out);
        }
    }
};

} // namespace opencal::dynamics
