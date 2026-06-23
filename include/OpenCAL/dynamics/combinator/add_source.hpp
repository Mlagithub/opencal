#pragma once
// ============================================================================
//  add_source.hpp — AddSource 组合子 (泛化 AddForce, CPU + GPU)
// ============================================================================
//
//  为任意 Base 碰撞算子添加源项方案 (矢量力或标量化学势)。
//  统一 6 参数签名: operator()(f_in, rho, u, force, d_params, f_out)
//
//  矢量力模式 (is_scalar == false):
//    VelocityShift (如 Guo):
//      1. u_eff = u + tau * F / rho
//      2. Base::operator()(f_in, rho, u_eff, force, d_params, f_out)
//      3. 如有碰撞后源项: f_out += S(f_in, rho, u, force, omega)
//    SourceTerm (如 EDM):
//      1. Base::operator()(f_in, rho, u, force, d_params, f_out)
//      2. f_out += S(f_in, rho, u, force, omega)
//
//  标量源项模式 (is_scalar == true):
//    force[0] 承载标量源项值 (如化学势 μ)
//    1. Base::operator()(f_in, rho, u, force, d_params, f_out)
//    2. f_out += source_scheme_.apply_source_term(...)
//
//  AddForce 已退化为 AddSource 的兼容别名 (见 add_force.hpp)。
// ============================================================================

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/dynamics/collision_concepts.hpp>

namespace opencal::dynamics {

template <typename BaseCollision, typename SourceScheme, typename Lattice>
struct AddSource : BaseCollision {
    using Base = BaseCollision;
    using param_type = typename Base::param_type;
    using Base::Base;

    static constexpr bool has_force = true;
    static constexpr ForceVariant force_variant = SourceScheme::variant;
    static constexpr bool is_scalar_source = is_scalar_source_v<SourceScheme>;

    SourceScheme source_scheme_;

    OPENCAL_HOST_DEV AddSource() : Base(core::real_t(2.0)), source_scheme_() {}
    explicit OPENCAL_HOST_DEV AddSource(core::real_t omega) : Base(omega), source_scheme_() {}
    OPENCAL_HOST_DEV AddSource(core::real_t omega, SourceScheme scheme)
        : Base(omega), source_scheme_(scheme) {}

    // =========================================================================
    // 统一 6 参数 — dispatch on is_scalar_source
    // =========================================================================
    OPENCAL_HOST_DEV void operator()(
        const core::real_t f_in[],
        core::real_t rho,
        const core::real_t u[],
        const core::real_t force[],
        const void* d_params,
        core::real_t f_out[]) const
    {
        if constexpr (is_scalar_source) {
            // ============================================================
            // 标量源项: force[0] = μ (化学势)
            // ============================================================
            Base::operator()(f_in, rho, u, force, d_params, f_out);

            core::real_t omega;
            if (d_params != nullptr)
                omega = Base::get_omega(d_params);
            else
                omega = this->omega;

            source_scheme_.apply_source_term(f_in, rho, u, force[0], omega, f_out);
        } else {
            // ============================================================
            // 矢量力模式 — 与 AddForce 行为完全相同 (静态调用)
            // ============================================================
            core::real_t tau, omega;
            if (d_params != nullptr) {
                tau   = Base::get_tau(d_params);
                omega = Base::get_omega(d_params);
            } else {
                tau   = core::real_t(1) / this->omega;
                omega = this->omega;
            }

            if constexpr (SourceScheme::mode == ForceMode::VelocityShift) {
                // 1) 有效速度
                core::real_t u_eff[Lattice::D];
                SourceScheme::compute_effective_velocity(u, force, rho, tau, u_eff);

                // 2) 委托给 Base
                Base::operator()(f_in, rho, u_eff, force, d_params, f_out);

                // 3) 碰撞后源项
                if constexpr (SourceScheme::has_post_collision_source_term) {
                    SourceScheme::compute_source_term(f_in, rho, u, force, omega, f_out);
                }
            } else {
                // SourceTerm 模式
                Base::operator()(f_in, rho, u, force, d_params, f_out);
                SourceScheme::compute_source_term(f_in, rho, u, force, omega, f_out);
            }
        }
    }
};

} // namespace opencal::dynamics
