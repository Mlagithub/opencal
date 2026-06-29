#pragma once
// ============================================================================
//  lift_to_moment_space.hpp — LiftToMomentSpace 组合子
// ============================================================================
//  将分布空间碰撞提升到矩空间。
//
//  f → M·f (to_moments) → relax_moments → M⁻¹·m' (to_populations)
//
//  ⚠ param_type = Transform::param_type (如 DeviceMrtParams),
//    不是 Base 的 DeviceBgkParams。所有静态参数访问方法均需显式覆盖。

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/dynamics/collision_concepts.hpp>
#include <OpenCAL/domain/field_view.hpp>

namespace opencal::dynamics {

template <typename BaseCollision, typename Transform>
struct LiftToMomentSpace : BaseCollision {
    using Base = BaseCollision;
    using Lattice = typename Transform::Lattice;
    using param_type = typename Transform::param_type;
    static constexpr bool moment_space = true;

    // ── Propagate force_variant from Transform ──
    static constexpr ForceVariant force_variant =
        get_force_variant<Transform>::value;

    OPENCAL_HOST_DEV LiftToMomentSpace() : Base(core::real_t(2.0)) {}
    explicit LiftToMomentSpace(core::real_t omega) : Base(omega) {}

    // ── ZCS macro compute (仅当 Transform 声明 force_variant==Zcs 时存在) ──
    //    与 AddSource 中的 ZCS 路径一致: ρ 从 MacroView 读取, j 从 f_in 计算,
    //    u = j/ρ (无半力修正), 物理速度 u+F/(2ρ) 写入 MacroView.
    template <int Dim = Lattice::D,
              std::enable_if_t<get_force_variant<Transform>::value
                               == ForceVariant::Zcs && (Dim >= 1), int> = 0>
    void compute_and_write_macro(
        const core::real_t f_in[], core::Index idx,
        [[maybe_unused]] const ExtraDataView* extra,
        core::real_t& rho_r, core::real_t u[],
        domain::MacroView& macro,
        const core::Vector<core::real_t, Lattice::D>& force) const
    {
        rho_r = macro.rho(idx);
        core::real_t j[Lattice::D] = {};
        for (int i = 0; i < Lattice::Q; ++i) {
            core::real_t fi = f_in[i];
            for (int d = 0; d < Lattice::D; ++d)
                j[d] += fi * static_cast<core::real_t>(Lattice::c_at(i, d));
        }
        core::real_t inv_rho = core::real_t(1) / rho_r;
        for (int d = 0; d < Lattice::D; ++d) u[d] = j[d] * inv_rho;
        macro.ux(idx) = u[0] + force[0] * inv_rho * core::real_t(0.5);
        if constexpr (Lattice::D >= 2)
            macro.uy(idx) = u[1] + force[1] * inv_rho * core::real_t(0.5);
        if constexpr (Lattice::D >= 3)
            macro.uz(idx) = u[2] + force[2] * inv_rho * core::real_t(0.5);
    }

    // ── 核心碰撞 (统一 8 参数) ──
    OPENCAL_HOST_DEV void operator()(
        const core::real_t f_in[], core::real_t rho,
        const core::real_t u[],
        [[maybe_unused]] const core::real_t force[],
        const void* d_params, core::real_t f_out[],
        [[maybe_unused]] core::Index idx = 0,
        [[maybe_unused]] const ExtraDataView* extra = nullptr) const
    {
        core::real_t m[Lattice::Q];

        if constexpr (Transform::is_velocity_dependent) {
            Transform::to_moments(f_in, u, m);
        } else {
            Transform::to_moments(f_in, m);
        }

        // 获取松弛率 (GPU: 从 d_params; CPU: Transform 构造默认参数)
        param_type local_params =
            (d_params != nullptr)
            ? *static_cast<const param_type*>(d_params)
            : Transform::make_default_params(this->omega);

        core::real_t m_out[Lattice::Q];

        if constexpr (has_extended_relax_v<Transform, Lattice>) {
            // Transform 自行处理：平衡态 + 力 + 松弛
            // (标准 Transform 不提供此类方法, 由 PhaseMrtTransform 等扩展实现)
            Transform::extended_relax(m, rho, u, force, local_params,
                                      m_out, idx, extra);
        } else {
            core::real_t m_eq[Lattice::Q];
            Transform::equilibrium(rho, u, m_eq);
            Transform::relax_moments(m, m_eq, local_params, m_out);
        }

        Transform::to_populations(m_out, f_out);
    }

    // ── 参数访问 (使用 Transform::param_type) ──
    OPENCAL_HOST_DEV static core::real_t get_tau(const void* d_params) {
        if (!d_params) return core::real_t(0.5);
        return Transform::get_shear_tau(*static_cast<const param_type*>(d_params));
    }
    OPENCAL_HOST_DEV static core::real_t get_omega(const void* d_params) {
        return core::real_t(1) / get_tau(d_params);
    }
    OPENCAL_HOST_DEV static core::Vector<core::real_t, Lattice::D> get_body_force(
        const void*) { return {}; }

    OPENCAL_HOST_DEV static core::real_t get_shear_tau(const void* d_params) {
        if (!d_params) return core::real_t(0.5);
        return Transform::get_shear_tau(*static_cast<const param_type*>(d_params));
    }
    OPENCAL_HOST_DEV static void modify_shear_params(param_type& p, core::real_t tau_eff) {
        Transform::modify_shear_params(p, tau_eff);
    }

    // 设备参数构造 (委托给 Transform, 忽略 body_force — 矩空间模型力通过 AddForce)
    static param_type make_device_params(
        core::real_t omega, const core::Vector<core::real_t, 3>& /*body_force*/)
    {
        return Transform::make_default_params(omega);
    }

    // 默认参数 (CPU 路径 d_params==nullptr 时使用)
    static param_type make_default_params(core::real_t omega) {
        return Transform::make_default_params(omega);
    }
};

} // namespace opencal::dynamics
