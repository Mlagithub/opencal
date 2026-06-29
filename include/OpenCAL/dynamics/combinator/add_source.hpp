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
#include <OpenCAL/dynamics/extra_data_view.hpp>
#include <OpenCAL/dynamics/extra_data_handles.hpp>
#include <OpenCAL/domain/field_view.hpp>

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
    // 统一 8 参数 — dispatch on is_scalar_source
    // =========================================================================
    OPENCAL_HOST_DEV void operator()(
        const core::real_t f_in[],
        core::real_t rho,
        const core::real_t u[],
        const core::real_t force[],
        const void* d_params,
        core::real_t f_out[],
        [[maybe_unused]] core::Index idx = 0,
        [[maybe_unused]] const ExtraDataView* extra = nullptr) const
    {
        if constexpr (is_scalar_source) {
            // ============================================================
            // 标量源项: force[0] = μ (化学势)
            // ============================================================
            Base::operator()(f_in, rho, u, force, d_params, f_out, idx, extra);

            core::real_t omega;
            if (d_params != nullptr)
                omega = Base::get_omega(d_params);
            else
                omega = this->omega;

            source_scheme_.apply_source_term(f_in, rho, u, force, omega, f_out, idx, extra);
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
                Base::operator()(f_in, rho, u_eff, force, d_params, f_out, idx, extra);

                // 3) 碰撞后源项
                if constexpr (SourceScheme::has_post_collision_source_term) {
                    SourceScheme::compute_source_term(f_in, rho, u, force, omega, f_out, idx, extra);
                }
            } else {
                // SourceTerm 模式
                Base::operator()(f_in, rho, u, force, d_params, f_out, idx, extra);
                SourceScheme::compute_source_term(f_in, rho, u, force, omega, f_out, idx, extra);
            }
        }
    }

    // =========================================================================
    //  MacroCompute 接口
    // =========================================================================
    //
    //  为两类算子提供自定义宏观量计算，绕过默认的 compute_rho + compute_velocity
    //  (relaxation_kernel.hpp 中的默认路径假定 Σf_in = 密度，但以下算子不满足):
    //
    //  1. 标量源项 (ChemicalPotentialSource): rho = Σf_in = φ (序参数),
    //     u = 对等分布宏观速度 (通过 advection_macro_handle_ 获取).
    //     force[] 承载化学势梯度，不做半力修正。
    //
    //  2. ZCS 多相流体 (ZcsForce / ForceVariant::Zcs):
    //     Σf_in ≠ ρ — 密度 ρ(φ) 已由 PhaseFieldCoupling 写入 macro.rho。
    //     我们直接读取 macro.rho，从 f_in 计算动量，应用标准半力修正。
    //
    //  两版本通过互斥的 SFINAE 守卫区分。

    /// 存储提供平流速度的对等分布宏场句柄（-1 = 未设置）。
    /// 由 init_fields() 在 ExtraDataView 注册阶段设置。
    /// 仅在标量源项模式下有意义。
    int advection_macro_handle_ = -1;

    void set_advection_macro_handle(int h) { advection_macro_handle_ = h; }

    // ── Version 1: 标量源项 (is_scalar_source == true) ──
    template <int D = Lattice::D,
              std::enable_if_t<is_scalar_source && (D >= 1), int> = 0>
    void compute_and_write_macro(
        const core::real_t f_in[],
        core::Index idx,
        const ExtraDataView* extra,
        core::real_t& rho,
        core::real_t u[],
        domain::MacroView& macro,
        const core::Vector<core::real_t, Lattice::D>& /*force*/) const
    {
        // (1) 序参数 φ = Σ g_i
        rho = 0;
        #pragma unroll
        for (int i = 0; i < Lattice::Q; ++i) rho += f_in[i];

        // ── Sanitize φ: NaN/inf → 0, clamp extreme overshoots ──
        if (std::isnan(rho) || std::isinf(rho)) {
            rho = core::real_t(0);
        }
        // Clamp φ to physically plausible range (prevent numerical runaway)
        if (rho > core::real_t(100)) rho = core::real_t(100);
        if (rho < core::real_t(-100)) rho = core::real_t(-100);

        // (2) 平流速度 = 对等分布宏观速度
        const int h = advection_macro_handle_;
        if (extra && h >= 0) {
            u[0] = extra->macro_ux_ptr(h) ? extra->macro_ux_ptr(h)[idx]
                   : core::real_t(0);
            if constexpr (D >= 2) {
                u[1] = extra->macro_uy_ptr(h) ? extra->macro_uy_ptr(h)[idx]
                       : core::real_t(0);
            }
            if constexpr (D >= 3) {
                u[2] = extra->macro_uz_ptr(h) ? extra->macro_uz_ptr(h)[idx]
                       : core::real_t(0);
            }
        } else {
            #pragma unroll
            for (int d = 0; d < D; ++d) u[d] = core::real_t(0);
        }
        // ── Sanitize advection velocity: NaN/inf → 0 ──
        #pragma unroll
        for (int d = 0; d < D; ++d) {
            if (std::isnan(u[d]) || std::isinf(u[d])) u[d] = core::real_t(0);
        }

        // (3) 写入 MacroView — 不做半力修正。直接写分量避免临时 Vector 构造。
        macro.rho(idx) = rho;
        macro.ux(idx) = u[0];
        if constexpr (D >= 2) macro.uy(idx) = u[1];
        if constexpr (D >= 3) macro.uz(idx) = u[2];

        // (4) 同步 phi 到 ScalarView（供耦合/润湿 BC 读取）
        if (extra) {
            core::real_t* phi_out = extra->scalar_out_ptr(extra_handles::ORDER_PARAMETER);
            if (phi_out) phi_out[idx] = rho;
        }
    }

    // ── Version 2: ZCS 多相流体 (ForceVariant::Zcs, is_scalar_source == false) ──
    //  ZCS 平衡态 g_i^eq = α_i(p) + s_i(ρ,u) 中 α_i(p) 只编码压力。
    //  Σ g_i ≠ ρ — 物理密度 ρ(φ) 已由 PhaseFieldCoupling 写入 macro.rho。
    //  此方法读取 macro.rho 而**不覆盖**它，仅计算并写入速度分量。
    //
    //  关键约定（与 relaxation_kernel.hpp 默认路径一致）:
    //   - 输出参数 u[] = j/ρ  (原始动量速度，**不做**半力修正)
    //     → 此值传入 relax()，由 AddSource::operator() 内部进行 Guo 力位移
    //   - MacroView 写入 u_phy = j/ρ + F/(2ρ)  (物理速度，含半力修正)
    //     → 供诊断/输出使用
    //  如果在 u[] 中加入半力修正，AddSource 的 Guo 位移会重复加力，
    //  在低密度 (ρ~0.01) 下产生 O(1/ρ²) 级别的速度爆炸。
    template <int D = Lattice::D,
              std::enable_if_t<!is_scalar_source
                             && SourceScheme::variant == ForceVariant::Zcs
                             && (D >= 1), int> = 0>
    void compute_and_write_macro(
        const core::real_t f_in[],
        core::Index idx,
        const ExtraDataView* /*extra*/,
        core::real_t& rho,
        core::real_t u[],
        domain::MacroView& macro,
        const core::Vector<core::real_t, Lattice::D>& force) const
    {
        // (1) rho = ρ(φ) — 已由 PhaseFieldCoupling 设置在 macro 中
        rho = macro.rho(idx);

        // (2) 动量 j = Σ c_i g_i (ZCS 第一矩仍为动量)
        core::real_t j[D] = {};
        for (int i = 0; i < Lattice::Q; ++i) {
            core::real_t fi = f_in[i];
            for (int d = 0; d < D; ++d) {
                j[d] += fi * static_cast<core::real_t>(Lattice::c_at(i, d));
            }
        }

        // (3) u = j / rho  (原始动量速度，不做半力修正)
        //     半力修正由 AddSource::operator() 的 Guo 位移负责:
        //     u_eff = u + τ * F / rho
        core::real_t inv_rho = core::real_t(1) / rho;
        for (int d = 0; d < D; ++d) {
            u[d] = j[d] * inv_rho;
        }

        // (4) 写入物理速度到 MacroView (含半力修正，与默认路径一致)
        macro.ux(idx) = u[0] + force[0] * inv_rho * core::real_t(0.5);
        if constexpr (D >= 2) macro.uy(idx) = u[1] + force[1] * inv_rho * core::real_t(0.5);
        if constexpr (D >= 3) macro.uz(idx) = u[2] + force[2] * inv_rho * core::real_t(0.5);
    }
};

} // namespace opencal::dynamics
