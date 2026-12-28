#pragma once
// ============================================================================
//  add_source.hpp — AddSource 组合子 (矢量力 / 标量源项, CPU + GPU)
// ============================================================================
//
//  为任意 Base 碰撞算子添加源项方案 (矢量力或标量化学势)。
//  统一 6 参数签名: operator()(f_in, rho, u, force, d_params, f_out)
//
//  矢量力模式 (is_scalar == false):
//    VelocityShift (如 Guo):
//      1. u_eff = u + F / (2 rho)   (半力速度)
//      2. Base::operator()(f_in, rho, u_eff, force, d_params, f_out)
//      3. 如有碰撞后源项: f_out += S(f_in, rho, u_eff, force, rate)
//    SourceTerm (通用后碰撞源项):
//      1. Base::operator()(f_in, rho, u, force, d_params, f_out)
//      2. f_out += S(f_in, rho, u, force, omega)
//
//  标量源项模式 (is_scalar == true):
//    force[0] 承载标量源项值 (如化学势 μ)
//    1. Base::operator()(f_in, rho, u, force, d_params, f_out)
//    2. f_out += source_scheme_.apply_source_term(...)
// ============================================================================

#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/dynamics/channel.hpp>
#include <OpenCAL/dynamics/collision_concepts.hpp>
#include <OpenCAL/dynamics/macroscopic.hpp>
#include <OpenCAL/representation/pdf/view.hpp>

namespace opencal::dynamics
{

    template <typename BaseCollision, typename SourceScheme, typename Lattice>
    struct AddSource : BaseCollision
    {
        using Base = BaseCollision;
        using param_type = typename Base::param_type;
        using Base::Base;
        // Bring in DefaultMacroCompute's compute_and_write_macro for vector
        // forces; the scalar-source override is SFINAE-guarded below.
        using Base::compute_and_write_macro;

        static constexpr bool has_force = true;
        static constexpr ForceVariant force_variant = SourceScheme::variant;
        static constexpr bool is_scalar_source = is_scalar_source_v<SourceScheme>;

        SourceScheme source_scheme_;

        OPENCAL_HOST_DEV AddSource() : Base(core::real_t(2.0)), source_scheme_()
        {
        }
        explicit OPENCAL_HOST_DEV AddSource(core::real_t omega) : Base(omega), source_scheme_()
        {
        }
        OPENCAL_HOST_DEV AddSource(core::real_t omega, SourceScheme scheme)
            : Base(omega), source_scheme_(scheme)
        {
        }

        // =========================================================================
        // 统一 8 参数 — dispatch on is_scalar_source
        // =========================================================================
        OPENCAL_HOST_DEV void operator()(
            const core::real_t f_in[], core::real_t rho, const core::real_t u[],
            const core::real_t force[], const void *d_params, core::real_t f_out[],
            [[maybe_unused]] core::Index idx = 0,
            [[maybe_unused]] const ChannelStorage *channels = nullptr) const
        {
            if constexpr (is_scalar_source)
            {
                // ============================================================
                // 标量源项: force[0] = μ (化学势)
                // ============================================================
                Base::operator()(f_in, rho, u, force, d_params, f_out, idx, channels);

                core::real_t omega;
                if (d_params != nullptr)
                    omega = Base::get_omega(d_params);
                else
                    omega = this->omega;

                source_scheme_.apply_source_term(f_in, rho, u, force, omega, f_out, idx, channels);
            }
            else
            {
                // ============================================================
                // 矢量力模式 — 由 SourceScheme 决定速度位移或碰撞后源项
                // ============================================================
                core::real_t tau, omega;
                if (d_params != nullptr)
                {
                    tau = Base::get_tau(d_params);
                    omega = Base::get_omega(d_params);
                }
                else
                {
                    tau = core::real_t(1) / this->omega;
                    omega = this->omega;
                }

                if constexpr (SourceScheme::mode == ForceMode::VelocityShift)
                {
                    // 1) 有效速度
                    core::real_t u_eff[Lattice::D];
                    SourceScheme::compute_effective_velocity(u, force, rho, tau, u_eff);

                    // 2) 委托给 Base
                    Base::operator()(f_in, rho, u_eff, force, d_params, f_out, idx, channels);

                    // 3) 碰撞后源项 — Guo 源项与平衡态使用同一半力速度 u_eff。
                    //    源项的动量部分按 (1 - rate/2)·F 缩放，其中 rate 是
                    //    Base 碰撞对动量的响应率：BGK/TRT 为对应 ω，MRT 为 0，
                    //    直接以平衡态重构的 Regularized/CentralMoment/Cumulant
                    //    为 1。这样基碰撞贡献 rate·F/2，源项贡献 (1-rate/2)·F，
                    //    两者合计一个完整 F。
                    if constexpr (SourceScheme::has_post_collision_source_term)
                    {
                        if constexpr (SourceScheme::variant == ForceVariant::Guo)
                        {
                            const core::real_t omega_src = this->source_momentum_omega(d_params);
                            SourceScheme::compute_source_term(f_in, rho, u_eff, force, omega_src,
                                                              f_out, idx, channels);
                        }
                        else
                        {
                            SourceScheme::compute_source_term(f_in, rho, u, force, omega, f_out,
                                                              idx, channels);
                        }
                    }
                }
                else
                {
                    // SourceTerm 模式
                    Base::operator()(f_in, rho, u, force, d_params, f_out, idx, channels);
                    SourceScheme::compute_source_term(f_in, rho, u, force, omega, f_out, idx,
                                                      channels);
                }
            }
        }

        // =========================================================================
        //  MacroCompute 接口
        // =========================================================================
        //
        //  标量源项算子 (ChemicalPotentialSource) 的 rho = Σf_in = φ (序参数),
        //  u 取对等分布的宏观速度 (通过 advection_macro_handle_ 获取).
        //  force[] 承载化学势梯度，不做半力修正。
        //
        //  矢量力 (Guo) 与普通碰撞沿用 Base 的 DefaultMacroCompute。

        /// 存储提供平流速度的对等分布宏场句柄（-1 = 未设置）。
        /// 由 initialize_fields() 在 ChannelStorage 绑定阶段设置。
        /// 仅在标量源项模式下有意义。
        int advection_macro_handle_ = -1;

        void set_advection_macro_handle(int h)
        {
            advection_macro_handle_ = h;
        }

        // ── Version 1: 标量源项 (is_scalar_source == true) ──
        template <int D = Lattice::D, std::enable_if_t<is_scalar_source && (D >= 1), int> = 0>
        void compute_and_write_macro(const core::real_t f_in[], core::Index idx,
                                     const ChannelStorage *channels, core::real_t &rho,
                                     core::real_t u[],
                                     opencal::representation::pdf::MacroView &macro,
                                     const core::Vector<core::real_t, Lattice::D> & /*force*/) const
        {
            // (1) 序参数 φ = Σ g_i
            rho = 0;
#pragma unroll
            for (int i = 0; i < Lattice::Q; ++i)
                rho += f_in[i];

            // ── Sanitize φ: NaN/inf → 0, clamp extreme overshoots ──
            if (std::isnan(rho) || std::isinf(rho))
            {
                rho = core::real_t(0);
            }
            // Clamp φ to physically plausible range (prevent numerical runaway)
            if (rho > core::real_t(100))
                rho = core::real_t(100);
            if (rho < core::real_t(-100))
                rho = core::real_t(-100);

            // (2) 平流速度 = 对等分布宏观速度
            const int h = advection_macro_handle_;
            if (channels && h >= 0)
            {
                u[0] = channels->macro_ux_ptr(h) ? channels->macro_ux_ptr(h)[idx] : core::real_t(0);
                if constexpr (D >= 2)
                {
                    u[1] = channels->macro_uy_ptr(h) ? channels->macro_uy_ptr(h)[idx]
                                                     : core::real_t(0);
                }
                if constexpr (D >= 3)
                {
                    u[2] = channels->macro_uz_ptr(h) ? channels->macro_uz_ptr(h)[idx]
                                                     : core::real_t(0);
                }
            }
            else
            {
#pragma unroll
                for (int d = 0; d < D; ++d)
                    u[d] = core::real_t(0);
            }
// ── Sanitize advection velocity: NaN/inf → 0 ──
#pragma unroll
            for (int d = 0; d < D; ++d)
            {
                if (std::isnan(u[d]) || std::isinf(u[d]))
                    u[d] = core::real_t(0);
            }

            // (3) 写入 MacroView — 不做半力修正。直接写分量避免临时 Vector 构造。
            macro.rho(idx) = rho;
            macro.ux(idx) = u[0];
            if constexpr (D >= 2)
                macro.uy(idx) = u[1];
            if constexpr (D >= 3)
                macro.uz(idx) = u[2];

            // (4) 同步 phi 到 ScalarView（供耦合/润湿 BC 读取）
            if (channels)
            {
                core::real_t *phi_out = channels->out_ptr<channel::OrderParameter>();
                if (phi_out)
                    phi_out[idx] = rho;
            }
        }
    };

} // namespace opencal::dynamics
