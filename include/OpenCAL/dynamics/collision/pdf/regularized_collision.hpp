#pragma once
// ============================================================================
//  regularized_collision.hpp — RegularizedCollision 叶节点 (CPU + GPU)
// ============================================================================
//
//  Regularized LBM (Latt & Chopard 2006):
//    1. 计算非平衡应力 Π_{αβ}^neq
//    2. Hermite 重构 f_in_reg = f_eq + (Hermite 投影的 f_neq)
//    3. BGK 碰撞: f_out = f_reg - ω·(f_reg - f_eq)
//
//  此模型不是矩空间变换 — 必须实现为独立叶节点。
//
//  统一 8 参数签名:
//    operator()(f_in, rho, u, force, d_params, f_out, idx, extra)
// ============================================================================

#include <OpenCAL/backend/gpu_dynamics.hpp>
#include <OpenCAL/core/math/tensor.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/dynamics/collision_concepts.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <OpenCAL/dynamics/macroscopic.hpp>

namespace opencal::dynamics
{

    template <typename Lattice> struct RegularizedCollision : DefaultMacroCompute<Lattice>
    {
        using param_type = backend::DeviceRegularizedParams;

        static constexpr bool has_force = false;
        static constexpr bool has_sgs = false;
        static constexpr bool has_multiphase = false;
        static constexpr bool moment_space = false;
        static constexpr SgsVariant sgs_variant = SgsVariant::None;
        static constexpr ForceVariant force_variant = ForceVariant::None;

        core::real_t omega;

        OPENCAL_HOST_DEV RegularizedCollision() : omega(core::real_t(2.0))
        {
        }
        explicit RegularizedCollision(core::real_t omega_) : omega(omega_)
        {
        }

        /// Regularized collision rebuilds the distribution around the equilibrium,
        /// so the momentum follows the shifted equilibrium velocity completely.
        /// The source therefore supplies only the other half of the force.
        OPENCAL_HOST_DEV core::real_t source_momentum_omega(const void *) const
        {
            return core::real_t(1);
        }

        // ---- 核心碰撞 (统一 8 参数) ----
        OPENCAL_HOST_DEV void operator()(
            const core::real_t f_in[], core::real_t rho, const core::real_t u[],
            [[maybe_unused]] const core::real_t force[], const void *d_params, core::real_t f_out[],
            [[maybe_unused]] core::Index idx = 0,
            [[maybe_unused]] const ChannelStorage *extra = nullptr) const
        {
            constexpr int Q = Lattice::Q;
            constexpr int D = Lattice::D;

            core::real_t omega_eff =
                (d_params != nullptr) ? static_cast<const param_type *>(d_params)->omega : omega;

            // 1) 计算 f_eq + 非平衡应力 Π_neq
            core::real_t feq[Q];
            core::Tensor2<D, core::real_t> Pi{};
            for (int i = 0; i < Q; ++i)
            {
                feq[i] = opencal::dynamics::compute_feq<Lattice>(i, rho, u);
                core::real_t f_neq = f_in[i] - feq[i];
                for (int a = 0; a < D; ++a)
                {
                    core::real_t ca = static_cast<core::real_t>(Lattice::c_at(i, a));
                    for (int b = 0; b < D; ++b)
                    {
                        core::real_t cb = static_cast<core::real_t>(Lattice::c_at(i, b));
                        Pi(a, b) += ca * cb * f_neq;
                    }
                }
            }

            // 2) Hermite 重构: f_reg = f_eq + Q_{αβ}·Π_{αβ}
            core::real_t cs4 = Lattice::cs_sq * Lattice::cs_sq;
            core::real_t inv2cs4 = core::real_t(0.5) / cs4;
            core::real_t f_reg[Q];
            for (int i = 0; i < Q; ++i)
            {
                core::real_t Qab = 0;
                for (int a = 0; a < D; ++a)
                {
                    core::real_t ca = static_cast<core::real_t>(Lattice::c_at(i, a));
                    for (int b = 0; b < D; ++b)
                    {
                        core::real_t cb = static_cast<core::real_t>(Lattice::c_at(i, b));
                        core::real_t delta_ab = (a == b) ? Lattice::cs_sq : 0;
                        Qab += (ca * cb - delta_ab) * Pi(a, b);
                    }
                }
                f_reg[i] = feq[i] + Lattice::w_at(i) * inv2cs4 * Qab;
            }

            // 3) BGK 碰撞在重构后的分布上
            for (int i = 0; i < Q; ++i)
                f_out[i] = f_reg[i] - omega_eff * (f_reg[i] - feq[i]);
        }

        // ---- 参数访问 (与 BgkCollision 相同 — 单松弛时间) ----
        OPENCAL_HOST_DEV static core::real_t get_tau(const void *d_params)
        {
            if (d_params == nullptr)
                return core::real_t(0.5);
            return core::real_t(1) / static_cast<const param_type *>(d_params)->omega;
        }
        OPENCAL_HOST_DEV static core::real_t get_omega(const void *d_params)
        {
            if (d_params == nullptr)
                return core::real_t(2.0);
            return static_cast<const param_type *>(d_params)->omega;
        }
        OPENCAL_HOST_DEV static core::Vector<core::real_t, Lattice::D> get_body_force(const void *)
        {
            return {};
        }

        // ---- 剪切感知接口 ----
        OPENCAL_HOST_DEV static core::real_t get_shear_tau(const void *d_params)
        {
            return get_tau(d_params);
        }
        OPENCAL_HOST_DEV static void modify_shear_params(param_type &p, core::real_t tau_eff)
        {
            p.omega = core::real_t(1) / tau_eff;
        }

        // ---- 参数构造 ----
        static param_type make_device_params(core::real_t omega,
                                             const core::Vector<core::real_t, 3> & /*body_force*/)
        {
            return {omega};
        }
        static param_type make_default_params(core::real_t omega)
        {
            return {omega};
        }
    };

} // namespace opencal::dynamics
