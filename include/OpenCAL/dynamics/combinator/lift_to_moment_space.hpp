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

#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/dynamics/collision_concepts.hpp>
#include <OpenCAL/dynamics/macroscopic.hpp>
#include <OpenCAL/representation/pdf/view.hpp>

#include <type_traits>

namespace opencal::dynamics
{

    /// A Transform opts into the ZCS macro writer with `static constexpr bool
    /// zcs_macro = true;`.  The trait keeps the generic LiftToMomentSpace free of
    /// a force-variant tag while still exposing the phase-field specialisation.
    template <class T, class = void> struct has_zcs_macro : std::false_type
    {
    };

    template <class T>
    struct has_zcs_macro<T, std::void_t<decltype(T::zcs_macro)>> : std::bool_constant<T::zcs_macro>
    {
    };

    template <typename BaseCollision, typename Transform> struct LiftToMomentSpace : BaseCollision
    {
        using Base = BaseCollision;
        using Lattice = typename Transform::Lattice;
        using param_type = typename Transform::param_type;
        static constexpr bool moment_space = true;

        // ── Propagate force_variant from Transform ──
        static constexpr ForceVariant force_variant = get_force_variant<Transform>::value;

        OPENCAL_HOST_DEV LiftToMomentSpace() : Base(core::real_t(2.0))
        {
        }
        explicit LiftToMomentSpace(core::real_t omega) : Base(omega)
        {
        }

        // Bring in DefaultMacroCompute's compute_and_write_macro for non-ZCS
        // transforms where the SFINAE-guarded override below is disabled
        using Base::compute_and_write_macro;

        // ── ZCS macro compute (仅当 Transform 声明 zcs_macro==true 时存在) ──
        //  Delegates to shared compute_and_write_macro_zcs<Lattice> (macroscopic.hpp).
        template <int Dim = Lattice::D,
                  std::enable_if_t<has_zcs_macro<Transform>::value && (Dim >= 1), int> = 0>
        void compute_and_write_macro(const core::real_t f_in[], core::Index idx,
                                     [[maybe_unused]] const ChannelStorage *channels,
                                     core::real_t &rho_r, core::real_t u[],
                                     opencal::representation::pdf::MacroView &macro,
                                     const core::Vector<core::real_t, Lattice::D> &force) const
        {
            compute_and_write_macro_zcs<Lattice>(f_in, idx, rho_r, u, macro, force);
        }

        // ── 核心碰撞 (统一 8 参数) ──
        OPENCAL_HOST_DEV void operator()(
            const core::real_t f_in[], core::real_t rho, const core::real_t u[],
            [[maybe_unused]] const core::real_t force[], const void *d_params, core::real_t f_out[],
            [[maybe_unused]] core::Index idx = 0,
            [[maybe_unused]] const ChannelStorage *channels = nullptr) const
        {
            core::real_t m[Lattice::Q];

            if constexpr (Transform::is_velocity_dependent)
            {
                Transform::to_moments(f_in, u, m);
            }
            else
            {
                Transform::to_moments(f_in, m);
            }

            // 获取松弛率 (GPU: 从 d_params; CPU: Transform 构造默认参数)
            param_type local_params = (d_params != nullptr)
                                          ? *static_cast<const param_type *>(d_params)
                                          : Transform::make_default_params(this->omega);

            core::real_t m_out[Lattice::Q];

            // Unified: every Transform provides relax().
            // Default delegates to equilibrium() + relax_moments().
            // PhaseMrtTransform overrides with single-step ZCS handling.
            Transform::relax(m, rho, u, force, local_params, m_out, idx, channels);

            Transform::to_populations(m_out, f_out);
        }

        // ── 参数访问 (使用 Transform::param_type) ──
        OPENCAL_HOST_DEV static core::real_t get_tau(const void *d_params)
        {
            if (!d_params)
                return core::real_t(0.5);
            return Transform::get_shear_tau(*static_cast<const param_type *>(d_params));
        }
        OPENCAL_HOST_DEV static core::real_t get_omega(const void *d_params)
        {
            return core::real_t(1) / get_tau(d_params);
        }
        template <typename T, typename = void> struct has_body_force_member : std::false_type
        {
        };
        template <typename T>
        struct has_body_force_member<T, std::void_t<decltype(std::declval<const T &>().body_force)>>
            : std::true_type
        {
        };

        OPENCAL_HOST_DEV static core::Vector<core::real_t, Lattice::D> get_body_force(
            const void *d_params)
        {
            if constexpr (has_body_force_member<param_type>::value)
            {
                if (!d_params)
                    return {};
                const auto &bf = static_cast<const param_type *>(d_params)->body_force;
                core::Vector<core::real_t, Lattice::D> out{};
                for (int d = 0; d < Lattice::D; ++d)
                    out[d] = bf[d];
                return out;
            }
            else
            {
                (void)d_params;
                return {};
            }
        }

        OPENCAL_HOST_DEV static core::real_t get_shear_tau(const void *d_params)
        {
            if (!d_params)
                return core::real_t(0.5);
            return Transform::get_shear_tau(*static_cast<const param_type *>(d_params));
        }
        OPENCAL_HOST_DEV static void modify_shear_params(param_type &p, core::real_t tau_eff)
        {
            Transform::modify_shear_params(p, tau_eff);
        }

        // 设备参数构造 (委托给 Transform, 忽略 body_force — 矩空间模型力通过 AddSource)
        static param_type make_device_params(core::real_t omega,
                                             const core::Vector<core::real_t, 3> & /*body_force*/)
        {
            return Transform::make_default_params(omega);
        }

        // 默认参数 (CPU 路径 d_params==nullptr 时使用)
        static param_type make_default_params(core::real_t omega)
        {
            return Transform::make_default_params(omega);
        }

        /// Rate at which the moment collision lets the momentum follow a shifted
        /// equilibrium.  Conserved-moment rules return zero, rules that rebuild
        /// around the equilibrium return one, and BGK-like rules return their
        /// relaxation rate.  The Guo source scales its momentum contribution with
        /// (1 - rate/2) so that collision plus source always advances the raw
        /// momentum by one full force step.
        OPENCAL_HOST_DEV core::real_t source_momentum_omega(const void *d_params) const
        {
            const param_type params = (d_params != nullptr)
                                          ? *static_cast<const param_type *>(d_params)
                                          : Transform::make_default_params(this->omega);
            return Transform::source_momentum_omega(params);
        }
    };

} // namespace opencal::dynamics
