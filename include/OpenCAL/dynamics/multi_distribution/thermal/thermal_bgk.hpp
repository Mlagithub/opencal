#pragma once

#include <OpenCAL/backend/executor.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/safety_guards.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/dynamics/multi_distribution/thermal/thermal_equilibrium.hpp>
#include <OpenCAL/dynamics/multi_distribution/thermal/thermal_macroscopic.hpp>
#include <OpenCAL/dynamics/pdf_collision_operator.hpp>
#include <OpenCAL/dynamics/relaxation/relaxation_kernel.hpp>
#include <OpenCAL/interfaces/ICollisionOperator.hpp>
#include <OpenCAL/representation/pdf/view.hpp>

#include <array>
#include <cmath>
#include <cstdint>

namespace opencal::dynamics::thermal
{

    /**
     * @brief Macro writer for the thermal distribution.
     *
     * Temperature is the zeroth moment of g and is independent of the fluid
     * density: it is written straight to the temperature field.  The velocity is
     * the coupled fluid velocity, not a moment of g, so it is read from the fluid
     * macroscopic field.
     */
    template <typename ThermalLattice> struct ThermalMacroWriter
    {
        opencal::representation::pdf::ScalarView &temperature;
        const opencal::representation::pdf::MacroView &fluid_macro;

        inline relaxation::MacroState<ThermalLattice::D> operator()(
            const std::array<core::real_t, ThermalLattice::Q> &g_in, core::Index idx,
            const ChannelStorage * /*extra*/,
            const core::Vector<core::real_t, ThermalLattice::D> & /*force*/) const
        {
            const auto g_accessor = [&](int i) { return g_in[i]; };

            relaxation::MacroState<ThermalLattice::D> state;
            state.value = compute_temperature<ThermalLattice>(g_accessor);
            temperature(idx) = state.value;

            state.u[0] = fluid_macro.ux(idx);
            state.u[1] = fluid_macro.uy(idx);
            if constexpr (ThermalLattice::D >= 3)
                state.u[2] = fluid_macro.uz(idx);

            return state;
        }
    };

    /**
     * @brief Stability guard for the temperature distribution.
     *
     * Temperature is a passive scalar and may legitimately be negative, so the
     * positivity check that applies to a density is deliberately absent.  Only two
     * failure modes are reported:
     *   - a non-finite temperature, mapped to ERR_NAN_DENSITY;
     *   - the thermal Mach limit |u|² >= cs_T², mapped to ERR_MACH_EXCEEDED.
     * ERR_NEGATIVE_DENSITY is never raised on this path.
     */
    template <typename ThermalLattice> struct ThermalGuardPolicy
    {
        inline std::uint64_t operator()(core::real_t T, core::real_t u_sq, core::Index idx) const
        {
#ifdef OPENCAL_ENABLE_HOT_SAFETY_GUARDS
            const std::uint64_t mask =
                static_cast<std::uint64_t>(std::isnan(T)) * relaxation::ERR_NAN_DENSITY |
                static_cast<std::uint64_t>(u_sq >= ThermalLattice::cs_sq) *
                    relaxation::ERR_MACH_EXCEEDED;

            if (std::isnan(T))
                OPENCAL_DEBUG("STABILITY: T=NaN at idx=", (idx));
            if (u_sq >= ThermalLattice::cs_sq)
                OPENCAL_DEBUG("STABILITY: |u|^2=", (u_sq), " >= cs_T^2=", (ThermalLattice::cs_sq),
                              " at idx=", (idx));
            return mask;
#else
            (void)T;
            (void)u_sq;
            (void)idx;
            return 0;
#endif
        }
    };

    /**
     * @brief BGK collapse for the thermal distribution.
     *
     *   g_out[i] = g_in[i] - ω_T · (g_in[i] - g_i^eq(T, u))
     *
     * The equilibrium is evaluated from the temperature and the coupled fluid
     * velocity carried in the MacroState.
     */
    template <typename ThermalLattice> struct ThermalCollapse
    {
        core::real_t omega_T;

        inline std::array<core::real_t, ThermalLattice::Q> operator()(
            const std::array<core::real_t, ThermalLattice::Q> &g_in,
            const relaxation::MacroState<ThermalLattice::D> &state, core::Index /*idx*/,
            const ChannelStorage * /*extra*/,
            const core::Vector<core::real_t, ThermalLattice::D> & /*force*/) const
        {
            std::array<core::real_t, ThermalLattice::Q> g_out;
            for (int i = 0; i < ThermalLattice::Q; ++i)
            {
                const core::real_t geq = compute_geq<ThermalLattice>(i, state.value, state.u);
                g_out[i] = g_in[i] - omega_T * (g_in[i] - geq);
            }
            return g_out;
        }
    };

    /**
     * @brief BGK collision operator for the thermal advection-diffusion LBM.
     *
     * Evolves a second set of populations g_i on a reduced lattice (D2Q5/D3Q7)
     * to solve the advection-diffusion equation for temperature:
     *
     *   ∂T/∂t + u · ∇T = α · ∇²T
     *
     * where u is the fluid velocity (from the Navier-Stokes solver) and
     * α = cs_T² · (τ_T - 0.5) is the thermal diffusivity.
     *
     * The operator only supplies the three strategies; streaming, the parity
     * contract and the stability-mask accumulation live in the shared kernel.
     *
     * @tparam ThermalLattice  Reduced lattice (D2Q5 for 2D, D3Q7 for 3D).
     */
    template <typename ThermalLattice>
    class ThermalBgkOperator final
        : public core::ICollisionOperator<opencal::representation::pdf::PdfView<ThermalLattice>,
                                          PdfCollisionContext<ThermalLattice>>
    {
      public:
        using view_t = opencal::representation::pdf::PdfView<ThermalLattice>;
        using context_t = PdfCollisionContext<ThermalLattice>;

        /**
         * @param temperature Macroscopic temperature field (write).
         * @param fluid_macro Fluid macroscopic field (read: velocity u).
         * @param omega_T     Thermal relaxation frequency (1/τ_T).
         */
        ThermalBgkOperator(opencal::representation::pdf::ScalarView &temperature,
                           const opencal::representation::pdf::MacroView &fluid_macro,
                           core::real_t omega_T)
            : temperature_(temperature), fluid_macro_(fluid_macro), omega_T_(omega_T)
        {
        }

        void relax(view_t view, core::span<const core::Index> nodes,
                   const context_t &context) override
        {
            const int current_parity = context.parity;

            const ThermalMacroWriter<ThermalLattice> macro_writer{temperature_, fluid_macro_};
            const ThermalGuardPolicy<ThermalLattice> guard_policy{};
            const ThermalCollapse<ThermalLattice> collapse{omega_T_};

            err_mask_ = backend::run_for_each_mask(
                context.backend, nodes,
                [&](core::Index idx)
                {
                    std::uint64_t local = 0;
                    // 物理面包络位于全局域之外，没有邻居会写入它；必须按壁面闭合，
                    // 否则分块后边界节点会读入未更新的包络分布。
                    relaxation::gather_then_collapse_custom<ThermalLattice>(
                        view, idx, current_parity, macro_writer, guard_policy, collapse, local,
                        core::Vector<core::real_t, ThermalLattice::D>{}, nullptr,
                        context.flag_field);
                    return local;
                });
        }

        std::uint64_t last_error_mask() const override
        {
            return err_mask_;
        }

      private:
        opencal::representation::pdf::ScalarView &temperature_;
        const opencal::representation::pdf::MacroView &fluid_macro_;
        core::real_t omega_T_;
        std::uint64_t err_mask_ = 0;
    };

} // namespace opencal::dynamics::thermal
