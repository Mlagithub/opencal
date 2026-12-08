#pragma once

#include <OpenCAL/backend/executor.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/safety_guards.hpp>
#include <OpenCAL/representation/pdf/view.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/dynamics/multi_distribution/thermal/thermal_equilibrium.hpp>
#include <OpenCAL/dynamics/multi_distribution/thermal/thermal_macroscopic.hpp>
#include <OpenCAL/dynamics/pdf_collision_operator.hpp>
#include <OpenCAL/interfaces/ICollisionOperator.hpp>
#include <array>
#include <cstdint>

namespace opencal::dynamics::thermal {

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
 * The collision uses single-relaxation-time (BGK):
 *
 *   g_out[i] = g_in[i] - ω_T · (g_in[i] - g_i^eq(T, u_fluid))
 *
 * with g_i^eq = w_i · T · (1 + c_i·u / cs_T²).
 *
 * @tparam ThermalLattice  Reduced lattice (D2Q5 for 2D, D3Q7 for 3D).
 */
template <typename ThermalLattice>
class ThermalBgkOperator final
    : public core::ICollisionOperator<
          opencal::representation::pdf::PdfView<ThermalLattice>,
          PdfCollisionContext<ThermalLattice>> {
public:
    using view_t = opencal::representation::pdf::PdfView<ThermalLattice>;
    using context_t = PdfCollisionContext<ThermalLattice>;

    /**
     * @param temperature Macroscopic temperature field (write).
     * @param fluid_macro Fluid macroscopic field (read: velocity u).
     * @param omega_T     Thermal relaxation frequency (1/τ_T).
     */
    ThermalBgkOperator(opencal::representation::pdf::ScalarView& temperature,
                       const opencal::representation::pdf::MacroView& fluid_macro,
                       core::real_t omega_T)
        : temperature_(temperature),
          fluid_macro_(fluid_macro),
          omega_T_(omega_T)
    {}

    void relax(view_t view,
               core::span<const core::Index> nodes,
               const context_t& context) override {
        constexpr int Q = ThermalLattice::Q;
        constexpr int D = ThermalLattice::D;
        const int current_parity = context.parity;
        const int next_parity = 1 - current_parity;

        err_mask_ = backend::run_for_each_mask(
            context.backend, nodes, [&](core::Index idx) {
                std::uint64_t local = 0;

                // ===== Phase 1: Gather g_i from neighbors =====
                std::array<core::real_t, Q> g_in;

                for (int i = 0; i < Q; ++i) {
                    int gather_dir = ThermalLattice::opp[i];
                    auto opt_neighbor =
                        domain::BlockDomain::neighbor_static<ThermalLattice>(
                            idx, gather_dir,
                            view.nx(), view.ny(), view.nz(),
                            view.per_x(), view.per_y(), view.per_z());

                    if (opt_neighbor) {
                        g_in[i] = view.f(*opt_neighbor, i, current_parity);
                    } else {
                        // Bounce-back fallback: use local opp population
                        g_in[i] = view.f(idx, ThermalLattice::opp[i],
                                         current_parity);
                    }
                }

                // ===== Phase 2: Collapse — T → g_eq → relax → write =====

                auto g_accessor = [&](int i) { return g_in[i]; };
                core::real_t T = compute_temperature<ThermalLattice>(g_accessor);

                // Stability guard
#ifdef OPENCAL_ENABLE_HOT_SAFETY_GUARDS
                if (T < 0.0)       local |= (1ULL << 0);
                if (std::isnan(T)) local |= (1ULL << 1);
#endif

                temperature_(idx) = T;

                core::Vector<core::real_t, D> u_fluid;
                u_fluid[0] = fluid_macro_.ux(idx);
                u_fluid[1] = fluid_macro_.uy(idx);
                if constexpr (D >= 3) {
                    u_fluid[2] = fluid_macro_.uz(idx);
                }

                // BGK relaxation: g_out = g_in - ω_T * (g_in - g_eq)
                for (int i = 0; i < Q; ++i) {
                    core::real_t geq = compute_geq<ThermalLattice>(i, T, u_fluid);
                    core::real_t g_out = g_in[i] - omega_T_ * (g_in[i] - geq);
                    view.f(idx, i, next_parity) = g_out;
                }

                return local;
            });
    }

    std::uint64_t last_error_mask() const override { return err_mask_; }

private:
    opencal::representation::pdf::ScalarView& temperature_;
    const opencal::representation::pdf::MacroView& fluid_macro_;
    core::real_t omega_T_;
    std::uint64_t err_mask_ = 0;
};

} // namespace opencal::dynamics::thermal
