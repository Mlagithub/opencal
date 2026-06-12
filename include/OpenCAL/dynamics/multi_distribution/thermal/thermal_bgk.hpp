#pragma once

#include <OpenCAL/core/component_factory.hpp>
#include <OpenCAL/core/interfaces/IDynamics.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/safety_guards.hpp>
#include <OpenCAL/domain/field_view.hpp>
#include <OpenCAL/domain/neighbor_index.hpp>
#include <OpenCAL/dynamics/multi_distribution/thermal/thermal_equilibrium.hpp>
#include <OpenCAL/dynamics/multi_distribution/thermal/thermal_macroscopic.hpp>
#include <array>
#include <span>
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
 * @tparam ThermalLattice  Reduced lattice (D2Q5 for 2D, D3Q7 for 3D).
 */
template <typename ThermalLattice>
class ThermalBgkDynamics : public core::IDynamics {
public:
    /**
     * @param g_pdfs      Thermal distribution field (read/write).
     * @param temperature Macroscopic temperature field (write).
     * @param fluid_macro Fluid macroscopic field (read: velocity u).
     * @param omega_T     Thermal relaxation frequency (1/τ_T).
     * @param Nx,Ny,Nz    Grid dimensions.
     */
    ThermalBgkDynamics(domain::PdfView<ThermalLattice>& g_pdfs,
                       domain::ScalarView& temperature,
                       const domain::MacroView& fluid_macro,
                       core::real_t omega_T)
        : g_pdfs_(g_pdfs), temperature_(temperature),
          fluid_macro_(fluid_macro),
          omega_T_(omega_T)
    {}

    void collide_and_stream_batch(
        std::span<const core::Index> indices, int current_parity) override
    {
        constexpr int Q = ThermalLattice::Q;
        constexpr int D = ThermalLattice::D;
        const int next_parity = 1 - current_parity;

        err_mask_ = 0;

        for (core::Index idx : indices) {
            // ===== Phase 1: Gather g_i from neighbors =====
            std::array<core::real_t, Q> g_in;

            for (int i = 0; i < Q; ++i) {
                int gather_dir = ThermalLattice::opp[i];
                auto opt_neighbor = domain::neighbor_index<ThermalLattice>(
                    idx, gather_dir,
                    g_pdfs_.nx(), g_pdfs_.ny(), g_pdfs_.nz(),
                    g_pdfs_.per_x(), g_pdfs_.per_y(), g_pdfs_.per_z());

                if (opt_neighbor) {
                    g_in[i] = g_pdfs_.f(*opt_neighbor, i, current_parity);
                } else {
                    // Bounce-back fallback: use local opp population
                    g_in[i] = g_pdfs_.f(idx, ThermalLattice::opp[i], current_parity);
                }
            }

            // ===== Phase 2: Collapse — T → g_eq → relax → write =====

            // Compute macroscopic temperature
            auto g_accessor = [&](int i) { return g_in[i]; };
            core::real_t T = compute_temperature<ThermalLattice>(g_accessor);

            // Stability guard
#ifdef OPENCAL_ENABLE_HOT_SAFETY_GUARDS
            if (T < 0.0)        err_mask_ |= (1ULL << 0);
            if (std::isnan(T))  err_mask_ |= (1ULL << 1);
#endif

            // Write temperature
            temperature_(idx) = T;

            // Get fluid velocity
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
                g_pdfs_.f(idx, i, next_parity) = g_out;
            }
        }
    }

    uint64_t last_error_mask() const override { return err_mask_; }

    /// Thermal diffusivity: α = cs_T² · (τ_T - 0.5)
    core::real_t thermal_diffusivity() const {
        return ThermalLattice::cs_sq * (1.0 / omega_T_ - 0.5);
    }

private:
    domain::PdfView<ThermalLattice>& g_pdfs_;
    domain::ScalarView& temperature_;
    const domain::MacroView& fluid_macro_;
    core::real_t omega_T_;
    uint64_t err_mask_ = 0;
};

// ── Self-registration ────────────────────────────────────────────────
// NOLINTBEGIN(cert-err58-cpp)
OPENCAL_REGISTER(core::IDynamics, ThermalBgkDynamics, core::lattice::D2Q5,
                 (domain::PdfView<core::lattice::D2Q5> &, domain::ScalarView &,
                  const domain::MacroView &, core::real_t),
                 "ThermalBGK", thermal_bgk_d2q5);
OPENCAL_REGISTER(core::IDynamics, ThermalBgkDynamics, core::lattice::D3Q7,
                 (domain::PdfView<core::lattice::D3Q7> &, domain::ScalarView &,
                  const domain::MacroView &, core::real_t),
                 "ThermalBGK", thermal_bgk_d3q7);
// NOLINTEND(cert-err58-cpp)

} // namespace opencal::dynamics::thermal
