#pragma once

#include <OpenCAL/core/interfaces/IBoundaryProcessor.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/domain/field_view.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/neighbor_index.hpp>
#include <OpenCAL/dynamics/multi_distribution/thermal/thermal_equilibrium.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <vector>
#include <span>
#include <optional>

namespace opencal::dynamics::thermal {

/**
 * @brief Dirichlet (isothermal) boundary for thermal ADE-LBM.
 *
 * Sets the thermal distributions at wall nodes to equilibrium
 * at the specified wall temperature:
 *
 *   g_i(wall) = g_i^eq(T_wall, u=0)
 *
 * This is a first-order approximation. For higher accuracy,
 * use an anti-bounce-back scheme.
 *
 * @tparam ThermalLattice  D2Q5 or D3Q7.
 */
template <typename ThermalLattice>
class ThermalDirichletBC : public core::IBoundaryProcessor {
public:
    /**
     * @param g_pdfs      Thermal distribution field.
     * @param temperature  Macroscopic temperature field (write).
     * @param flag_field   Flag field for neighbor checks.
     * @param indices      Boundary node indices.
     * @param Nx,Ny,Nz     Grid dimensions.
     * @param T_wall       Wall temperature.
     */
    ThermalDirichletBC(domain::PdfView<ThermalLattice>& g_pdfs,
                       domain::ScalarView& temperature,
                       const domain::FlagField& flag_field,
                       std::span<const core::Index> indices,
                       core::real_t T_wall)
        : g_pdfs_(g_pdfs), temperature_(temperature),
          flag_field_(flag_field),
          indices_(indices.begin(), indices.end()),
          T_wall_(T_wall)
    {}

    void apply(int parity) override
    {
        core::Vector<core::real_t, ThermalLattice::D> u_zero{};
        for (core::Index idx : indices_) {
            temperature_(idx) = T_wall_;
            for (int i = 0; i < ThermalLattice::Q; ++i) {
                auto opt_fluid = domain::neighbor_index<ThermalLattice>(
                    idx, i,
                    g_pdfs_.nx(), g_pdfs_.ny(), g_pdfs_.nz(),
                    g_pdfs_.per_x(), g_pdfs_.per_y(), g_pdfs_.per_z());
                if (opt_fluid && flag_field_.get_flag(*opt_fluid) == core::NodeFlag::FLUID) {
                    int opp = ThermalLattice::opp[i];
                    core::real_t g_opp = g_pdfs_.f(*opt_fluid, opp, parity);
                    g_pdfs_.f(idx, i, parity) = -g_opp + 2.0 * ThermalLattice::w[i] * T_wall_;
                } else {
                    g_pdfs_.f(idx, i, parity) = compute_geq<ThermalLattice>(i, T_wall_, u_zero);
                }
            }
        }
    }

    void set_T_wall(core::real_t T) { T_wall_ = T; }
    core::real_t T_wall() const { return T_wall_; }

private:
    domain::PdfView<ThermalLattice>& g_pdfs_;
    domain::ScalarView& temperature_;
    const domain::FlagField& flag_field_;
    std::vector<core::Index> indices_;
    core::real_t T_wall_;
};

} // namespace opencal::dynamics::thermal
