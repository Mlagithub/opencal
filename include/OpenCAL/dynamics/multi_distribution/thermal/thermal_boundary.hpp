#pragma once

#include <OpenCAL/boundaries/boundary_condition.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/dynamics/multi_distribution/thermal/thermal_equilibrium.hpp>
#include <OpenCAL/representation/pdf/view.hpp>

#include <optional>
#include <vector>

namespace opencal::dynamics::thermal
{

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
    class ThermalDirichletBC : public opencal::boundaries::DistributionBoundaryCondition
    {
      public:
        /**
         * @param g_pdfs      Thermal distribution field.
         * @param temperature  Macroscopic temperature field (write).
         * @param flag_field   Flag field for neighbor checks.
         * @param indices      Boundary node indices.
         * @param Nx,Ny,Nz     Grid dimensions.
         * @param T_wall       Wall temperature.
         */
        ThermalDirichletBC(opencal::representation::pdf::PdfView<ThermalLattice> &g_pdfs,
                           opencal::representation::pdf::ScalarView &temperature,
                           const domain::FlagField &flag_field,
                           core::span<const core::Index> indices, core::real_t T_wall)
            : g_pdfs_(g_pdfs), temperature_(temperature), flag_field_(flag_field),
              indices_(indices.begin(), indices.end()), T_wall_(T_wall)
        {
        }

        void apply(StepStage stage, core::span<const core::Index> /*nodes*/,
                   const core::BoundaryContext &context) override
        {
            if (stage != StepStage::ApplyBoundary)
                return;
            const int parity = context.parity;
            core::Vector<core::real_t, ThermalLattice::D> u_zero{};
            const domain::GridGeometry geometry(g_pdfs_.nx(), g_pdfs_.ny(), g_pdfs_.nz(),
                                                g_pdfs_.per_x(), g_pdfs_.per_y(), g_pdfs_.per_z());
            for (core::Index idx : indices_)
            {
                temperature_(idx) = T_wall_;
                for (int i = 0; i < ThermalLattice::Q; ++i)
                {
                    auto opt_fluid = geometry.neighbor_index<ThermalLattice>(idx, i);
                    if (opt_fluid && flag_field_.get_flag(*opt_fluid) == NodeFlag::FLUID)
                    {
                        int opp = ThermalLattice::opp[i];
                        core::real_t g_opp = g_pdfs_.f(*opt_fluid, opp, parity);
                        g_pdfs_.f(idx, i, parity) = -g_opp + 2.0 * ThermalLattice::w[i] * T_wall_;
                    }
                    else
                    {
                        g_pdfs_.f(idx, i, parity) = compute_geq<ThermalLattice>(i, T_wall_, u_zero);
                    }
                }
            }
        }

        void set_T_wall(core::real_t T)
        {
            T_wall_ = T;
        }
        core::real_t T_wall() const
        {
            return T_wall_;
        }

      private:
        opencal::representation::pdf::PdfView<ThermalLattice> &g_pdfs_;
        opencal::representation::pdf::ScalarView &temperature_;
        const domain::FlagField &flag_field_;
        std::vector<core::Index> indices_;
        core::real_t T_wall_;
    };

} // namespace opencal::dynamics::thermal
