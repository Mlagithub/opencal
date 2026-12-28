#pragma once

#include <OpenCAL/boundaries/boundary_condition.hpp>
#include <OpenCAL/representation/pdf/view.hpp>

namespace opencal::boundaries::pdf::inlet_outlet::pressure_bc
{

    /**
     * @brief NEE-based pressure boundary condition.
     *
     * Symmetric to velocity_inlet/nee.hpp: the known quantity is rho (pressure)
     * instead of velocity.  Velocity is extrapolated from the interior domain.
     *
     * TODO: Phase 5+ — implement apply() following the NEE pressure scheme.
     *
     * @tparam Lattice The lattice descriptor.
     */
    template <typename Lattice> class NeePressureBC : public DistributionBoundaryCondition
    {
      public:
        NeePressureBC(opencal::representation::pdf::PdfView<Lattice> & /*pdfs*/,
                      opencal::representation::pdf::MacroView & /*macro*/,
                      core::span<const core::Index> /*indices*/, core::real_t /*rho_target*/)
        {
            // TODO: Phase 5+ implementation
        }

        void apply(StepStage stage, core::span<const core::Index> /*nodes*/,
                   const core::BoundaryContext & /*context*/) override
        {
            if (stage != StepStage::ApplyBoundary)
                return;
            // TODO: implement NEE pressure boundary condition
        }
    };

} // namespace opencal::boundaries::pdf::inlet_outlet::pressure_bc
