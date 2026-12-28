#pragma once

#include <OpenCAL/boundaries/boundary_condition.hpp>
#include <OpenCAL/representation/pdf/view.hpp>

namespace opencal::boundaries::pdf::inlet_outlet::velocity_inlet
{

    /**
     * @brief Regularized velocity inlet boundary condition.
     *
     * Based on the NEE framework, replaces the non-equilibrium extrapolation
     * with a regularized reconstruction that retains more moment information
     * via Hermite projection in the relaxation step.
     *
     * TODO: Phase 5+ — implement apply() following the regularized scheme.
     *
     * @tparam Lattice The lattice descriptor.
     */
    template <typename Lattice>
    class RegularizedVelocityInlet : public DistributionBoundaryCondition
    {
      public:
        RegularizedVelocityInlet(opencal::representation::pdf::PdfView<Lattice> & /*pdfs*/,
                                 opencal::representation::pdf::MacroView & /*macro*/,
                                 core::span<const core::Index> /*indices*/,
                                 core::Vector<core::real_t, Lattice::D> /*u_target*/)
        {
            // TODO: Phase 5+ implementation
        }

        void apply(StepStage stage, core::span<const core::Index> /*nodes*/,
                   const core::BoundaryContext & /*context*/) override
        {
            if (stage != StepStage::ApplyBoundary)
                return;
            // TODO: implement regularized velocity inlet
        }
    };

} // namespace opencal::boundaries::pdf::inlet_outlet::velocity_inlet
