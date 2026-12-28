#pragma once

#include <OpenCAL/boundaries/boundary_condition.hpp>
#include <OpenCAL/domain/force_field.hpp>
#include <OpenCAL/representation/pdf/view.hpp>

namespace opencal::boundaries::pdf::ibm
{

    /**
     * @brief Immersed Boundary Method — body-force coupling.
     *
     * Unlike bounce-back family boundaries, IBM applies a body-force source term
     * to the Navier-Stokes equation rather than reconstructing missing f_i.
     *
     * This is a placeholder stub. Full implementation requires:
     * - Lagrangian marker point management
     * - Spreading/interpolation kernels (Roma, Peskin, etc.)
     * - Per-timestep marker position updates
     *
     * @tparam Lattice
     */
    template <typename Lattice> class IbmBoundary : public DistributionBoundaryCondition
    {
      public:
        IbmBoundary(opencal::representation::pdf::PdfView<Lattice> & /*pdfs*/,
                    opencal::representation::pdf::MacroView & /*macro*/,
                    domain::ForceView & /*force*/)
        {
            // TODO: Phase 9 or later milestone
        }

        void apply(StepStage stage, core::span<const core::Index> /*nodes*/,
                   const core::BoundaryContext & /*context*/) override
        {
            if (stage != StepStage::ApplyBoundary)
                return;
            // TODO: implement IBM force spreading
        }
    };

} // namespace opencal::boundaries::pdf::ibm
