#pragma once

#include <OpenCAL/boundaries/boundary_condition.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <OpenCAL/representation/pdf/view.hpp>

#include <vector>

namespace opencal::boundaries
{

    /**
     * @brief Simple Dirichlet boundary condition setting distributions to equilibrium.
     *
     * @note For production use, prefer NEE or regularized velocity inlet.
     *       This is a first-order scheme suitable only for teaching examples.
     *
     * @tparam Lattice The lattice descriptor (e.g. D2Q9, D3Q19, D3Q27)
     */
    template <typename Lattice> class EquilibriumVelocity : public DistributionBoundaryCondition
    {
      public:
        EquilibriumVelocity(opencal::representation::pdf::PdfView<Lattice> &pdfs,
                            opencal::representation::pdf::MacroView &macro,
                            core::span<const core::Index> indices, core::real_t rho_target,
                            core::Vector<core::real_t, Lattice::D> u_target)
            : pdfs_(pdfs), macro_(macro), indices_(indices.begin(), indices.end()),
              rho_target_(rho_target), u_target_(u_target)
        {
        }

        void apply(StepStage stage, core::span<const core::Index> /*nodes*/,
                   const core::BoundaryContext &context) override
        {
            if (stage != StepStage::ApplyBoundary)
                return;
            const int parity = context.parity;
            for (core::Index idx : indices_)
            {
                macro_.rho(idx) = rho_target_;
                macro_.template set_velocity<Lattice::D>(idx, u_target_);

                for (int i = 0; i < Lattice::Q; ++i)
                {
                    core::real_t feq = dynamics::compute_feq<Lattice>(i, rho_target_, u_target_);
                    pdfs_.f(idx, i, parity) = feq;
                }
            }
        }

      private:
        opencal::representation::pdf::PdfView<Lattice> &pdfs_;
        opencal::representation::pdf::MacroView &macro_;
        std::vector<core::Index> indices_;
        core::real_t rho_target_;
        core::Vector<core::real_t, Lattice::D> u_target_;
    };

} // namespace opencal::boundaries
