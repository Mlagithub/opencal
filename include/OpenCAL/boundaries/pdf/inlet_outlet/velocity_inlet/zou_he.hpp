#pragma once

#include <OpenCAL/boundaries/boundary_condition.hpp>
#include <OpenCAL/representation/pdf/view.hpp>

#include <vector>

namespace opencal::boundaries
{

    /**
     * @brief Zou-He Velocity Boundary Condition for D2Q9 (West Inlet / Flow pointing East).
     *
     * Implements the non-equilibrium extrapolation method by Zou and He for a specified
     * macroscopic velocity on the West boundary (x = 0).
     *
     * @tparam Lattice The lattice descriptor (e.g. D2Q9)
     */
    template <typename Lattice> class ZouHeVelocityWest : public DistributionBoundaryCondition
    {
      public:
        ZouHeVelocityWest(opencal::representation::pdf::PdfView<Lattice> &pdfs,
                          opencal::representation::pdf::MacroView &macro,
                          core::span<const core::Index> indices, core::real_t ux, core::real_t uy)
            : pdfs_(pdfs), macro_(macro), indices_(indices.begin(), indices.end()), ux_target_(ux),
              uy_target_(uy)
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
                // For a west boundary, after streaming, the unknown distributions are:
                // f1 (East), f5 (North-East), f8 (South-East).
                // The known distributions are f0, f2, f3, f4, f6, f7.

                core::real_t f0 = pdfs_.f(idx, 0, parity);
                core::real_t f2 = pdfs_.f(idx, 2, parity);
                core::real_t f3 = pdfs_.f(idx, 3, parity);
                core::real_t f4 = pdfs_.f(idx, 4, parity);
                core::real_t f6 = pdfs_.f(idx, 6, parity);
                core::real_t f7 = pdfs_.f(idx, 7, parity);

                // Compute density from knowns and target velocity
                // rho = (f0 + f2 + f4 + 2*(f3 + f6 + f7)) / (1.0 - ux_target_)
                core::real_t rho = (f0 + f2 + f4 + 2.0 * (f3 + f6 + f7)) / (1.0 - ux_target_);

                // Apply Zou-He equations for the unknowns
                core::real_t f1 = f3 + (2.0 / 3.0) * rho * ux_target_;
                core::real_t f5 =
                    f7 - 0.5 * (f2 - f4) + (1.0 / 6.0) * rho * ux_target_ + 0.5 * rho * uy_target_;
                core::real_t f8 =
                    f6 + 0.5 * (f2 - f4) + (1.0 / 6.0) * rho * ux_target_ - 0.5 * rho * uy_target_;

                // Save back macroscopic state
                macro_.rho(idx) = rho;
                macro_.ux(idx) = ux_target_;
                macro_.uy(idx) = uy_target_;

                // Write back corrected distributions
                pdfs_.f(idx, 1, parity) = f1;
                pdfs_.f(idx, 5, parity) = f5;
                pdfs_.f(idx, 8, parity) = f8;
            }
        }

      private:
        opencal::representation::pdf::PdfView<Lattice> &pdfs_;
        opencal::representation::pdf::MacroView &macro_;
        std::vector<core::Index> indices_;
        core::real_t ux_target_;
        core::real_t uy_target_;
    };

    /**
     * @brief Zou-He Velocity Boundary Condition for D2Q9 (North Inlet / Flow pointing South).
     *
     * Implements the non-equilibrium extrapolation method by Zou and He for a specified
     * macroscopic velocity on the North boundary (y = Ny - 1).
     *
     * @tparam Lattice The lattice descriptor (e.g. D2Q9)
     */
    template <typename Lattice> class ZouHeVelocityNorth : public DistributionBoundaryCondition
    {
      public:
        ZouHeVelocityNorth(opencal::representation::pdf::PdfView<Lattice> &pdfs,
                           opencal::representation::pdf::MacroView &macro,
                           core::span<const core::Index> indices, core::real_t ux, core::real_t uy)
            : pdfs_(pdfs), macro_(macro), indices_(indices.begin(), indices.end()), ux_target_(ux),
              uy_target_(uy)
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
                core::real_t f0 = pdfs_.f(idx, 0, parity);
                core::real_t f1 = pdfs_.f(idx, 1, parity);
                core::real_t f2 = pdfs_.f(idx, 2, parity);
                core::real_t f3 = pdfs_.f(idx, 3, parity);
                core::real_t f5 = pdfs_.f(idx, 5, parity);
                core::real_t f6 = pdfs_.f(idx, 6, parity);

                core::real_t rho = (f0 + f1 + f3 + 2.0 * (f2 + f5 + f6)) / (1.0 + uy_target_);

                core::real_t f4 = f2 - (2.0 / 3.0) * rho * uy_target_;
                core::real_t f7 =
                    f5 + 0.5 * (f1 - f3) - 0.5 * rho * ux_target_ - (1.0 / 6.0) * rho * uy_target_;
                core::real_t f8 =
                    f6 - 0.5 * (f1 - f3) + 0.5 * rho * ux_target_ - (1.0 / 6.0) * rho * uy_target_;

                macro_.rho(idx) = rho;
                macro_.ux(idx) = ux_target_;
                macro_.uy(idx) = uy_target_;

                pdfs_.f(idx, 4, parity) = f4;
                pdfs_.f(idx, 7, parity) = f7;
                pdfs_.f(idx, 8, parity) = f8;
            }
        }

      private:
        opencal::representation::pdf::PdfView<Lattice> &pdfs_;
        opencal::representation::pdf::MacroView &macro_;
        std::vector<core::Index> indices_;
        core::real_t ux_target_;
        core::real_t uy_target_;
    };

} // namespace opencal::boundaries
