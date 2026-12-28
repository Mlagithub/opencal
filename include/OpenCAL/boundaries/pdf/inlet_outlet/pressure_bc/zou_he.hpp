#pragma once

#include <OpenCAL/boundaries/boundary_condition.hpp>
#include <OpenCAL/representation/pdf/view.hpp>

#include <vector>

namespace opencal::boundaries::pdf::inlet_outlet::pressure_bc
{

    /**
     * @brief Zou-He pressure (density) boundary condition for D2Q9.
     *
     * Implements the Zou-He algebraic reconstruction for a specified density
     * on a boundary face.  Velocity is extrapolated from the interior.
     *
     * For a West boundary (x = 0) with given ρ_target:
     *   ux = 1 - (f0 + f2 + f4 + 2*(f3 + f6 + f7)) / ρ_target
     *   f1 = f3 + (2/3) * ρ_target * ux
     *   f5 = f7 - 0.5*(f2 - f4) + (1/6)*ρ*ux + 0.5*ρ*uy
     *   f8 = f6 + 0.5*(f2 - f4) + (1/6)*ρ*ux - 0.5*ρ*uy
     *
     * @tparam Lattice  Lattice descriptor (D2Q9).
     */
    template <typename Lattice> class ZouHePressureWest : public DistributionBoundaryCondition
    {
      public:
        ZouHePressureWest(opencal::representation::pdf::PdfView<Lattice> &pdfs,
                          opencal::representation::pdf::MacroView &macro,
                          core::span<const core::Index> indices, core::real_t rho_target)
            : pdfs_(pdfs), macro_(macro), indices_(indices.begin(), indices.end()),
              rho_target_(rho_target)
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
                core::real_t f2 = pdfs_.f(idx, 2, parity);
                core::real_t f3 = pdfs_.f(idx, 3, parity);
                core::real_t f4 = pdfs_.f(idx, 4, parity);
                core::real_t f6 = pdfs_.f(idx, 6, parity);
                core::real_t f7 = pdfs_.f(idx, 7, parity);

                // Velocity from knowns and target density
                core::real_t ux = 1.0 - (f0 + f2 + f4 + 2.0 * (f3 + f6 + f7)) / rho_target_;
                core::real_t uy = 0.0; // Zou-He pressure BC assumes uy = 0 at the boundary

                core::real_t f1 = f3 + (2.0 / 3.0) * rho_target_ * ux;
                core::real_t f5 =
                    f7 - 0.5 * (f2 - f4) + (1.0 / 6.0) * rho_target_ * ux + 0.5 * rho_target_ * uy;
                core::real_t f8 =
                    f6 + 0.5 * (f2 - f4) + (1.0 / 6.0) * rho_target_ * ux - 0.5 * rho_target_ * uy;

                macro_.rho(idx) = rho_target_;
                macro_.ux(idx) = ux;
                macro_.uy(idx) = uy;

                pdfs_.f(idx, 1, parity) = f1;
                pdfs_.f(idx, 5, parity) = f5;
                pdfs_.f(idx, 8, parity) = f8;
            }
        }

      private:
        opencal::representation::pdf::PdfView<Lattice> &pdfs_;
        opencal::representation::pdf::MacroView &macro_;
        std::vector<core::Index> indices_;
        core::real_t rho_target_;
    };

    /**
     * @brief Zou-He pressure boundary (East boundary, x = Nx - 1).
     */
    template <typename Lattice> class ZouHePressureEast : public DistributionBoundaryCondition
    {
      public:
        ZouHePressureEast(opencal::representation::pdf::PdfView<Lattice> &pdfs,
                          opencal::representation::pdf::MacroView &macro,
                          core::span<const core::Index> indices, core::real_t rho_target)
            : pdfs_(pdfs), macro_(macro), indices_(indices.begin(), indices.end()),
              rho_target_(rho_target)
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
                core::real_t f4 = pdfs_.f(idx, 4, parity);
                core::real_t f5 = pdfs_.f(idx, 5, parity);
                core::real_t f8 = pdfs_.f(idx, 8, parity);

                core::real_t ux = (f0 + f2 + f4 + 2.0 * (f1 + f5 + f8)) / rho_target_ - 1.0;
                core::real_t uy = 0.0;

                core::real_t f3 = f1 - (2.0 / 3.0) * rho_target_ * ux;
                core::real_t f6 =
                    f8 - 0.5 * (f2 - f4) - (1.0 / 6.0) * rho_target_ * ux - 0.5 * rho_target_ * uy;
                core::real_t f7 =
                    f5 + 0.5 * (f2 - f4) - (1.0 / 6.0) * rho_target_ * ux + 0.5 * rho_target_ * uy;

                macro_.rho(idx) = rho_target_;
                macro_.ux(idx) = ux;
                macro_.uy(idx) = uy;

                pdfs_.f(idx, 3, parity) = f3;
                pdfs_.f(idx, 6, parity) = f6;
                pdfs_.f(idx, 7, parity) = f7;
            }
        }

      private:
        opencal::representation::pdf::PdfView<Lattice> &pdfs_;
        opencal::representation::pdf::MacroView &macro_;
        std::vector<core::Index> indices_;
        core::real_t rho_target_;
    };

} // namespace opencal::boundaries::pdf::inlet_outlet::pressure_bc
