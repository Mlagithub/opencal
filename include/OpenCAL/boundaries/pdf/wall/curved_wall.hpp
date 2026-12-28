#pragma once

#include <OpenCAL/boundaries/boundary_condition.hpp>
#include <OpenCAL/boundaries/boundary_spec.hpp>
#include <OpenCAL/boundaries/pdf/pdf_boundary_projector.hpp>
#include <OpenCAL/boundaries/pdf/wall/interpolated_bb.hpp>
#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/preprocessing/cut_link_plan.hpp>
#include <OpenCAL/representation/pdf/view.hpp>

#include <memory>
#include <unordered_map>

namespace opencal::boundaries::pdf::wall
{

    /**
     * @brief Curved wall boundary condition — LinkDetector + InterpolatedBB.
     *
     * This boundary processor handles the full curved-boundary pipeline:
     *   1. Runs LinkDetector (cold path) to compute cut-link data (q, normal)
     *      for every SOLID_CURVED node adjacent to FLUID.
     *   2. Creates an InterpolatedBB (hot path) that applies Bouzidi
     *      interpolated bounce-back at each time step.
     *
     * Registered as "CurvedWall" in the core::Registry so YAML configs can
     * use `boundary: "CurvedWall"` directly on Cylinder / Sphere zones.
     *
     * @tparam Lattice  Lattice descriptor (D2Q9, D3Q19, D3Q27).
     */
    template <typename Lattice> class CurvedWall : public DistributionBoundaryCondition
    {
      public:
        /// Projector constructor driven by the shared boundary spec.
        CurvedWall(opencal::representation::pdf::PdfView<Lattice> &pdfs,
                   opencal::representation::pdf::MacroView & /*macro*/,
                   const domain::FlagField &flag_field, const BoundarySpec &spec,
                   core::Index /*Nx*/, core::Index /*Ny*/, core::Index /*Nz*/)
        {
            // 切链路按块内存邻接构造：流体格属于本块内区，壁面取它在内存里的邻格，
            // 周期接缝与厚 halo 的多个周期图像都自然落在正确的那一格上。
            std::unordered_map<core::Index, std::vector<core::SurfaceData>> cut_links;
            if (spec.indicator && spec.block && spec.global_grid)
            {
                const auto plan = preprocessing::build_block_curved_links<Lattice>(
                    *spec.indicator, spec.domain_min, spec.spacing, flag_field, *spec.block,
                    *spec.global_grid);
                cut_links = preprocessing::LinkDetector<Lattice>::by_wall(plan.links);
            }
            ibb_ = std::make_unique<InterpolatedBB<Lattice>>(pdfs, std::move(cut_links));
        }

        void apply(StepStage stage, core::span<const core::Index> /*nodes*/,
                   const core::BoundaryContext &context) override
        {
            if (stage != StepStage::ApplyBoundary)
                return;
            const int parity = context.parity;
            if (ibb_)
                ibb_->apply(stage, core::span<const core::Index>{}, context);
        }

      private:
        std::unique_ptr<InterpolatedBB<Lattice>> ibb_;
    };

    // ── Self-registration ────────────────────────────────────────────────
    // NOLINTBEGIN(cert-err58-cpp)
    OPENCAL_REGISTER_PDF_BOUNDARY(CurvedWall, core::lattice::D2Q9, BoundaryKind::CurvedWall,
                                  cw_d2q9);
    OPENCAL_REGISTER_PDF_BOUNDARY(CurvedWall, core::lattice::D3Q19, BoundaryKind::CurvedWall,
                                  cw_d3q19);
    OPENCAL_REGISTER_PDF_BOUNDARY(CurvedWall, core::lattice::D3Q27, BoundaryKind::CurvedWall,
                                  cw_d3q27);
    // NOLINTEND(cert-err58-cpp)

} // namespace opencal::boundaries::pdf::wall
