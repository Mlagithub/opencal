#pragma once

#include <OpenCAL/boundaries/boundary_condition.hpp>
#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/representation/pdf/view.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>
#include <OpenCAL/preprocessing/link_detector.hpp>
#include <OpenCAL/boundaries/pdf/wall/interpolated_bb.hpp>
#include <memory>
#include <unordered_map>

namespace opencal::boundaries::pdf::wall {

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
template <typename Lattice>
class CurvedWall : public DistributionBoundaryCondition {
public:
    /// Standard factory constructor (matches IBoundaryCondition registry builder signature).
    CurvedWall(opencal::representation::pdf::PdfView<Lattice>& pdfs,
               opencal::representation::pdf::MacroView& /*macro*/,
               const domain::FlagField& flag_field,
               core::span<const core::Index> /*indices*/,
               const preprocessing::ZoneDescriptor& zd,
               core::Index Nx, core::Index Ny, core::Index Nz)
    {
        // Run LinkDetector on the cold path to compute cut-links
        if (zd.indicator) {
            preprocessing::LinkDetector<Lattice> detector(
                flag_field, *zd.indicator,
                Nx, Ny, Nz,
                zd.domain_min, zd.dx);
            auto links = detector.detect();
            auto cut_links = preprocessing::LinkDetector<Lattice>::by_wall(links);
            ibb_ = std::make_unique<InterpolatedBB<Lattice>>(pdfs, std::move(cut_links));
        } else {
            // No indicator — create an empty IBB (no cut-links → no-op)
            ibb_ = std::make_unique<InterpolatedBB<Lattice>>(
                pdfs,
                std::unordered_map<core::Index, std::vector<core::SurfaceData>>{});
        }
    }

    void apply(core::StepStage stage, core::span<const core::Index> /*nodes*/, const core::BoundaryContext& context) override {
        if (stage != core::StepStage::ApplyBoundary) return;
        const int parity = context.parity;
        if (ibb_)
            ibb_->apply(stage, core::span<const core::Index>{}, context);
    }

private:
    std::unique_ptr<InterpolatedBB<Lattice>> ibb_;
};

// ── Self-registration ────────────────────────────────────────────────
// NOLINTBEGIN(cert-err58-cpp)
OPENCAL_REGISTER(DistributionBoundaryCondition, CurvedWall, core::lattice::D2Q9,
                 (opencal::representation::pdf::PdfView<core::lattice::D2Q9>&, opencal::representation::pdf::MacroView&,
                  const domain::FlagField&, core::span<const core::Index>,
                  const preprocessing::ZoneDescriptor&,
                  core::Index, core::Index, core::Index),
                 "CurvedWall", cw_d2q9);
OPENCAL_REGISTER(DistributionBoundaryCondition, CurvedWall, core::lattice::D3Q19,
                 (opencal::representation::pdf::PdfView<core::lattice::D3Q19>&, opencal::representation::pdf::MacroView&,
                  const domain::FlagField&, core::span<const core::Index>,
                  const preprocessing::ZoneDescriptor&,
                  core::Index, core::Index, core::Index),
                 "CurvedWall", cw_d3q19);
OPENCAL_REGISTER(DistributionBoundaryCondition, CurvedWall, core::lattice::D3Q27,
                 (opencal::representation::pdf::PdfView<core::lattice::D3Q27>&, opencal::representation::pdf::MacroView&,
                  const domain::FlagField&, core::span<const core::Index>,
                  const preprocessing::ZoneDescriptor&,
                  core::Index, core::Index, core::Index),
                 "CurvedWall", cw_d3q27);
// NOLINTEND(cert-err58-cpp)

} // namespace opencal::boundaries::pdf::wall
