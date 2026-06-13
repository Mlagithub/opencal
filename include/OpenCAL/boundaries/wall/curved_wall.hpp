#pragma once

#include <OpenCAL/core/interfaces/IBoundaryProcessor.hpp>
#include <OpenCAL/core/component_factory.hpp>
#include <OpenCAL/domain/field_view.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>
#include <OpenCAL/preprocessing/link_detector.hpp>
#include <OpenCAL/boundaries/wall/interpolated_bb.hpp>
#include <span>
#include <memory>
#include <unordered_map>

namespace opencal::boundaries::wall {

/**
 * @brief Curved wall boundary condition — LinkDetector + InterpolatedBB.
 *
 * This boundary processor handles the full curved-boundary pipeline:
 *   1. Runs LinkDetector (cold path) to compute cut-link data (q, normal)
 *      for every SOLID_CURVED node adjacent to FLUID.
 *   2. Creates an InterpolatedBB (hot path) that applies Bouzidi
 *      interpolated bounce-back at each time step.
 *
 * Registered as "CurvedWall" in the ComponentFactory so YAML configs can
 * use `boundary: "CurvedWall"` directly on Cylinder / Sphere zones.
 *
 * @tparam Lattice  Lattice descriptor (D2Q9, D3Q19, D3Q27).
 */
template <typename Lattice>
class CurvedWall : public core::IBoundaryProcessor {
public:
    /// Standard factory constructor (matches IBoundaryProcessor ComponentFactory signature).
    CurvedWall(domain::PdfView<Lattice>& pdfs,
               domain::MacroView& /*macro*/,
               const domain::FlagField& flag_field,
               std::span<const core::Index> /*indices*/,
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

    void apply(int parity) override {
        if (ibb_)
            ibb_->apply(parity);
    }

private:
    std::unique_ptr<InterpolatedBB<Lattice>> ibb_;
};

// ── Self-registration ────────────────────────────────────────────────
// NOLINTBEGIN(cert-err58-cpp)
OPENCAL_REGISTER(core::IBoundaryProcessor, CurvedWall, core::lattice::D2Q9,
                 (domain::PdfView<core::lattice::D2Q9>&, domain::MacroView&,
                  const domain::FlagField&, std::span<const core::Index>,
                  const preprocessing::ZoneDescriptor&,
                  core::Index, core::Index, core::Index),
                 "CurvedWall", cw_d2q9);
OPENCAL_REGISTER(core::IBoundaryProcessor, CurvedWall, core::lattice::D3Q19,
                 (domain::PdfView<core::lattice::D3Q19>&, domain::MacroView&,
                  const domain::FlagField&, std::span<const core::Index>,
                  const preprocessing::ZoneDescriptor&,
                  core::Index, core::Index, core::Index),
                 "CurvedWall", cw_d3q19);
OPENCAL_REGISTER(core::IBoundaryProcessor, CurvedWall, core::lattice::D3Q27,
                 (domain::PdfView<core::lattice::D3Q27>&, domain::MacroView&,
                  const domain::FlagField&, std::span<const core::Index>,
                  const preprocessing::ZoneDescriptor&,
                  core::Index, core::Index, core::Index),
                 "CurvedWall", cw_d3q27);
// NOLINTEND(cert-err58-cpp)

} // namespace opencal::boundaries::wall
