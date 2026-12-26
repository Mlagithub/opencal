#pragma once

#include <OpenCAL/boundaries/boundary_condition.hpp>
#include <OpenCAL/core/face_direction.hpp>
#include <OpenCAL/representation/pdf/view.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <vector>
#include <algorithm>
#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>

namespace opencal::boundaries::pdf::inlet_outlet::outflow {

template <typename Lattice>
class ZeroGradientOutlet : public DistributionBoundaryCondition {
public:
  ZeroGradientOutlet(opencal::representation::pdf::PdfView<Lattice> &pdfs,
                     core::span<const core::Index> indices, core::FaceDirection direction)
      : pdfs_(pdfs), indices_(indices.begin(), indices.end()), direction_(direction)
  {
  }

    /// Factory constructor (matches IBoundaryCondition registry builder signature)
  ZeroGradientOutlet(opencal::representation::pdf::PdfView<Lattice> &pdfs,
                     opencal::representation::pdf::MacroView & /*macro*/,
                     const domain::FlagField & /*flag_field*/,
                     core::span<const core::Index> indices, const preprocessing::ZoneDescriptor &zd,
                     core::Index /*Nx*/, core::Index /*Ny*/, core::Index /*Nz*/)
      : pdfs_(pdfs), indices_(indices.begin(), indices.end()),
        direction_(core::face_direction(zd.wall_axis, zd.wall_dir))
  {
  }

    void apply(StepStage stage, core::span<const core::Index> /*nodes*/, const core::BoundaryContext& context) override {
        if (stage != StepStage::ApplyBoundary) return;
        const int parity = context.parity;
        const core::LatticeIndex step = core::offset(direction_);
        const domain::GridGeometry grid(pdfs_.nx(), pdfs_.ny(), pdfs_.nz());
        for (core::Index idx : indices_) {
            const core::LatticeIndex cell = grid.coords(idx);
            const int nx = std::clamp(cell.x + step.x, 0, static_cast<int>(pdfs_.nx()) - 1);
            const int ny = std::clamp(cell.y + step.y, 0, static_cast<int>(pdfs_.ny()) - 1);
            const int nz = std::clamp(cell.z + step.z, 0, static_cast<int>(pdfs_.nz()) - 1);
            const core::Index inner_idx = grid.flat_index(core::LatticeIndex{nx, ny, nz});

            for (int i = 0; i < Lattice::Q; ++i) {
                pdfs_.f(idx, i, parity) = pdfs_.f(inner_idx, i, parity);
            }
        }
    }

private:
    opencal::representation::pdf::PdfView<Lattice>& pdfs_;
    std::vector<core::Index> indices_;
    core::FaceDirection direction_;
};

// ── Self-registration ────────────────────────────────────────────────
// NOLINTBEGIN(cert-err58-cpp)
OPENCAL_REGISTER_BOUNDARY(ZeroGradientOutlet, core::lattice::D2Q5,
                 (opencal::representation::pdf::PdfView<core::lattice::D2Q5>&, opencal::representation::pdf::MacroView&,
                  const domain::FlagField&, core::span<const core::Index>,
                  const preprocessing::ZoneDescriptor&,
                  core::Index, core::Index, core::Index),
                 BoundaryKind::ZeroGradientOutlet, zg_d2q5);
OPENCAL_REGISTER_BOUNDARY(ZeroGradientOutlet, core::lattice::D2Q9,
                 (opencal::representation::pdf::PdfView<core::lattice::D2Q9>&, opencal::representation::pdf::MacroView&,
                  const domain::FlagField&, core::span<const core::Index>,
                  const preprocessing::ZoneDescriptor&,
                  core::Index, core::Index, core::Index),
                 BoundaryKind::ZeroGradientOutlet, zg_d2q9);
OPENCAL_REGISTER_BOUNDARY(ZeroGradientOutlet, core::lattice::D3Q7,
                 (opencal::representation::pdf::PdfView<core::lattice::D3Q7>&, opencal::representation::pdf::MacroView&,
                  const domain::FlagField&, core::span<const core::Index>,
                  const preprocessing::ZoneDescriptor&,
                  core::Index, core::Index, core::Index),
                 BoundaryKind::ZeroGradientOutlet, zg_d3q7);
OPENCAL_REGISTER_BOUNDARY(ZeroGradientOutlet, core::lattice::D3Q19,
                 (opencal::representation::pdf::PdfView<core::lattice::D3Q19>&, opencal::representation::pdf::MacroView&,
                  const domain::FlagField&, core::span<const core::Index>,
                  const preprocessing::ZoneDescriptor&,
                  core::Index, core::Index, core::Index),
                 BoundaryKind::ZeroGradientOutlet, zg_d3q19);
OPENCAL_REGISTER_BOUNDARY(ZeroGradientOutlet, core::lattice::D3Q27,
                 (opencal::representation::pdf::PdfView<core::lattice::D3Q27>&, opencal::representation::pdf::MacroView&,
                  const domain::FlagField&, core::span<const core::Index>,
                  const preprocessing::ZoneDescriptor&,
                  core::Index, core::Index, core::Index),
                 BoundaryKind::ZeroGradientOutlet, zg_d3q27);
// NOLINTEND(cert-err58-cpp)

} // namespace opencal::boundaries::pdf::inlet_outlet::outflow
