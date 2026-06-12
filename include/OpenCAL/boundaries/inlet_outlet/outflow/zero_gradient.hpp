#pragma once

#include <OpenCAL/core/interfaces/IBoundaryProcessor.hpp>
#include <OpenCAL/domain/field_view.hpp>
#include <OpenCAL/domain/indexing.hpp>
#include <span>
#include <vector>
#include <algorithm>
#include <OpenCAL/core/component_factory.hpp>
#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>

namespace opencal::boundaries::inlet_outlet::outflow {

template <typename Lattice>
class ZeroGradientOutlet : public core::IBoundaryProcessor {
public:
    ZeroGradientOutlet(domain::PdfView<Lattice>& pdfs,
                       std::span<const core::Index> indices,
                       int dir_x, int dir_y, int dir_z)
        : pdfs_(pdfs), indices_(indices.begin(), indices.end()),
          dir_x_(dir_x), dir_y_(dir_y), dir_z_(dir_z) {}

    /// Factory constructor (matches IBoundaryProcessor ComponentFactory signature)
    ZeroGradientOutlet(domain::PdfView<Lattice>& pdfs,
                       domain::MacroView& /*macro*/,
                       const domain::FlagField& /*flag_field*/,
                       std::span<const core::Index> indices,
                       const preprocessing::ZoneDescriptor& zd,
                       core::Index /*Nx*/, core::Index /*Ny*/, core::Index /*Nz*/)
        : pdfs_(pdfs), indices_(indices.begin(), indices.end()),
          dir_x_((zd.wall_axis == 0) ? zd.wall_dir : 0),
          dir_y_((zd.wall_axis == 1) ? zd.wall_dir : 0),
          dir_z_((zd.wall_axis == 2) ? zd.wall_dir : 0) {}

    void apply(int parity) override {
        for (core::Index idx : indices_) {
            // Convert flat index to coordinates using domain::indexing
            core::Index x, y, z = 0;
            domain::index_to_coord(idx, pdfs_.nx(), pdfs_.ny(), x, y, z);

            int nx = std::clamp(static_cast<int>(x) - dir_x_, 0, static_cast<int>(pdfs_.nx()) - 1);
            int ny = std::clamp(static_cast<int>(y) - dir_y_, 0, static_cast<int>(pdfs_.ny()) - 1);
            int nz = std::clamp(static_cast<int>(z) - dir_z_, 0, static_cast<int>(pdfs_.nz()) - 1);
            core::Index inner_idx = domain::coord_to_index(
                static_cast<core::Index>(nx),
                static_cast<core::Index>(ny),
                static_cast<core::Index>(nz), pdfs_.nx(), pdfs_.ny());

            for (int i = 0; i < Lattice::Q; ++i) {
                pdfs_.f(idx, i, parity) = pdfs_.f(inner_idx, i, parity);
            }
        }
    }

private:
    domain::PdfView<Lattice>& pdfs_;
    std::vector<core::Index> indices_;
    int dir_x_, dir_y_, dir_z_;
};

// ── Self-registration ────────────────────────────────────────────────
// NOLINTBEGIN(cert-err58-cpp)
OPENCAL_REGISTER(core::IBoundaryProcessor, ZeroGradientOutlet, core::lattice::D2Q5,
                 (domain::PdfView<core::lattice::D2Q5>&, domain::MacroView&,
                  const domain::FlagField&, std::span<const core::Index>,
                  const preprocessing::ZoneDescriptor&,
                  core::Index, core::Index, core::Index),
                 "ZeroGradientOutlet", zg_d2q5);
OPENCAL_REGISTER(core::IBoundaryProcessor, ZeroGradientOutlet, core::lattice::D2Q9,
                 (domain::PdfView<core::lattice::D2Q9>&, domain::MacroView&,
                  const domain::FlagField&, std::span<const core::Index>,
                  const preprocessing::ZoneDescriptor&,
                  core::Index, core::Index, core::Index),
                 "ZeroGradientOutlet", zg_d2q9);
OPENCAL_REGISTER(core::IBoundaryProcessor, ZeroGradientOutlet, core::lattice::D3Q7,
                 (domain::PdfView<core::lattice::D3Q7>&, domain::MacroView&,
                  const domain::FlagField&, std::span<const core::Index>,
                  const preprocessing::ZoneDescriptor&,
                  core::Index, core::Index, core::Index),
                 "ZeroGradientOutlet", zg_d3q7);
OPENCAL_REGISTER(core::IBoundaryProcessor, ZeroGradientOutlet, core::lattice::D3Q19,
                 (domain::PdfView<core::lattice::D3Q19>&, domain::MacroView&,
                  const domain::FlagField&, std::span<const core::Index>,
                  const preprocessing::ZoneDescriptor&,
                  core::Index, core::Index, core::Index),
                 "ZeroGradientOutlet", zg_d3q19);
OPENCAL_REGISTER(core::IBoundaryProcessor, ZeroGradientOutlet, core::lattice::D3Q27,
                 (domain::PdfView<core::lattice::D3Q27>&, domain::MacroView&,
                  const domain::FlagField&, std::span<const core::Index>,
                  const preprocessing::ZoneDescriptor&,
                  core::Index, core::Index, core::Index),
                 "ZeroGradientOutlet", zg_d3q27);
// NOLINTEND(cert-err58-cpp)

} // namespace opencal::boundaries::inlet_outlet::outflow
