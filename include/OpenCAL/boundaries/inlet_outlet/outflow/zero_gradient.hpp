#pragma once

#include <OpenCAL/core/interfaces/IBoundaryProcessor.hpp>
#include <OpenCAL/domain/field.hpp>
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
                       int dir_x, int dir_y, int dir_z,
                       core::Index Nx, core::Index Ny, core::Index Nz = 1)
        : pdfs_(pdfs), indices_(indices.begin(), indices.end()),
          dir_x_(dir_x), dir_y_(dir_y), dir_z_(dir_z),
          Nx_(Nx), Ny_(Ny), Nz_(Nz) {}

    void apply(int parity) override {
        for (core::Index idx : indices_) {
            // Convert flat index to coordinates using domain::indexing
            core::Index x, y, z = 0;
            domain::index_to_coord(idx, Nx_, Ny_, Nz_, x, y, z);

            int nx = std::clamp(static_cast<int>(x) - dir_x_, 0, static_cast<int>(Nx_) - 1);
            int ny = std::clamp(static_cast<int>(y) - dir_y_, 0, static_cast<int>(Ny_) - 1);
            int nz = std::clamp(static_cast<int>(z) - dir_z_, 0, static_cast<int>(Nz_) - 1);
            core::Index inner_idx = domain::coord_to_index(
                static_cast<core::Index>(nx),
                static_cast<core::Index>(ny),
                static_cast<core::Index>(nz), Nx_, Ny_);

            for (int i = 0; i < Lattice::Q; ++i) {
                pdfs_.f(idx, i, parity) = pdfs_.f(inner_idx, i, parity);
            }
        }
    }

    // 自注册
    inline static const bool _registered = [] {
        return core::ComponentFactory<core::IBoundaryProcessor,
            domain::PdfView<Lattice>&, domain::MacroView&, const domain::FlagField&,
            std::span<const core::Index>, const preprocessing::ZoneDescriptor&,
            core::Index, core::Index, core::Index
        >::instance().regist("ZeroGradientOutlet", [](auto& p, [[maybe_unused]] auto& m, [[maybe_unused]] auto& ff, auto idx, auto& zd, auto Nx, auto Ny, auto Nz) {
            int dx = (zd.wall_axis == 0) ? zd.wall_dir : 0;
            int dy = (zd.wall_axis == 1) ? zd.wall_dir : 0;
            int dz = (zd.wall_axis == 2) ? zd.wall_dir : 0;
            return std::make_unique<ZeroGradientOutlet>(p, idx, dx, dy, dz, Nx, Ny, Nz);
        });
    }();

private:
    domain::PdfView<Lattice>& pdfs_;
    std::vector<core::Index> indices_;
    int dir_x_, dir_y_, dir_z_;
    core::Index Nx_, Ny_, Nz_;
};

} // namespace opencal::boundaries::inlet_outlet::outflow
