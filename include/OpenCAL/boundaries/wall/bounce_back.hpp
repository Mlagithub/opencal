#pragma once

#include <OpenCAL/core/interfaces/IBoundaryProcessor.hpp>
#include <OpenCAL/domain/field.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/neighbor_index.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <vector>
#include <span>
#include <optional>

namespace opencal::lbm::boundaries::wall {

/**
 * @brief Standard Half-Way Bounce-Back boundary condition for rigid no-slip walls.
 *
 * In the Pull scheme, the fluid GATHERS f_i from the wall when the neighbor
 * along gather_dir = opp[i] is the wall.  Therefore the bounce-back must
 * set f_i (the direction pointing FROM the wall TO the fluid):
 *
 *   f_i(wall) = f_opp[i](fluid)
 *
 * Only FLUID neighbors are processed — wall-to-wall directions are skipped
 * because the fluid never gathers from those directions.
 *
 * @tparam Lattice  Lattice descriptor (D2Q9, D3Q19, D3Q27).
 */
template <typename Lattice>
class BounceBack : public core::IBoundaryProcessor {
public:
    BounceBack(domain::PdfField<Lattice>& pdfs,
               const domain::FlagField& flag_field,
               std::span<const core::Index> indices,
               core::Index Nx, core::Index Ny, core::Index Nz = 1)
        : pdfs_(pdfs), flag_field_(flag_field),
          indices_(indices.begin(), indices.end()),
          Nx_(Nx), Ny_(Ny), Nz_(Nz)
    {}

    void apply(int parity) override {
        for (core::Index idx : indices_) {
            for (int i = 0; i < Lattice::Q; ++i) {
                auto opt_neighbor = domain::neighbor_index<Lattice>(
                    idx, i, Nx_, Ny_, Nz_);

                if (!opt_neighbor) continue;

                // Only process FLUID neighbors (not other wall nodes)
                if (flag_field_.get_flag(*opt_neighbor) != core::NodeFlag::FLUID)
                    continue;

                // f_i(wall) = f_opp[i](fluid)
                pdfs_.f(idx, i, parity) =
                    pdfs_.f(*opt_neighbor, Lattice::opp[i], parity);
            }
        }
    }

private:
    domain::PdfField<Lattice>& pdfs_;
    const domain::FlagField& flag_field_;
    std::vector<core::Index> indices_;
    core::Index Nx_, Ny_, Nz_;
};

} // namespace opencal::lbm::boundaries::wall
