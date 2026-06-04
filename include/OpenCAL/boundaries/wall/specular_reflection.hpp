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
 * @brief Specular (free-slip) reflection boundary condition.
 *
 * Implements a mirror-like reflection where the tangential momentum
 * is preserved and the normal component is reversed. This creates
 * a free-slip (zero shear stress) wall condition:
 *
 *   f_i(wall) = f_refl(i)(fluid)
 *
 * where refl(i) maps direction i to its mirror direction by flipping
 * the wall-normal component while preserving tangential components.
 *
 * For a wall with normal along axis `a`:
 *   refl(c_x, c_y, c_z) = (..., -c_a, ...)
 *
 * Wall normal is determined per-wall-node from the wall axis parameter.
 * For complex geometries, each boundary node needs its own normal.
 *
 * This BC is required for:
 *   - Symmetry planes in channel flow
 *   - Free-slip top/bottom boundaries
 *   - Turbulent boundary layer studies with slip walls
 *
 * @tparam Lattice  Lattice descriptor (D2Q9, D3Q19, D3Q27).
 */
template <typename Lattice>
class SpecularReflection : public core::IBoundaryProcessor {
public:
    /**
     * @brief Constructor for axis-aligned specular walls.
     *
     * @param pdfs       Distribution function field.
     * @param flag_field Flag field for neighbor classification.
     * @param indices    Boundary node indices.
     * @param Nx,Ny,Nz   Grid dimensions.
     * @param wall_axis  Axis normal to the wall (0=x, 1=y, 2=z).
     * @param wall_sign  Direction of wall normal (+1 or -1).
     *
     * Example: for a bottom wall (y=0), use wall_axis=1, wall_sign=-1.
     */
    SpecularReflection(domain::PdfField<Lattice>& pdfs,
                       const domain::FlagField& flag_field,
                       std::span<const core::Index> indices,
                       core::Index Nx, core::Index Ny, core::Index Nz,
                       int wall_axis, int wall_sign = 0)
        : pdfs_(pdfs), flag_field_(flag_field),
          indices_(indices.begin(), indices.end()),
          Nx_(Nx), Ny_(Ny), Nz_(Nz),
          wall_axis_(wall_axis), wall_sign_(wall_sign)
    {}

    void apply(int parity) override {
        for (core::Index idx : indices_) {
            for (int i = 0; i < Lattice::Q; ++i) {
                auto opt_neighbor = domain::neighbor_index<Lattice>(
                    idx, i, Nx_, Ny_, Nz_);

                if (!opt_neighbor) continue;

                // Only process FLUID neighbors
                if (flag_field_.get_flag(*opt_neighbor) != core::NodeFlag::FLUID)
                    continue;

                // Find the reflected direction: flip the wall-normal component
                int refl_dir = reflect_direction(i);

                // f_i(wall) = f_refl(fluid)
                // Note: the fluid node at opt_neighbor holds the population
                // for direction i. The reflected population is in direction refl_dir.
                pdfs_.f(idx, i, parity) =
                    pdfs_.f(*opt_neighbor, refl_dir, parity);
            }
        }
    }

private:
    /**
     * @brief Compute the reflected direction index.
     *
     * Flips the wall-normal velocity component while preserving
     * tangential components.
     */
    int reflect_direction(int i) const {
        int cx = Lattice::cx[i];
        int cy = Lattice::cy[i];
        int cz = (Lattice::D >= 3) ? Lattice::cz[i] : 0;

        // Flip the wall-normal component
        switch (wall_axis_) {
            case 0: cx = -cx; break;  // x-normal wall
            case 1: cy = -cy; break;  // y-normal wall
            case 2: cz = -cz; break;  // z-normal wall
        }

        // Find the direction index matching (cx, cy, cz)
        for (int d = 0; d < Lattice::Q; ++d) {
            if (Lattice::cx[d] == cx && Lattice::cy[d] == cy) {
                if constexpr (Lattice::D >= 3) {
                    if (Lattice::cz[d] == cz) return d;
                } else {
                    return d;
                }
            }
        }

        // Fallback: use opposite direction (bounce-back)
        return Lattice::opp[i];
    }

    domain::PdfField<Lattice>& pdfs_;
    const domain::FlagField& flag_field_;
    std::vector<core::Index> indices_;
    core::Index Nx_, Ny_, Nz_;
    int wall_axis_;   // 0=x, 1=y, 2=z
    int wall_sign_;   // +1 or -1 (reserved for future normal-based reflection)
};

} // namespace opencal::lbm::boundaries::wall
