#pragma once

#include <OpenCAL/boundaries/boundary_condition.hpp>
#include <OpenCAL/representation/pdf/view.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <vector>
#include <optional>

namespace opencal::boundaries::pdf::wall {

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
class SpecularReflection : public DistributionBoundaryCondition {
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
    SpecularReflection(opencal::representation::pdf::PdfView<Lattice>& pdfs,
                       const domain::FlagField& flag_field,
                       core::span<const core::Index> indices,
                       int wall_axis, int wall_sign = 0)
        : pdfs_(pdfs), flag_field_(flag_field),
          indices_(indices.begin(), indices.end()),
          wall_axis_(wall_axis), wall_sign_(wall_sign)
    {}

    void apply(StepStage stage, core::span<const core::Index> /*nodes*/, const core::BoundaryContext& context) override {
        if (stage != StepStage::ApplyBoundary) return;
        const int parity = context.parity;
        for (core::Index idx : indices_) {
            for (int i = 0; i < Lattice::Q; ++i) {
                // 周期轴端点上的壁面节点需要看到回绕后的流体邻居，否则该方向
                // 会被跳过；非周期轴越界仍按无邻居处理。
                auto opt_neighbor = domain::BlockDomain::neighbor_static<Lattice>(
                    idx, i, pdfs_.nx(), pdfs_.ny(), pdfs_.nz(),
                    pdfs_.per_x(), pdfs_.per_y(), pdfs_.per_z());

                if (!opt_neighbor) continue;

                // Only process FLUID neighbors
                if (flag_field_.get_flag(*opt_neighbor) != NodeFlag::FLUID)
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
        core::Vector<int, Lattice::D> c_reflected = Lattice::c[i];

        // Flip the wall-normal component
        if (wall_axis_ >= 0 && wall_axis_ < Lattice::D)
            c_reflected[wall_axis_] = -c_reflected[wall_axis_];

        // Find the direction index matching c_reflected
        for (int d = 0; d < Lattice::Q; ++d) {
            bool match = true;
            for (int dim = 0; dim < Lattice::D; ++dim) {
                if (Lattice::c[d][dim] != c_reflected[dim]) {
                    match = false;
                    break;
                }
            }
            if (match) return d;
        }

        // Fallback: use opposite direction (bounce-back)
        return Lattice::opp[i];
    }

    opencal::representation::pdf::PdfView<Lattice>& pdfs_;
    const domain::FlagField& flag_field_;
    std::vector<core::Index> indices_;
    int wall_axis_;   // 0=x, 1=y, 2=z
    int wall_sign_;   // +1 or -1 (reserved for future normal-based reflection)
};

} // namespace opencal::boundaries::pdf::wall
