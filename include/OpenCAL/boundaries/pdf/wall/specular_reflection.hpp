#pragma once

#include <OpenCAL/boundaries/boundary_condition.hpp>
#include <OpenCAL/core/face_direction.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/representation/pdf/view.hpp>

#include <optional>
#include <vector>

namespace opencal::boundaries::pdf::wall
{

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
    template <typename Lattice> class SpecularReflection : public DistributionBoundaryCondition
    {
      public:
        /**
         * @brief Constructor for axis-aligned specular walls.
         *
         * @param pdfs       Distribution function field.
         * @param flag_field Flag field for neighbor classification.
         * @param indices    Boundary node indices.
         * @param normal     Outward wall normal.
         *
         * Example: for a bottom wall (y=0), use FaceDirection::YNeg.
         */
        SpecularReflection(opencal::representation::pdf::PdfView<Lattice> &pdfs,
                           const domain::FlagField &flag_field,
                           core::span<const core::Index> indices, core::FaceDirection normal)
            : pdfs_(pdfs), flag_field_(flag_field), indices_(indices.begin(), indices.end()),
              normal_(normal)
        {
        }

        void apply(StepStage stage, core::span<const core::Index> /*nodes*/,
                   const core::BoundaryContext &context) override
        {
            if (stage != StepStage::ApplyBoundary)
                return;
            const int parity = context.parity;
            const domain::GridGeometry geometry(pdfs_.nx(), pdfs_.ny(), pdfs_.nz(), pdfs_.per_x(),
                                                pdfs_.per_y(), pdfs_.per_z());
            for (core::Index idx : indices_)
            {
                for (int i = 0; i < Lattice::Q; ++i)
                {
                    // 周期轴端点上的壁面节点需要看到回绕后的流体邻居，否则该方向
                    // 会被跳过；非周期轴越界仍按无邻居处理。
                    auto opt_neighbor = geometry.neighbor_index<Lattice>(idx, i);

                    if (!opt_neighbor)
                        continue;

                    // Only process FLUID neighbors
                    if (flag_field_.get_flag(*opt_neighbor) != NodeFlag::FLUID)
                        continue;

                    // Find the reflected direction: flip the wall-normal component
                    int refl_dir = reflect_direction(i);

                    // f_i(wall) = f_refl(fluid)
                    // Note: the fluid node at opt_neighbor holds the population
                    // for direction i. The reflected population is in direction refl_dir.
                    pdfs_.f(idx, i, parity) = pdfs_.f(*opt_neighbor, refl_dir, parity);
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
        int reflect_direction(int i) const
        {
            core::Vector<int, Lattice::D> c_reflected = Lattice::c[i];

            // Flip the wall-normal component
            const int wall_axis = core::axis_of(normal_);
            if (wall_axis >= 0 && wall_axis < Lattice::D)
                c_reflected[wall_axis] = -c_reflected[wall_axis];

            // Find the direction index matching c_reflected
            for (int d = 0; d < Lattice::Q; ++d)
            {
                bool match = true;
                for (int dim = 0; dim < Lattice::D; ++dim)
                {
                    if (Lattice::c[d][dim] != c_reflected[dim])
                    {
                        match = false;
                        break;
                    }
                }
                if (match)
                    return d;
            }

            // Fallback: use opposite direction (bounce-back)
            return Lattice::opp[i];
        }

        opencal::representation::pdf::PdfView<Lattice> &pdfs_;
        const domain::FlagField &flag_field_;
        std::vector<core::Index> indices_;
        core::FaceDirection normal_;
    };

} // namespace opencal::boundaries::pdf::wall
