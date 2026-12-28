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
     * @brief Partial bounce-back (partial slip) boundary condition.
     *
     * Blends between no-slip bounce-back and free-slip specular reflection
     * using an accommodation coefficient α ∈ [0, 1]:
     *
     *   f_i(wall) = (1 - α) · f_i^bb + α · f_i^specular
     *
     * where:
     *   - α = 0: pure bounce-back (no-slip, maximum drag)
     *   - α = 0.5: equal weighting
     *   - α = 1: pure specular reflection (free-slip, zero drag)
     *
     * This is equivalent to the Maxwell slip boundary condition,
     * commonly used for:
     *   - Micro/nano-scale flows (slip at solid walls)
     *   - Superhydrophobic surfaces
     *   - Turbulent flow over rough walls (wall function approach)
     *
     * @tparam Lattice  Lattice descriptor (D2Q9, D3Q19, D3Q27).
     */
    template <typename Lattice> class PartialBB : public DistributionBoundaryCondition
    {
      public:
        /**
         * @param pdfs         Distribution function field.
         * @param flag_field   Flag field for neighbor classification.
         * @param indices      Boundary node indices.
         * @param alpha        Accommodation coefficient [0,1].
         *                     0 = no-slip, 1 = free-slip.
         * @param normal       Outward wall normal.
         *
         * Note: normal is used for the specular reflection component.
         * The bounce-back component uses opp[i] regardless of wall orientation.
         */
        PartialBB(opencal::representation::pdf::PdfView<Lattice> &pdfs,
                  const domain::FlagField &flag_field, core::span<const core::Index> indices,
                  core::real_t alpha, core::FaceDirection normal)
            : pdfs_(pdfs), flag_field_(flag_field), indices_(indices.begin(), indices.end()),
              alpha_(alpha), one_minus_alpha_(1.0 - alpha), normal_(normal)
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

                    // Bounce-back component: f_i^bb = f_opp[i](fluid)
                    core::real_t f_bb = pdfs_.f(*opt_neighbor, Lattice::opp[i], parity);

                    // Specular component: reflect direction
                    int refl_dir = reflect_direction(i);
                    core::real_t f_spec = pdfs_.f(*opt_neighbor, refl_dir, parity);

                    // Blend: f_i(wall) = (1-α)·f_bb + α·f_spec
                    pdfs_.f(idx, i, parity) = one_minus_alpha_ * f_bb + alpha_ * f_spec;
                }
            }
        }

        /// Get the accommodation coefficient.
        core::real_t alpha() const
        {
            return alpha_;
        }

        /// Set the accommodation coefficient.
        void set_alpha(core::real_t alpha)
        {
            alpha_ = alpha;
            one_minus_alpha_ = 1.0 - alpha;
        }

      private:
        /**
         * @brief Compute the reflected direction index for specular component.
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

            // Fallback: opposite direction
            return Lattice::opp[i];
        }

        opencal::representation::pdf::PdfView<Lattice> &pdfs_;
        const domain::FlagField &flag_field_;
        std::vector<core::Index> indices_;
        core::real_t alpha_;
        core::real_t one_minus_alpha_;
        core::FaceDirection normal_;
    };

} // namespace opencal::boundaries::pdf::wall
