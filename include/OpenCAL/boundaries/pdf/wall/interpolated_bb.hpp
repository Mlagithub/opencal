#pragma once

#include <OpenCAL/boundaries/boundary_condition.hpp>
#include <OpenCAL/core/geometry_data/surface_data.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/representation/pdf/view.hpp>

#include <unordered_map>
#include <vector>

namespace opencal::boundaries::pdf::wall
{

    /**
     * @brief Bouzidi interpolated bounce-back for curved boundaries.
     *
     * Replaces staircase (on-grid) bounce-back with sub-grid interpolation,
     * eliminating the O(Δx) stair-step error from curved walls.
     *
     * For each cut-link with q = dist(fluid_node, surface) / |c_i|:
     *
     *   q < 0.5 (wall close to fluid):
     *     f_i(wall) = 2q * f_opp[i](fluid)
     *               + (1-2q) * f_opp[i](fluid's_next_neighbor_in_opp[i]_dir)
     *
     *   q >= 0.5 (wall far from fluid):
     *     f_i(wall) = (1/2q) * f_opp[i](fluid)
     *               + ((2q-1)/2q) * f_i(fluid)
     *
     * Reference: Bouzidi et al. (2001), "Momentum transfer of a
     * Boltzmann-lattice fluid with boundaries", Phys. Fluids 13(11):3452.
     *
     * @tparam Lattice  Lattice descriptor.
     */
    template <typename Lattice> class InterpolatedBB : public DistributionBoundaryCondition
    {
      public:
        /**
         * @param pdfs       PdfView.
         * @param Nx,Ny,Nz   Grid dimensions.
         * @param cut_links  Per-wall-node cut-link data from LinkDetector.
         */
        InterpolatedBB(
            opencal::representation::pdf::PdfView<Lattice> &pdfs,
            const std::unordered_map<core::Index, std::vector<core::SurfaceData>> &cut_links)
            : pdfs_(pdfs), links_(cut_links)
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
            for (const auto &[wall_idx, links] : links_)
            {
                for (const auto &lk : links)
                {
                    int i = lk.direction;
                    auto q = lk.q;
                    core::Index fluid = lk.fluid_idx;

                    // Bouzidi IBB
                    core::real_t f_bounced;
                    if (q < 0.5f)
                    {
                        // Near-wall: interpolate using fluid and its opp[i] neighbor
                        core::real_t f_opp_fluid = pdfs_.f(fluid, Lattice::opp[i], parity);

                        // Second fluid neighbor: one step FURTHER into the fluid
                        // (direction i goes from wall → fluid,
                        //  so fluid + c_i is deeper into the fluid domain)
                        // 同 BounceBack：周期轴回绕，非周期轴越界即无邻居。
                        auto opt_ff = geometry.neighbor_index<Lattice>(fluid, i);
                        core::real_t f_opp_ff = opt_ff ? pdfs_.f(*opt_ff, Lattice::opp[i], parity)
                                                       : f_opp_fluid; // fallback to fluid value

                        f_bounced = 2.0f * q * f_opp_fluid + (1.0f - 2.0f * q) * f_opp_ff;
                    }
                    else
                    {
                        // Far-wall: interpolate using fluid's opp[i] and i
                        core::real_t f_opp_fluid = pdfs_.f(fluid, Lattice::opp[i], parity);
                        core::real_t f_i_fluid = pdfs_.f(fluid, i, parity);

                        auto inv_2q = 1.0f / (2.0f * q);
                        f_bounced = inv_2q * f_opp_fluid + (2.0f * q - 1.0f) * inv_2q * f_i_fluid;
                    }

                    // Write f_i at the wall (direction the fluid will GATHER)
                    pdfs_.f(wall_idx, i, parity) = f_bounced;
                }
            }
        }

      private:
        opencal::representation::pdf::PdfView<Lattice> &pdfs_;
        std::unordered_map<core::Index, std::vector<core::SurfaceData>> links_;
    };

} // namespace opencal::boundaries::pdf::wall
