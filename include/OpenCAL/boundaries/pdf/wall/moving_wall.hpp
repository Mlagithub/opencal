#pragma once

#include <OpenCAL/boundaries/boundary_condition.hpp>
#include <OpenCAL/boundaries/boundary_spec.hpp>
#include <OpenCAL/boundaries/pdf/pdf_boundary_projector.hpp>
#include <OpenCAL/boundaries/pdf/wall/moving_wall_op.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/representation/pdf/view.hpp>

#include <optional>
#include <vector>

namespace opencal::boundaries::pdf::wall
{

    /**
     * @brief Momentum-augmented half-way bounce-back for moving no-slip walls.
     *
     * In the Pull scheme, the fluid GATHERS f_i from the wall when the neighbor
     * along gather_dir = opp[i] is the wall.  Therefore the moving wall must
     * set f_i (the direction pointing FROM the wall TO the fluid):
     *
     *   f_i(wall) = f_opp[i](fluid) + 2 * w_i * rho * (c_i · u_w) / cs_sq
     *
     * Only FLUID neighbors are processed — wall-to-wall directions are skipped.
     *
     * @tparam Lattice  Lattice descriptor (D2Q9, D3Q19, D3Q27).
     */
    template <typename Lattice> class MovingWall : public DistributionBoundaryCondition
    {
      public:
        MovingWall(opencal::representation::pdf::PdfView<Lattice> &pdfs,
                   opencal::representation::pdf::MacroView &macro,
                   const domain::FlagField &flag_field, core::span<const core::Index> indices,
                   const core::Vector<core::real_t, Lattice::D> &wall_u)
            : pdfs_(pdfs), macro_(macro), flag_field_(flag_field),
              indices_(indices.begin(), indices.end()), wall_u_(wall_u)
        {
        }

        /// Projector constructor driven by the shared boundary spec.
        MovingWall(opencal::representation::pdf::PdfView<Lattice> &pdfs,
                   opencal::representation::pdf::MacroView &macro,
                   const domain::FlagField &flag_field, const BoundarySpec &spec,
                   core::Index /*Nx*/, core::Index /*Ny*/, core::Index /*Nz*/)
            : pdfs_(pdfs), macro_(macro), flag_field_(flag_field), indices_(spec.node_indices()),
              wall_u_{}
        {
            for (int d = 0; d < Lattice::D && d < 3; ++d)
                wall_u_[d] = spec.velocity[static_cast<std::size_t>(d)];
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
                    // 同 BounceBack：周期轴回绕，非周期轴越界即无邻居。
                    auto opt_neighbor = geometry.neighbor_index<Lattice>(idx, i);

                    if (!opt_neighbor)
                        continue;

                    // Only process FLUID neighbors (not other wall nodes)
                    if (flag_field_.get_flag(*opt_neighbor) != NodeFlag::FLUID)
                        continue;

                    core::Index fluid_idx = *opt_neighbor;

                    // 方向计算复用 MovingWallOp。
                    MovingWallOp<Lattice> op;
                    op.wall_u[0] = wall_u_[0];
                    op.wall_u[1] = (Lattice::D > 1) ? wall_u_[1] : core::real_t(0);
                    op.wall_u[2] = (Lattice::D > 2) ? wall_u_[2] : core::real_t(0);

                    core::real_t f_opp = pdfs_.f(fluid_idx, Lattice::opp[i], parity);
                    core::real_t rho = macro_.rho(fluid_idx);
                    pdfs_.f(idx, i, parity) = op.apply(i, f_opp, rho);
                }
            }
        }

      private:
        opencal::representation::pdf::PdfView<Lattice> &pdfs_;
        opencal::representation::pdf::MacroView &macro_;
        const domain::FlagField &flag_field_;
        std::vector<core::Index> indices_;
        core::Vector<core::real_t, Lattice::D> wall_u_;
    };

    // ── Self-registration ────────────────────────────────────────────────
    // NOLINTBEGIN(cert-err58-cpp)
    OPENCAL_REGISTER_PDF_BOUNDARY(MovingWall, core::lattice::D2Q5, BoundaryKind::MovingWall,
                                  mw_d2q5);
    OPENCAL_REGISTER_PDF_BOUNDARY(MovingWall, core::lattice::D2Q9, BoundaryKind::MovingWall,
                                  mw_d2q9);
    OPENCAL_REGISTER_PDF_BOUNDARY(MovingWall, core::lattice::D3Q7, BoundaryKind::MovingWall,
                                  mw_d3q7);
    OPENCAL_REGISTER_PDF_BOUNDARY(MovingWall, core::lattice::D3Q19, BoundaryKind::MovingWall,
                                  mw_d3q19);
    OPENCAL_REGISTER_PDF_BOUNDARY(MovingWall, core::lattice::D3Q27, BoundaryKind::MovingWall,
                                  mw_d3q27);
    // NOLINTEND(cert-err58-cpp)

} // namespace opencal::boundaries::pdf::wall
