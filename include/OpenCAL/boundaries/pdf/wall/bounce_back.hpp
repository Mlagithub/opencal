#pragma once

#include <OpenCAL/boundaries/boundary_condition.hpp>
#include <OpenCAL/boundaries/boundary_spec.hpp>
#include <OpenCAL/boundaries/pdf/pdf_boundary_projector.hpp>
#include <OpenCAL/boundaries/pdf/wall/bounce_back_op.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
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
    template <typename Lattice> class BounceBack : public DistributionBoundaryCondition
    {
      public:
        BounceBack(opencal::representation::pdf::PdfView<Lattice> &pdfs,
                   const domain::FlagField &flag_field, core::span<const core::Index> indices)
            : pdfs_(pdfs), flag_field_(flag_field), indices_(indices.begin(), indices.end())
        {
        }

        /// Projector constructor driven by the shared boundary spec.
        BounceBack(opencal::representation::pdf::PdfView<Lattice> &pdfs,
                   opencal::representation::pdf::MacroView & /*macro*/,
                   const domain::FlagField &flag_field, const BoundarySpec &spec,
                   core::Index /*Nx*/, core::Index /*Ny*/, core::Index /*Nz*/)
            : pdfs_(pdfs), flag_field_(flag_field), indices_(spec.node_indices())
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
                    // 周期端的壁面节点要看到回绕后的流体邻居，否则该方向不会
                    // 被写入；非周期轴越界仍按无邻居处理，与分解块的 halo 语义
                    // 一致。
                    auto opt_neighbor = geometry.neighbor_index<Lattice>(idx, i);

                    if (!opt_neighbor)
                        continue;

                    // Only process FLUID neighbors (not other wall nodes)
                    if (flag_field_.get_flag(*opt_neighbor) != NodeFlag::FLUID)
                        continue;

                    // f_i(wall) = f_opp[i](fluid)，方向计算复用 BounceBackOp。
                    core::real_t f_opp = pdfs_.f(*opt_neighbor, Lattice::opp[i], parity);
                    pdfs_.f(idx, i, parity) = BounceBackOp<Lattice>{}.apply(i, f_opp);
                }
            }
        }

      private:
        opencal::representation::pdf::PdfView<Lattice> &pdfs_;
        const domain::FlagField &flag_field_;
        std::vector<core::Index> indices_;
    };

    // ── Self-registration ────────────────────────────────────────────────
    // NOLINTBEGIN(cert-err58-cpp)
    OPENCAL_REGISTER_PDF_BOUNDARY(BounceBack, core::lattice::D2Q5, BoundaryKind::BounceBack,
                                  bb_d2q5);
    OPENCAL_REGISTER_PDF_BOUNDARY(BounceBack, core::lattice::D2Q9, BoundaryKind::BounceBack,
                                  bb_d2q9);
    OPENCAL_REGISTER_PDF_BOUNDARY(BounceBack, core::lattice::D3Q7, BoundaryKind::BounceBack,
                                  bb_d3q7);
    OPENCAL_REGISTER_PDF_BOUNDARY(BounceBack, core::lattice::D3Q19, BoundaryKind::BounceBack,
                                  bb_d3q19);
    OPENCAL_REGISTER_PDF_BOUNDARY(BounceBack, core::lattice::D3Q27, BoundaryKind::BounceBack,
                                  bb_d3q27);
    // NOLINTEND(cert-err58-cpp)

} // namespace opencal::boundaries::pdf::wall
