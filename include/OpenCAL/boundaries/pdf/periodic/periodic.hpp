#pragma once

#include <OpenCAL/boundaries/boundary_condition.hpp>
#include <OpenCAL/representation/pdf/view.hpp>

#include <vector>

namespace opencal::boundaries::pdf::periodic
{

    /**
     * @brief Periodic boundary condition — copies populations across domain edges.
     *
     * In the Pull scheme with periodic support in neighbor_index, this boundary
     * is typically not needed for collision (wrapping happens automatically).
     * However, for inlet/outlet zones that need explicit copying, this processor
     * copies f from the opposite boundary face into the local node.
     *
     * For body-force driven Poiseuille flow with per_x=true, the periodic
     * wrapping in neighbor_index handles everything.  This class remains
     * as an explicit option for cases where the wrapping is not desired
     * during the Gather phase.
     *
     * @tparam Lattice  Lattice descriptor.
     */
    template <typename Lattice> class Periodic : public DistributionBoundaryCondition
    {
      public:
        /// @param pdfs      PdfView.
        /// @param indices   Nodes at one boundary that should copy from `source_map`.
        /// @param source_map  Map from local node index → source node index on opposite face.
        Periodic(opencal::representation::pdf::PdfView<Lattice> &pdfs,
                 core::span<const core::Index> indices, std::vector<core::Index> source_map)
            : pdfs_(pdfs), indices_(indices.begin(), indices.end()),
              source_map_(std::move(source_map))
        {
        }

        void apply(StepStage stage, core::span<const core::Index> /*nodes*/,
                   const core::BoundaryContext &context) override
        {
            if (stage != StepStage::ApplyBoundary)
                return;
            const int parity = context.parity;
            for (size_t k = 0; k < indices_.size(); ++k)
            {
                for (int i = 0; i < Lattice::Q; ++i)
                {
                    pdfs_.f(indices_[k], i, parity) = pdfs_.f(source_map_[k], i, parity);
                }
            }
        }

      private:
        opencal::representation::pdf::PdfView<Lattice> &pdfs_;
        std::vector<core::Index> indices_;
        std::vector<core::Index> source_map_;
    };

} // namespace opencal::boundaries::pdf::periodic
