#pragma once
// ============================================================================
//  grid_transfer_operator.hpp — conservative moment transfer between levels
// ============================================================================
//
//  A refinement ratio of two maps one coarse cell to 2^dim fine cells.  The
//  transfer is defined in moment space so density and momentum are not altered
//  by interpolation and the non-equilibrium second moment follows the
//  relaxation-time ratio of the two levels.  Both sides address their storage
//  through the same component-major layout, so a caller can bind a moment view
//  without copying it.
//
//  Prolongation and restriction include the halo layers inside each block's
//  memory box.  A solid target cell is left untouched, and a solid or
//  out-of-memory source in an interpolation stencil is replaced by the centre
//  value so the stencil does not pull wall values into fluid cells.

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/block.hpp>

#include <cstdint>

namespace opencal::communication
{
    /// Non-owning moment field addressed in component-major storage.
    ///
    /// Component 0 of `macro` is density and components 1..dim are velocity;
    /// `pi` holds the independent symmetric components of the non-equilibrium
    /// second moment in the same order as the moment layout.
    struct GridTransferMomentField
    {
        core::real_t *macro = nullptr;
        core::real_t *pi = nullptr;
        core::Index num_nodes = 0;
        core::Index macro_stride = 0;
        core::Index pi_stride = 0;
        int dim = 0;
        int n_pi = 0;

        core::real_t &rho(core::Index node)
        {
            return macro[node];
        }
        const core::real_t &rho(core::Index node) const
        {
            return macro[node];
        }

        core::real_t &velocity(core::Index node, int axis)
        {
            return macro[static_cast<core::Index>(axis + 1) * macro_stride + node];
        }
        const core::real_t &velocity(core::Index node, int axis) const
        {
            return macro[static_cast<core::Index>(axis + 1) * macro_stride + node];
        }

        core::real_t &pi_component(core::Index node, int component)
        {
            return pi[static_cast<core::Index>(component) * pi_stride + node];
        }
        const core::real_t &pi_component(core::Index node, int component) const
        {
            return pi[static_cast<core::Index>(component) * pi_stride + node];
        }
    };

    /// Local memory box and solid mask of one block participating in a transfer.
    /// An empty solid span means every node is fluid.
    struct GridTransferGrid
    {
        const domain::BlockDomain *domain = nullptr;
        core::span<const std::uint8_t> solid;
    };

    /// Interface between a halo exchange and the inter-level transfer rule.
    ///
    /// The resolution pair is (neighbour resolution, local resolution):
    /// (1, 2) means the neighbour is coarse and the local block is fine, while
    /// (2, 1) is the opposite direction.
    class IGridTransferOperator
    {
      public:
        virtual ~IGridTransferOperator() = default;

        virtual bool supports(core::Index resolution_ratio, core::Index resolution_denom) const = 0;

        virtual void prolongate(const GridTransferGrid &coarse_grid,
                                const GridTransferMomentField &coarse,
                                const GridTransferGrid &fine_grid,
                                GridTransferMomentField &fine) const = 0;

        virtual void restrict(const GridTransferGrid &fine_grid,
                              const GridTransferMomentField &fine,
                              const GridTransferGrid &coarse_grid,
                              GridTransferMomentField &coarse) const = 0;
    };

    /// Conservative ratio-two transfer configured with the relaxation times of
    /// the two levels.
    ///
    /// Restriction averages density and momentum over the fine children so the
    /// coarse totals are the fine totals divided by 2^dim.  Prolongation uses
    /// the tensor-product cell-average reconstruction whose child weights sum
    /// to 2^dim per parent cell, so the fine totals are exactly 2^dim times the
    /// coarse totals while linear density and momentum fields are reproduced.
    /// The non-equilibrium second moment follows Pi_f = (tau_f / tau_c) Pi_c;
    /// restriction applies the inverse factor after averaging.
    class ConservativeGridTransferOperator final : public IGridTransferOperator
    {
      public:
        static constexpr core::Index refinement_ratio = 2;

        ConservativeGridTransferOperator(core::real_t tau_coarse, core::real_t tau_fine);

        bool supports(core::Index resolution_ratio, core::Index resolution_denom) const override;

        void prolongate(const GridTransferGrid &coarse_grid, const GridTransferMomentField &coarse,
                        const GridTransferGrid &fine_grid,
                        GridTransferMomentField &fine) const override;

        void restrict(const GridTransferGrid &fine_grid, const GridTransferMomentField &fine,
                      const GridTransferGrid &coarse_grid,
                      GridTransferMomentField &coarse) const override;

        /// Cell-list variants used by the interface-only level exchange.
        /// Only the listed fine (or coarse) target nodes are rewritten; the
        /// stencil still reads the whole block memory as source.
        void prolongate_nodes(const GridTransferGrid &coarse_grid,
                              const GridTransferMomentField &coarse,
                              const GridTransferGrid &fine_grid, GridTransferMomentField &fine,
                              core::span<const core::Index> fine_nodes) const;

        void restrict_nodes(const GridTransferGrid &fine_grid, const GridTransferMomentField &fine,
                            const GridTransferGrid &coarse_grid, GridTransferMomentField &coarse,
                            core::span<const core::Index> coarse_nodes) const;

        core::real_t tau_coarse() const
        {
            return tau_coarse_;
        }
        core::real_t tau_fine() const
        {
            return tau_fine_;
        }
        /// Scale applied to the non-equilibrium second moment when it is
        /// prolonged from the coarse to the fine level.
        core::real_t prolongation_scale() const
        {
            return prolongation_pi_scale_;
        }
        /// Inverse scale applied when the fine state is restricted.
        core::real_t restriction_scale() const
        {
            return restriction_pi_scale_;
        }

      private:
        core::real_t tau_coarse_ = 0;
        core::real_t tau_fine_ = 0;
        core::real_t prolongation_pi_scale_ = 1;
        core::real_t restriction_pi_scale_ = 1;
    };
} // namespace opencal::communication
