#pragma once
// ============================================================================
//  bounce_back.hpp — stationary no-slip wall projection
// ============================================================================
//
//  In the pull scheme the fluid gathers f_i from the wall when the neighbour
//  along gather_dir = opp[i] is the wall, so the wall node stores
//
//      f_i(wall) = f_opp[i](fluid)
//
//  for every direction whose neighbour is a fluid node.  Wall-to-wall
//  directions are skipped because no fluid node gathers from them.  Periodic
//  axes wrap so an edge wall node still sees its fluid neighbour; a
//  non-periodic out-of-range neighbour is absent, matching the halo contract.

#include <OpenCAL/boundaries/boundary_constraint.hpp>
#include <OpenCAL/boundaries/pdf/pdf_boundary_context.hpp>
#include <OpenCAL/boundaries/pdf/wall/bounce_back_op.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>

#include <vector>

namespace opencal::boundaries::pdf::wall
{

    template <typename Lattice>
    void project_bounce_back(const BoundaryConstraint &constraint, PdfBoundaryContext<Lattice> &ctx)
    {
        const std::vector<core::Index> &indices = constraint.nodes;
        const domain::GridGeometry geometry(ctx.nx, ctx.ny, ctx.nz, ctx.layer.per_x(),
                                            ctx.layer.per_y(), ctx.layer.per_z());
        for (core::Index idx : indices)
        {
            for (int i = 0; i < Lattice::Q; ++i)
            {
                auto opt_neighbor = geometry.neighbor_index<Lattice>(idx, i);
                if (!opt_neighbor)
                    continue;
                if (ctx.flags.get_flag(*opt_neighbor) != NodeFlag::FLUID)
                    continue;
                const core::real_t f_opp =
                    ctx.layer.write(*opt_neighbor, Lattice::opp[i], ctx.parity);
                ctx.layer.write(idx, i, ctx.parity) = BounceBackOp<Lattice>{}.apply(i, f_opp);
            }
        }
    }

} // namespace opencal::boundaries::pdf::wall
