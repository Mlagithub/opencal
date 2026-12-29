#pragma once
// ============================================================================
//  moving_wall.hpp — momentum-augmented no-slip wall projection
// ============================================================================
//
//  A moving wall stores the same bounce-back direction as a stationary wall
//  plus the momentum term from the prescribed wall velocity:
//
//      f_i(wall) = f_opp[i](fluid) + 2 * w_i * rho * (c_i . u_w) / cs_sq
//
//  Only directions whose neighbour is a fluid node are written, and periodic
//  axes wrap exactly as for the stationary wall.

#include <OpenCAL/boundaries/boundary_constraint.hpp>
#include <OpenCAL/boundaries/pdf/pdf_boundary_context.hpp>
#include <OpenCAL/boundaries/pdf/wall/moving_wall_op.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>

#include <vector>

namespace opencal::boundaries::pdf::wall
{

    template <typename Lattice>
    void project_moving_wall(const BoundaryConstraint &constraint, PdfBoundaryContext<Lattice> &ctx)
    {
        const std::vector<core::Index> &indices = constraint.nodes;
        MovingWallOp<Lattice> op;
        for (int d = 0; d < Lattice::D && d < 3; ++d)
            op.wall_u[d] = constraint.spec.velocity[static_cast<std::size_t>(d)];
        op.wall_u[1] = (Lattice::D > 1) ? op.wall_u[1] : core::real_t(0);
        op.wall_u[2] = (Lattice::D > 2) ? op.wall_u[2] : core::real_t(0);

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
                const core::Index fluid_idx = *opt_neighbor;
                const core::real_t f_opp = ctx.layer.write(fluid_idx, Lattice::opp[i], ctx.parity);
                const core::real_t rho = ctx.macro.rho(fluid_idx);
                ctx.layer.write(idx, i, ctx.parity) = op.apply(i, f_opp, rho);
            }
        }
    }

} // namespace opencal::boundaries::pdf::wall
