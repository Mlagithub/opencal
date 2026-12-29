#pragma once
// ============================================================================
//  pressure_outlet.hpp — fixed-density outlet projection
// ============================================================================
//
//  The outlet copies every population from its adjacent interior node and then
//  distributes the density correction isotropically:
//
//      f_i += w_i * (rho_target - sum_i f_i)
//
//  The correction does not alter momentum.  This is deliberately not an
//  anti-bounce-back: the pull engine never writes distributions into the
//  boundary from the interior, so the reverse population on a boundary node is
//  stale and an anti-bounce-back reading it would diverge.

#include <OpenCAL/boundaries/boundary_constraint.hpp>
#include <OpenCAL/boundaries/pdf/pdf_boundary_context.hpp>
#include <OpenCAL/core/face_direction.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>

#include <vector>

namespace opencal::boundaries::pdf::inlet_outlet::pressure_bc
{

    template <typename Lattice>
    void project_pressure_outlet(const BoundaryConstraint &constraint,
                                 PdfBoundaryContext<Lattice> &ctx)
    {
        const BoundarySpec &spec = constraint.spec;
        const std::vector<core::Index> &indices = constraint.nodes;
        const core::real_t rho_target = spec.rho;
        const core::FaceDirection direction = spec.direction();

        const core::LatticeIndex step = core::offset(direction);
        int interior_dir = -1;
        for (int d = 0; d < Lattice::Q; ++d)
        {
            if (Lattice::c[d][0] == step.x && Lattice::c[d][1] == step.y &&
                (Lattice::D == 2 ? true : Lattice::c[d][2] == step.z))
            {
                interior_dir = d;
                break;
            }
        }
        if (interior_dir < 0)
            return;

        const domain::GridGeometry geometry(ctx.nx, ctx.ny, ctx.nz, ctx.layer.per_x(),
                                            ctx.layer.per_y(), ctx.layer.per_z());
        for (const core::Index idx : indices)
        {
            auto opt_adj = geometry.neighbor_index<Lattice>(idx, interior_dir);
            if (!opt_adj || ctx.flags.get_flag(*opt_adj) != NodeFlag::FLUID)
                continue;
            const core::Index adj = *opt_adj;

            core::real_t rho = 0;
            for (int i = 0; i < Lattice::Q; ++i)
            {
                const core::real_t f = ctx.layer.write(adj, i, ctx.parity);
                ctx.layer.write(idx, i, ctx.parity) = f;
                rho += f;
            }

            const core::real_t correction = rho_target - rho;
            for (int i = 0; i < Lattice::Q; ++i)
                ctx.layer.write(idx, i, ctx.parity) += Lattice::w_at(i) * correction;

            ctx.macro.rho(idx) = rho_target;
            ctx.macro.template set_velocity<Lattice::D>(
                idx, ctx.macro.template velocity<Lattice::D>(adj));
        }
    }

} // namespace opencal::boundaries::pdf::inlet_outlet::pressure_bc
