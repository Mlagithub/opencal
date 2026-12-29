#pragma once
// ============================================================================
//  convective_outflow.hpp — advecting outflow projection
// ============================================================================
//
//  The outlet blends its old populations with the adjacent interior node:
//
//      f_i(outlet, t) = (f_i(outlet, t-1) + U_c * f_i(adj, t-1)) / (1 + U_c)
//
//  U_c is the outward normal convective velocity taken from the reference
//  velocity when supplied, otherwise from the adjacent node.  A negative
//  normal component (inflow) clamps U_c to zero, degenerating to zero gradient.

#include <OpenCAL/boundaries/boundary_constraint.hpp>
#include <OpenCAL/boundaries/pdf/pdf_boundary_context.hpp>
#include <OpenCAL/core/face_direction.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>

#include <algorithm>
#include <vector>

namespace opencal::boundaries::pdf::inlet_outlet::outflow
{

    template <typename Lattice>
    void project_convective_outlet(const BoundaryConstraint &constraint,
                                   PdfBoundaryContext<Lattice> &ctx)
    {
        const BoundarySpec &spec = constraint.spec;
        const std::vector<core::Index> &indices = constraint.nodes;
        const core::FaceDirection direction = spec.direction();
        const core::Vector<core::real_t, 3> ref_vel{spec.velocity[0], spec.velocity[1],
                                                    spec.velocity[2]};

        const core::LatticeIndex interior_step = core::offset(direction);
        int interior_dir = -1;
        for (int d = 0; d < Lattice::Q; ++d)
        {
            if (Lattice::c[d][0] == interior_step.x && Lattice::c[d][1] == interior_step.y &&
                (Lattice::D == 2 ? true : Lattice::c[d][2] == interior_step.z))
            {
                interior_dir = d;
                break;
            }
        }
        if (interior_dir < 0)
            return;

        const int axis = core::axis_of(direction);
        const int interior_sign = axis == 0   ? interior_step.x
                                  : axis == 1 ? interior_step.y
                                              : interior_step.z;

        const domain::GridGeometry geometry(ctx.nx, ctx.ny, ctx.nz, ctx.layer.per_x(),
                                            ctx.layer.per_y(), ctx.layer.per_z());
        for (core::Index idx : indices)
        {
            auto opt_adj = geometry.neighbor_index<Lattice>(idx, interior_dir);
            if (!opt_adj || ctx.flags.get_flag(*opt_adj) != NodeFlag::FLUID)
                continue;
            const core::Index adj = *opt_adj;

            const auto u = ctx.macro.template velocity<Lattice::D>(adj);
            const bool has_reference =
                ref_vel[0] != 0.0f || ref_vel[1] != 0.0f || ref_vel[2] != 0.0f;
            const core::real_t normal_component = has_reference
                                                      ? ref_vel[static_cast<std::size_t>(axis)]
                                                      : u[static_cast<std::size_t>(axis)];
            core::real_t U_c = normal_component * (-interior_sign);
            U_c = std::max<core::real_t>(0.0, U_c);

            for (int i = 0; i < Lattice::Q; ++i)
            {
                const core::real_t f_old = ctx.layer.write(idx, i, ctx.parity);
                const core::real_t f_adj = ctx.layer.write(adj, i, ctx.parity);
                ctx.layer.write(idx, i, ctx.parity) = (f_old + U_c * f_adj) / (1.0 + U_c);
            }

            ctx.macro.rho(idx) = ctx.macro.rho(adj);
            ctx.macro.template set_velocity<Lattice::D>(idx, u);
        }
    }

} // namespace opencal::boundaries::pdf::inlet_outlet::outflow
