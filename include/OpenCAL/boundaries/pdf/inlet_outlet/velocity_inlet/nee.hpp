#pragma once
// ============================================================================
//  nee.hpp — non-equilibrium extrapolation velocity inlet projection
// ============================================================================
//
//  The inlet reconstructs its populations as
//
//      f_i = f_i^eq(rho_adj, u_target) + (f_i(adj) - f_i^eq(adj))
//
//  using the non-equilibrium part of the adjacent interior fluid node.  The
//  density is taken from the adjacent node while the velocity is prescribed;
//  the macroscopic fields are updated so downstream conditions read the same
//  state the inlet wrote.

#include <OpenCAL/boundaries/boundary_constraint.hpp>
#include <OpenCAL/boundaries/pdf/pdf_boundary_context.hpp>
#include <OpenCAL/core/face_direction.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>

#include <cmath>
#include <vector>

namespace opencal::boundaries::pdf::inlet_outlet::velocity_inlet
{

    /// 目标速度按斜坡缩放；无斜坡时 ramp == 1，结果等于原值。
    template <typename Lattice>
    inline core::Vector<core::real_t, Lattice::D> scaled(
        const core::Vector<core::real_t, Lattice::D> &u, core::real_t ramp)
    {
        core::Vector<core::real_t, Lattice::D> out = u;
        for (int d = 0; d < Lattice::D; ++d)
            out[d] = u[d] * ramp;
        return out;
    }

    /// 余弦斜坡：两端一阶导为零，所以阶跃不再激起进出口之间的声学驻波。
    inline core::real_t ramped_fraction(int ramp_steps, core::Index step)
    {
        if (ramp_steps <= 0)
            return 1;
        if (step >= static_cast<core::Index>(ramp_steps))
            return 1;
        const auto s = static_cast<core::real_t>(step) / static_cast<core::real_t>(ramp_steps);
        return core::real_t(0.5) *
               (core::real_t(1) - std::cos(core::real_t(3.14159265358979323846) * s));
    }

    template <typename Lattice>
    void project_velocity_inlet(const BoundaryConstraint &constraint,
                                PdfBoundaryContext<Lattice> &ctx)
    {
        const BoundarySpec &spec = constraint.spec;
        const std::vector<core::Index> &indices = constraint.nodes;
        const core::FaceDirection direction = spec.direction();

        core::Vector<core::real_t, Lattice::D> u_target{};
        for (int d = 0; d < Lattice::D && d < 3; ++d)
            u_target[d] = spec.velocity[static_cast<std::size_t>(d)];

        // 剖面在投影期已展开成逐节点速度，且节点集合在编译后不再变化：
        // 循环里直接读 spec.node_velocity，不再每步拷一份到局部容器。
        const bool per_node_velocity = !spec.node_velocity.empty();

        const core::real_t ramp = ramped_fraction(spec.ramp_steps, ctx.step);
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

        // A missing mapping would index the lattice direction array with -1.
        if (interior_dir < 0)
            return;

        const domain::GridGeometry geometry(ctx.nx, ctx.ny, ctx.nz, ctx.layer.per_x(),
                                            ctx.layer.per_y(), ctx.layer.per_z());
        for (std::size_t k = 0; k < indices.size(); ++k)
        {
            const core::Index idx = indices[k];
            core::Vector<core::real_t, Lattice::D> u_base = u_target;
            if (per_node_velocity)
            {
                for (int d = 0; d < Lattice::D; ++d)
                    u_base[d] = spec.node_velocity[k][static_cast<std::size_t>(d)];
            }
            const auto u_node = scaled<Lattice>(u_base, ramp);
            auto opt_adj = geometry.neighbor_index<Lattice>(idx, interior_dir);
            if (!opt_adj)
                continue;

            const core::Index adj = *opt_adj;
            if (ctx.flags.get_flag(adj) != NodeFlag::FLUID)
                continue;

            const core::real_t rho_adj = ctx.macro.rho(adj);
            const core::real_t rho = rho_adj;
            const auto u_adj = ctx.macro.template velocity<Lattice::D>(adj);
            for (int i = 0; i < Lattice::Q; ++i)
            {
                const core::real_t feq_boundary = dynamics::compute_feq<Lattice>(i, rho, u_node);
                const core::real_t feq_adj = dynamics::compute_feq<Lattice>(i, rho_adj, u_adj);
                const core::real_t f_adj = ctx.layer.write(adj, i, ctx.parity);
                ctx.layer.write(idx, i, ctx.parity) = feq_boundary + (f_adj - feq_adj);
            }

            ctx.macro.rho(idx) = rho;
            ctx.macro.template set_velocity<Lattice::D>(idx, u_node);
        }
    }

} // namespace opencal::boundaries::pdf::inlet_outlet::velocity_inlet
