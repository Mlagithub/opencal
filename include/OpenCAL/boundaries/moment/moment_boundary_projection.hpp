#pragma once
// ============================================================================
//  moment_boundary_projection.hpp — shared constraint → moment projection
// ============================================================================
//
//  One projection function handles every moment constraint.  The math is pure
//  algebra over the two layer views and runs at the post-stream stage: the
//  produced layer is edited from the donor values, while wall and periodic
//  constraints are carried by the kernel's cut links and periodic flags rather
//  than node writes.  The Reconstruct stage is accepted for the sweep contract
//  and projects nothing.

#include <OpenCAL/boundaries/boundary_constraint.hpp>
#include <OpenCAL/boundaries/moment/boundary.hpp>
#include <OpenCAL/core/enums.hpp>
#include <OpenCAL/representation/moment/view.hpp>

#include <array>
#include <cmath>
#include <vector>

namespace opencal::boundaries::moment
{

    namespace detail
    {
        /// 余弦斜坡：两端一阶导为零，阶跃入口不再激起进出口之间的驻波。
        inline core::real_t ramped_fraction(int ramp_steps, std::uint64_t step)
        {
            if (ramp_steps <= 0)
                return core::real_t(1);
            const auto limit = static_cast<std::uint64_t>(ramp_steps);
            if (step >= limit)
                return core::real_t(1);
            const auto s = static_cast<core::real_t>(step) / static_cast<core::real_t>(limit);
            return core::real_t(0.5) *
                   (core::real_t(1) - std::cos(core::real_t(3.14159265358979323846) * s));
        }

        template <int D, class MacroT, class PiT>
        inline void project_post_stream(const BoundaryConstraint &constraint,
                                        BoundaryContext<D, MacroT, PiT> &ctx)
        {
            using layout = opencal::representation::moment::MomentLayout<D>;
            const BoundarySpec &spec = constraint.spec;
            switch (constraint.kind)
            {
            case BoundaryConstraintKind::PrescribedVelocity:
            {
                const core::real_t ramp = ramped_fraction(spec.ramp_steps, ctx.step);
                for (std::size_t i = 0; i < spec.patch.size(); ++i)
                {
                    const PatchNode &p = spec.patch[i];
                    const std::array<core::real_t, 3> &base =
                        spec.node_velocity.empty() ? spec.velocity : spec.node_velocity[i];
                    ctx.nxt.set_rho(p.node, spec.rho);
                    for (int d = 0; d < D; ++d)
                        ctx.nxt.set_u(p.node, d, base[d] * ramp);
                    for (int c = 0; c < layout::n_pi; ++c)
                        ctx.nxt.set_pi(p.node, c, core::real_t(0));
                }
                return;
            }
            case BoundaryConstraintKind::ZeroGradient:
            {
                for (const PatchNode &p : spec.patch)
                {
                    if (!p.has_donor)
                        continue;
                    const core::Index donor = p.donor;
                    ctx.nxt.set_rho(p.node, ctx.nxt.rho(donor));
                    for (int d = 0; d < D; ++d)
                        ctx.nxt.set_u(p.node, d, ctx.nxt.u(donor, d));
                    for (int c = 0; c < layout::n_pi; ++c)
                        ctx.nxt.set_pi(p.node, c, ctx.nxt.pi(donor, c));
                }
                return;
            }
            case BoundaryConstraintKind::PrescribedPressure:
            {
                for (const PatchNode &p : spec.patch)
                {
                    if (!p.has_donor)
                        continue;
                    const core::Index donor = p.donor;
                    ctx.nxt.set_rho(p.node, spec.rho);
                    for (int d = 0; d < D; ++d)
                        ctx.nxt.set_u(p.node, d, ctx.nxt.u(donor, d));
                    for (int c = 0; c < layout::n_pi; ++c)
                        ctx.nxt.set_pi(p.node, c, ctx.nxt.pi(donor, c));
                }
                return;
            }
            case BoundaryConstraintKind::Convective:
            {
                const core::real_t c = spec.coefficient;
                const core::real_t inv = core::real_t(1) / (core::real_t(1) + c);
                for (const PatchNode &p : spec.patch)
                {
                    if (!p.has_donor)
                        continue;
                    const core::Index n = p.node;
                    const core::Index donor = p.donor;
                    ctx.nxt.set_rho(n, (ctx.cur.rho(n) + c * ctx.nxt.rho(donor)) * inv);
                    for (int d = 0; d < D; ++d)
                        ctx.nxt.set_u(n, d, (ctx.cur.u(n, d) + c * ctx.nxt.u(donor, d)) * inv);
                    for (int k = 0; k < layout::n_pi; ++k)
                        ctx.nxt.set_pi(n, k, (ctx.cur.pi(n, k) + c * ctx.nxt.pi(donor, k)) * inv);
                }
                return;
            }
            case BoundaryConstraintKind::Symmetry:
            {
                const int axis = spec.axis;
                for (const PatchNode &p : spec.patch)
                {
                    if (!p.has_donor)
                        continue;
                    const core::Index n = p.node;
                    const core::Index donor = p.donor;
                    ctx.nxt.set_rho(n, ctx.nxt.rho(donor));
                    for (int d = 0; d < D; ++d)
                    {
                        const core::real_t u = ctx.nxt.u(donor, d);
                        ctx.nxt.set_u(n, d, d == axis ? -u : u);
                    }
                    for (int i = 0; i < D; ++i)
                        for (int j = i; j < D; ++j)
                        {
                            const core::real_t sign = (i == axis ? -1 : 1) * (j == axis ? -1 : 1);
                            ctx.nxt.set_pi(n, i, j, sign * ctx.nxt.pi(donor, i, j));
                        }
                }
                return;
            }
            case BoundaryConstraintKind::NoSlip:
            case BoundaryConstraintKind::MovingNoSlip:
            case BoundaryConstraintKind::Periodic:
                return;
            }
        }
    } // namespace detail

    /// Project one shared constraint onto the moment layers.  Wall and periodic
    /// constraints are markers only: the cut-link pass and the periodic flags
    /// already carry their effect, so the projection writes nothing.
    template <int D, class MacroT, class PiT>
    void project_moment_boundary(const BoundaryConstraint &constraint,
                                 BoundaryContext<D, MacroT, PiT> &ctx, StepStage stage)
    {
        if (stage == StepStage::Reconstruct)
            return;
        if (stage != StepStage::ApplyBoundary)
            return;
        detail::project_post_stream(constraint, ctx);
    }

} // namespace opencal::boundaries::moment
