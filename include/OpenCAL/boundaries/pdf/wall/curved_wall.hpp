#pragma once
// ============================================================================
//  curved_wall.hpp — curved wall projection over cold-path cut links
// ============================================================================
//
//  The cut links depend only on the block geometry and the wall indicator, so
//  they are built once during compilation.  The hot projection is the
//  interpolated bounce-back over that fixed link table.

#include <OpenCAL/boundaries/boundary_constraint.hpp>
#include <OpenCAL/boundaries/pdf/pdf_boundary_context.hpp>
#include <OpenCAL/boundaries/pdf/wall/interpolated_bb.hpp>
#include <OpenCAL/preprocessing/cut_link_plan.hpp>

namespace opencal::boundaries::pdf::wall
{

    template <typename Lattice>
    BoundaryCutLinks build_curved_wall_links(const BoundaryConstraint &constraint,
                                             const domain::FlagField &flags)
    {
        const BoundarySpec &spec = constraint.spec;
        if (!spec.indicator || !spec.block || !spec.global_grid)
            return {};
        const auto plan = preprocessing::build_block_curved_links<Lattice>(
            *spec.indicator, spec.domain_min, spec.spacing, flags, *spec.block, *spec.global_grid);
        return preprocessing::LinkDetector<Lattice>::by_wall(plan.links);
    }

    template <typename Lattice>
    void project_curved_wall(const BoundaryConstraint & /*constraint*/,
                             PdfBoundaryContext<Lattice> &ctx)
    {
        if (ctx.cut_links == nullptr || ctx.cut_links->empty())
            return;
        project_interpolated_bounce_back<Lattice>(*ctx.cut_links, ctx);
    }

} // namespace opencal::boundaries::pdf::wall
