#pragma once
// ============================================================================
//  zero_gradient.hpp — zero-gradient outlet projection
// ============================================================================
//
//  A zero-gradient outflow lets rho, u and f leave unchanged across the
//  boundary, so the patch copies every population from its inward neighbour.
//  The neighbour coordinate is clamped to the block memory because an outlet
//  is expected on a non-periodic face.

#include <OpenCAL/boundaries/boundary_constraint.hpp>
#include <OpenCAL/boundaries/pdf/pdf_boundary_context.hpp>
#include <OpenCAL/core/face_direction.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>

#include <algorithm>
#include <vector>

namespace opencal::boundaries::pdf::inlet_outlet::outflow
{

    template <typename Lattice>
    void project_zero_gradient(const BoundaryConstraint &constraint,
                               PdfBoundaryContext<Lattice> &ctx)
    {
        const std::vector<core::Index> &indices = constraint.nodes;
        const core::LatticeIndex step = core::offset(constraint.spec.direction());
        const domain::GridGeometry grid(ctx.nx, ctx.ny, ctx.nz);
        for (core::Index idx : indices)
        {
            const core::LatticeIndex cell = grid.coords(idx);
            const int nx = std::clamp(cell.x + step.x, 0, static_cast<int>(ctx.nx) - 1);
            const int ny = std::clamp(cell.y + step.y, 0, static_cast<int>(ctx.ny) - 1);
            const int nz = std::clamp(cell.z + step.z, 0, static_cast<int>(ctx.nz) - 1);
            const core::Index inner_idx = grid.flat_index(core::LatticeIndex{nx, ny, nz});

            for (int i = 0; i < Lattice::Q; ++i)
                ctx.layer.write(idx, i, ctx.parity) = ctx.layer.write(inner_idx, i, ctx.parity);
        }
    }

} // namespace opencal::boundaries::pdf::inlet_outlet::outflow
