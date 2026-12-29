#pragma once
// ============================================================================
//  pdf_boundary_context.hpp — one-step distribution projection context
// ============================================================================
//
//  A distribution projection function receives the views it writes, the flag
//  field it uses to find fluid neighbours, and the step parity.  The context
//  is rebuilt per call because a view is bound to the current layer.  A
//  curved wall carries its cold-path cut links through the context so the hot
//  projection never rebuilds the geometry.

#include <OpenCAL/core/geometry_data/surface_data.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/representation/pdf/view.hpp>
#include <OpenCAL/representation/state_layer.hpp>

#include <unordered_map>
#include <vector>

namespace opencal::boundaries::pdf
{

    /// Per-wall-node cut links built once at compile time for a curved wall.
    using BoundaryCutLinks = std::unordered_map<core::Index, std::vector<core::SurfaceData>>;

    /// Projection context.  Populations are addressed through the shared
    /// state-layer adapter (`layer.read/write`) rather than the concrete view,
    /// so the boundary code depends on the same hot-path contract as the rest
    /// of the representation; the periodic flags come from the adapter so the
    /// geometry is built without touching the view directly.
    template <typename Lattice> struct PdfBoundaryContext
    {
        opencal::representation::pdf::PdfStateLayer<Lattice> layer;
        opencal::representation::pdf::MacroView macro;
        const domain::FlagField &flags;
        core::Index nx = 0;
        core::Index ny = 0;
        core::Index nz = 0;
        int parity = 0;
        core::Index step = 0;
        const BoundaryCutLinks *cut_links = nullptr;
    };

} // namespace opencal::boundaries::pdf
