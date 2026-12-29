#pragma once
// ============================================================================
//  boundary.hpp — moment-space boundary context
// ============================================================================
//
//  A moment boundary patch is a list of nodes plus, for gradient-type
//  conditions, the neighbour that supplies the sampled value.  Inside one
//  step the order is fixed:
//
//      collide -> gather -> wall correction -> post_stream -> swap
//
//  The condition implementations are pure projection functions over the two
//  layer views carried by the context; a view is bound to one layer, so the
//  context is rebuilt every step.  A condition contributes at the
//  ApplyBoundary stage only: the Reconstruct stage carries no moment boundary
//  projection.

#include <OpenCAL/boundaries/boundary_kind.hpp>
#include <OpenCAL/boundaries/boundary_spec.hpp>
#include <OpenCAL/core/geometry_data/surface_data.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/representation/moment/view.hpp>

#include <cstdint>
#include <vector>

namespace opencal::boundaries::moment
{

    /// One node of a patch.  Shared with the distribution boundary description
    /// so the zone parser and both builders agree on donor/q semantics.
    using boundaries::PatchNode;

    /// Build patch nodes from cut links.
    ///
    /// The wall node is the patch target and the adjacent fluid node is its
    /// donor, so the patch and the link the kernel walks can never disagree
    /// about which value a gradient condition samples.  q and normal stay on
    /// the link rather than being copied, keeping one authority for the
    /// surface geometry.
    inline std::vector<PatchNode> patch_nodes_from_links(core::span<const core::SurfaceData> links)
    {
        std::vector<PatchNode> patch;
        patch.reserve(links.size());
        for (const core::SurfaceData &link : links)
            patch.push_back({link.wall_idx, link.fluid_idx, true});
        return patch;
    }

    /// Everything a moment projection needs for one step.  dt and omega stay
    /// explicit so the same constraint works at any lattice speed.
    template <int D, class MacroT, class PiT> struct BoundaryContext
    {
        opencal::representation::moment::MomentView<D, MacroT, PiT> cur;
        opencal::representation::moment::MomentView<D, MacroT, PiT> nxt;
        core::real_t dt{1};
        core::real_t omega{1};
        std::uint64_t step{0};
    };

    /// Moment conditions consume the shared boundary description directly; the
    /// kind travels inside the spec, so no representation-specific mirror type
    /// is needed.
    using BoundarySpec = boundaries::BoundarySpec;

} // namespace opencal::boundaries::moment
