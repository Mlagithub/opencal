#pragma once
// ============================================================================
//  boundary.hpp — moment-space boundary interface and registry
// ============================================================================
//
//  A moment boundary never sees a distribution.  A patch is a list of nodes
//  plus, for gradient type conditions, the neighbour that supplies the
//  sampled value.  Inside one step the order is fixed:
//
//      pre_stream -> collide -> gather -> wall correction -> post_stream -> swap
//
//  pre_stream edits the layer being read (a time dependent inflow, for
//  example) and post_stream writes the layer being produced.  A view is bound
//  to one layer, so a condition must not retain it across steps; the caller
//  rebuilds the context every step.
//
//  Wall bounce-back is a kernel stage rather than a node write because the
//  cut links are sparse and the kernel already walks them.  The wall kinds
//  therefore act as markers carrying a zone label, and a moving wall also
//  carries its velocity, so the assembly can forward them to the kernel.
//
//  Each condition exposes a static make() with the factory signature below.
//  Registering it is one line in register_builtin_boundaries(), so a new
//  condition costs one file plus one line.

#include <OpenCAL/boundaries/boundary_kind.hpp>
#include <OpenCAL/boundaries/boundary_spec.hpp>
#include <OpenCAL/core/geometry_data/surface_data.hpp>
#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/representation/moment/view.hpp>
#include <OpenCAL/core/types.hpp>

#include <array>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <stdexcept>
#include <string>
#include <utility>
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
    inline std::vector<PatchNode> patch_nodes_from_links(
        core::span<const core::SurfaceData> links)
    {
        std::vector<PatchNode> patch;
        patch.reserve(links.size());
        for (const core::SurfaceData &link : links)
            patch.push_back({link.wall_idx, link.fluid_idx, true});
        return patch;
    }

    /// Everything a condition needs for one step.  dt and omega stay explicit
    /// so the same condition works at any lattice speed.
    template <int D, class MacroT, class PiT>
    struct BoundaryContext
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

    template <int D, class MacroT, class PiT>
    class IMomentBoundary
    {
    public:
        using context_t = BoundaryContext<D, MacroT, PiT>;
        virtual ~IMomentBoundary() = default;

        virtual const char *name() const = 0;

        virtual void pre_stream(context_t &) {}
        virtual void post_stream(context_t &) {}
        virtual void accumulate_force(std::array<core::real_t, 3> &) const {}
    };

    template <int D, class MacroT, class PiT>
    using boundary_factory =
        std::unique_ptr<IMomentBoundary<D, MacroT, PiT>> (*)(const BoundarySpec &);

    /// Kind -> factory table.  The kind is the only selector: a name is
    /// resolved once by the configuration parser, so a condition added here is
    /// reachable only through the shared catalogue.
    template <int D, class MacroT, class PiT>
    class BoundaryRegistry
    {
    public:
        using boundary_t = IMomentBoundary<D, MacroT, PiT>;
        using factory_t = boundary_factory<D, MacroT, PiT>;
        using registry_t =
            core::Registry<BoundaryKind, std::unique_ptr<boundary_t>, const BoundarySpec &>;

        void add(BoundaryKind kind, factory_t make)
        {
            factories_.regist(kind, std::move(make));
        }

        bool contains(BoundaryKind kind) const
        {
            return factories_.contains(kind);
        }

        std::unique_ptr<boundary_t> create(BoundaryKind kind,
                                           const BoundarySpec &spec) const
        {
            if (!factories_.contains(kind))
                throw std::runtime_error(std::string("unregistered boundary: ") +
                                         boundaries::boundary_kind_name(kind));
            return factories_.try_create(kind, spec);
        }

    private:
      registry_t factories_;
    };

} // namespace opencal::boundaries::moment
