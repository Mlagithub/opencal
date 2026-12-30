#pragma once
// ============================================================================
//  representation_capabilities.hpp — representation-level feature matrix
// ============================================================================
//
//  Some cold-path features are implemented by only one representation.  The
//  table records those answers once so configuration validation reads a
//  capability instead of repeating representation checks at each call site.
//
//  Static refinement is described by the shape it currently supports: number
//  of levels, refinement ratio, whether checkpointing and model couplings are
//  allowed, how many distributions a model may declare, which boundary kinds
//  are validated and whether the device backend implements it.  Validation
//  aggregates every violated field into one error so a configuration is fixed
//  in one pass instead of one failure at a time.

#include <OpenCAL/boundaries/boundary_kind.hpp>
#include <OpenCAL/core/enums.hpp>

#include <cstddef>
#include <string>
#include <string_view>

namespace opencal
{

    struct RepresentationCapability
    {
        RepresentationKind representation;
        bool static_refinement = false;
        /// Total levels including the coarse level; 0 = refinement unsupported.
        int refinement_levels = 0;
        /// Refinement ratio the implementation supports; 0 = none.
        int refinement_ratio = 0;
        bool refinement_with_checkpoint = false;
        bool refinement_with_coupling = false;
        /// Maximum number of distributions a model may declare under refinement.
        int refinement_max_distributions = 0;
        bool refinement_on_cuda = false;
        /// Comma-separated canonical boundary kind names validated under
        /// refinement; null means none.
        const char *refinement_boundaries = nullptr;
    };

    inline constexpr RepresentationCapability kRepresentationCapabilities[] = {
        {RepresentationKind::Pdf, true, 2, 2, true, false, 1, false,
         "BounceBack,Periodic,VelocityInlet,PressureOutlet,ConvectiveOutlet"},
        {RepresentationKind::Moment, true, 2, 2, true, false, 1, false,
         "BounceBack,Periodic,VelocityInlet,PressureOutlet,ConvectiveOutlet"},
    };

    inline constexpr const RepresentationCapability &representation_capability(
        RepresentationKind representation)
    {
        for (const RepresentationCapability &entry : kRepresentationCapabilities)
            if (entry.representation == representation)
                return entry;
        return kRepresentationCapabilities[0];
    }

    inline constexpr bool representation_supports_static_refinement(
        RepresentationKind representation)
    {
        return representation_capability(representation).static_refinement;
    }

    /// True when `kind` appears in the capability's validated boundary list.
    inline bool refinement_supports_boundary(const RepresentationCapability &capability,
                                             BoundaryKind kind)
    {
        if (capability.refinement_boundaries == nullptr)
            return false;
        const std::string_view supported(capability.refinement_boundaries);
        const std::string_view name = boundaries::boundary_kind_name(kind);
        std::size_t start = 0;
        while (start <= supported.size())
        {
            const std::size_t comma = supported.find(',', start);
            const std::size_t end = comma == std::string_view::npos ? supported.size() : comma;
            if (supported.substr(start, end - start) == name)
                return true;
            if (comma == std::string_view::npos)
                break;
            start = comma + 1;
        }
        return false;
    }

} // namespace opencal
