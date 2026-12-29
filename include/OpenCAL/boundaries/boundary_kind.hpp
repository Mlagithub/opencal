#pragma once
// ============================================================================
//  boundary_kind.hpp — the single name catalogue for boundary conditions
// ============================================================================
//
//  A zone names its condition with one string.  That string is resolved here,
//  once, into BoundaryKind; the shared constraint table maps the enum to the
//  physical rule both representations project, and the capability table decides
//  which representation/backend implements it.  Keeping the name table in one
//  place is what makes "this configuration works with the Pdf representation
//  but not the Moment one" a property of the capability table rather than of a
//  spelling difference between two name lists.
//
//  Alternate spellings are accepted as aliases of the canonical kind.  An alias
//  is deliberately not a second kind: two spellings would let the same physical
//  condition carry two identities, and the two code paths would be free to
//  drift apart again.

#include <OpenCAL/core/enums.hpp>

#include <stdexcept>
#include <string>
#include <string_view>

namespace opencal::boundaries
{

    /// Canonical spelling of a kind.  Builders use it for the sweep labels they
    /// report, so a registered stage is named the same way the configuration names
    /// it.
    inline const char *boundary_kind_name(BoundaryKind kind)
    {
        switch (kind)
        {
        case BoundaryKind::VelocityInlet:
            return "VelocityInlet";
        case BoundaryKind::NeeVelocityInlet:
            return "VelocityInlet_NEE";
        case BoundaryKind::ZeroGradientOutlet:
            return "ZeroGradientOutlet";
        case BoundaryKind::ConvectiveOutlet:
            return "ConvectiveOutlet";
        case BoundaryKind::PressureOutlet:
            return "PressureOutlet";
        case BoundaryKind::Symmetry:
            return "Symmetry";
        case BoundaryKind::Periodic:
            return "Periodic";
        case BoundaryKind::BounceBack:
            return "BounceBack";
        case BoundaryKind::MovingWall:
            return "MovingWall";
        case BoundaryKind::CurvedWall:
            return "CurvedWall";
        }
        return "Unknown";
    }

    /// Resolve a configuration spelling to its kind.
    ///
    /// Throws on an unknown name: a zone that cannot be applied has to fail while
    /// the configuration is read, because both builders allocate storage before
    /// they reach the first boundary and a late failure leaves a half-built run.
    inline BoundaryKind parse_boundary_kind(std::string_view name)
    {
        if (name == "VelocityInlet")
            return BoundaryKind::VelocityInlet;
        if (name == "VelocityInlet_NEE")
            return BoundaryKind::NeeVelocityInlet;
        if (name == "ZeroGradientOutlet")
            return BoundaryKind::ZeroGradientOutlet;
        if (name == "ConvectiveOutlet" || name == "ConvectiveOutflow")
            return BoundaryKind::ConvectiveOutlet;
        if (name == "PressureOutlet" || name == "Pressure_AntiBB")
            return BoundaryKind::PressureOutlet;
        if (name == "Symmetry")
            return BoundaryKind::Symmetry;
        if (name == "Periodic")
            return BoundaryKind::Periodic;
        if (name == "BounceBack")
            return BoundaryKind::BounceBack;
        if (name == "MovingWall")
            return BoundaryKind::MovingWall;
        if (name == "CurvedWall")
            return BoundaryKind::CurvedWall;
        throw std::invalid_argument("unknown boundary kind: " + std::string(name));
    }

} // namespace opencal::boundaries
