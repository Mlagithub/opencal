#pragma once
// ============================================================================
//  boundary_condition_registry.hpp — representation/scheme boundary catalogue
// ============================================================================
//
//  This is a catalogue, not a factory: it records which condition names each
//  (representation, scheme) pair accepts, together with the physical role.
//  Construction still belongs to the boundary builder, which needs patch
//  geometry.  The catalogue exists so configuration errors surface before any
//  storage is allocated.
//
//  Entries are plain core::Registry values registered at static-init time.

#include <OpenCAL/boundaries/boundary_spec.hpp>
#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/core/representation_kind.hpp>

#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace opencal::boundaries {

struct BoundaryKey {
    core::RepresentationKind representation;
    std::string scheme;
    std::string name;

    bool operator<(const BoundaryKey& other) const
    {
        return std::tie(representation, scheme, name) <
               std::tie(other.representation, other.scheme, other.name);
    }
};

using BoundaryRegistry =
    core::Registry<BoundaryKey, std::optional<BoundaryRole>>;

inline BoundaryRegistry& boundary_registry()
{
    return BoundaryRegistry::instance();
}

/// Adds one entry, rejecting a duplicate key (useful for tests and for
/// callers that build a private catalogue).
inline void add_boundary(BoundaryRegistry& registry,
                         core::RepresentationKind representation,
                         std::string_view scheme, std::string_view name,
                         BoundaryRole role)
{
    BoundaryKey key{representation, std::string(scheme), std::string(name)};
    if (!registry.regist_value(key, role)) {
        throw std::invalid_argument(
            "duplicate boundary condition: " + std::string(name));
    }
}

inline std::optional<BoundaryRole>
boundary_role(core::RepresentationKind representation, std::string_view scheme,
              std::string_view name)
{
    return boundary_registry().try_create(
        BoundaryKey{representation, std::string(scheme), std::string(name)});
}

inline std::vector<std::string>
boundary_names(core::RepresentationKind representation, std::string_view scheme)
{
    std::vector<std::string> result;
    for (const auto& key : boundary_registry().keys()) {
        if (key.representation == representation && key.scheme == scheme)
            result.push_back(key.name);
    }
    return result;
}

/// Throws when a configuration names a condition the pair cannot build.
inline void validate_boundary_name(core::RepresentationKind representation,
                                   std::string_view scheme,
                                   std::string_view name)
{
    if (!boundary_role(representation, scheme, name)) {
        throw std::invalid_argument(
            "unsupported boundary condition '" + std::string(name) +
            "' for the selected representation/scheme");
    }
}

namespace detail {

OPENCAL_REGISTER_VALUE(
    boundary_registry(),
    (BoundaryKey{core::RepresentationKind::Pdf, "Pull", "BounceBack"}),
    BoundaryRole::Wall, bc_pdf_bounce_back);
OPENCAL_REGISTER_VALUE(
    boundary_registry(),
    (BoundaryKey{core::RepresentationKind::Pdf, "Pull", "CurvedWall"}),
    BoundaryRole::Wall, bc_pdf_curved_wall);
OPENCAL_REGISTER_VALUE(
    boundary_registry(),
    (BoundaryKey{core::RepresentationKind::Pdf, "Pull", "MovingWall"}),
    BoundaryRole::Wall, bc_pdf_moving_wall);
OPENCAL_REGISTER_VALUE(
    boundary_registry(),
    (BoundaryKey{core::RepresentationKind::Pdf, "Pull", "VelocityInlet"}),
    BoundaryRole::Inlet, bc_pdf_velocity_inlet);
OPENCAL_REGISTER_VALUE(
    boundary_registry(),
    (BoundaryKey{core::RepresentationKind::Pdf, "Pull", "ZeroGradientOutlet"}),
    BoundaryRole::Outlet, bc_pdf_zero_gradient_outlet);
OPENCAL_REGISTER_VALUE(
    boundary_registry(),
    (BoundaryKey{core::RepresentationKind::Pdf, "Pull", "ConvectiveOutflow"}),
    BoundaryRole::Outlet, bc_pdf_convective_outflow);
#ifdef OPENCAL_ENABLE_CUDA
OPENCAL_REGISTER_VALUE(
    boundary_registry(),
    (BoundaryKey{core::RepresentationKind::Pdf, "Pull", "VelocityInlet_NEE"}),
    BoundaryRole::Inlet, bc_pdf_velocity_inlet_nee);
OPENCAL_REGISTER_VALUE(
    boundary_registry(),
    (BoundaryKey{core::RepresentationKind::Pdf, "Pull", "Pressure_AntiBB"}),
    BoundaryRole::Pressure, bc_pdf_pressure_anti_bb);
OPENCAL_REGISTER_VALUE(
    boundary_registry(),
    (BoundaryKey{core::RepresentationKind::Pdf, "Pull", "Periodic"}),
    BoundaryRole::Periodic, bc_pdf_periodic);
#endif

OPENCAL_REGISTER_VALUE(
    boundary_registry(),
    (BoundaryKey{core::RepresentationKind::Moment, "Home", "BounceBack"}),
    BoundaryRole::Wall, bc_home_bounce_back);
OPENCAL_REGISTER_VALUE(
    boundary_registry(),
    (BoundaryKey{core::RepresentationKind::Moment, "Home", "MovingWall"}),
    BoundaryRole::Wall, bc_home_moving_wall);
OPENCAL_REGISTER_VALUE(
    boundary_registry(),
    (BoundaryKey{core::RepresentationKind::Moment, "Home", "VelocityInlet"}),
    BoundaryRole::Inlet, bc_home_velocity_inlet);
OPENCAL_REGISTER_VALUE(
    boundary_registry(),
    (BoundaryKey{core::RepresentationKind::Moment, "Home", "ZeroGradientOutlet"}),
    BoundaryRole::Outlet, bc_home_zero_gradient_outlet);
OPENCAL_REGISTER_VALUE(
    boundary_registry(),
    (BoundaryKey{core::RepresentationKind::Moment, "Home", "ConvectiveOutlet"}),
    BoundaryRole::Outlet, bc_home_convective_outlet);
OPENCAL_REGISTER_VALUE(
    boundary_registry(),
    (BoundaryKey{core::RepresentationKind::Moment, "Home", "Symmetry"}),
    BoundaryRole::Symmetry, bc_home_symmetry);
OPENCAL_REGISTER_VALUE(
    boundary_registry(),
    (BoundaryKey{core::RepresentationKind::Moment, "Home", "Periodic"}),
    BoundaryRole::Periodic, bc_home_periodic);

} // namespace detail

} // namespace opencal::boundaries
