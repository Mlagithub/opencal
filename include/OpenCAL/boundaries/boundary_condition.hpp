#pragma once
// ============================================================================
//  boundary_condition.hpp — distribution boundary base + registration inputs
// ============================================================================
//
//  A distribution boundary is an IBoundaryCondition bound to the default
//  BoundaryContext (which carries the parity).  The alias keeps the
//  registration macros readable and gives every boundary header the lattice
//  and factory declarations it needs to self-register.

#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/interfaces/IBoundaryCondition.hpp>

namespace opencal::boundaries
{

    using DistributionBoundaryCondition = core::IBoundaryCondition<core::BoundaryContext>;

} // namespace opencal::boundaries

// ============================================================================
//  Registration macro
// ============================================================================
//
//  A distribution condition is keyed by BoundaryKind, so the table it lands in
//  is addressed by the same value the configuration resolved and the moment and
//  device registries use.  One line per lattice variant, as before.
//
//  OPENCAL_REGISTER_BOUNDARY(Impl, Lat, ArgsTuple, Kind, suffix)
#define OPENCAL_REGISTER_BOUNDARY(Impl, Lat, ArgsTuple, Kind, suffix)                              \
    OPENCAL_REGISTER_KIND(opencal::BoundaryKind,                                                   \
                          opencal::boundaries::DistributionBoundaryCondition, Impl, Lat,           \
                          ArgsTuple, Kind, suffix)
