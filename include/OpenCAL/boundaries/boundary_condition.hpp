#pragma once
// ============================================================================
//  boundary_condition.hpp — distribution boundary base + registration inputs
// ============================================================================
//
//  A distribution boundary is an IBoundaryCondition bound to the default
//  BoundaryContext (which carries the parity).  The alias keeps the
//  registration macros readable and gives every boundary header the lattice
//  and factory declarations it needs to self-register.

#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/interfaces/IBoundaryCondition.hpp>

namespace opencal::boundaries {

using DistributionBoundaryCondition =
    core::IBoundaryCondition<core::BoundaryContext>;

} // namespace opencal::boundaries
