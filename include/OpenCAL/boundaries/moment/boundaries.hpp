#pragma once
// ============================================================================
//  boundaries.hpp — built-in moment conditions and their registration
// ============================================================================
//
//  Include this header to get every built-in condition plus the single
//  registration entry point.  Conditions are grouped by physical role so a
//  caller that only needs walls does not pull in inlet/outlet code.

#include <OpenCAL/boundaries/moment/moment_inlet_outlet.hpp>
#include <OpenCAL/boundaries/moment/moment_periodic_symmetry.hpp>
#include <OpenCAL/boundaries/moment/moment_wall.hpp>

namespace opencal::boundaries::moment
{

    template <int D, class MacroT = core::real_t, class PiT = core::real_t>
    void register_builtin_boundaries(BoundaryRegistry<D, MacroT, PiT> &registry)
    {
        register_wall_conditions(registry);
        register_inlet_outlet_conditions(registry);
        register_periodic_symmetry_conditions(registry);
    }

} // namespace opencal::boundaries::moment
