// ============================================================================
//  register_builtins.cpp — one translation unit holding the built-in tables
// ============================================================================
//
//  Every built-in distribution boundary registers itself from its own header.
//  Collecting those headers here means the registration tables belong to the
//  library rather than to whichever application happens to include the
//  aggregate header: the anchor below is referenced from the compile root, so
//  the linker keeps this object file and its static initialisers run.

#include <OpenCAL/boundaries/register_builtins.hpp>

#include <OpenCAL/boundaries/pdf/inlet_outlet/outflow/convective_outflow.hpp>
#include <OpenCAL/boundaries/pdf/inlet_outlet/outflow/zero_gradient.hpp>
#include <OpenCAL/boundaries/pdf/inlet_outlet/pressure_bc/pressure_outlet.hpp>
#include <OpenCAL/boundaries/pdf/inlet_outlet/velocity_inlet/nee.hpp>
#include <OpenCAL/boundaries/pdf/wall/bounce_back.hpp>
#include <OpenCAL/boundaries/pdf/wall/curved_wall.hpp>
#include <OpenCAL/boundaries/pdf/wall/moving_wall.hpp>

namespace opencal::boundaries
{

    void ensure_builtin_boundaries_linked()
    {
    }

} // namespace opencal::boundaries
