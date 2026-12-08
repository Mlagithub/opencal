#pragma once

#include <OpenCAL/boundaries/moment/bounce_back.hpp>
#include <OpenCAL/boundaries/moment/boundary.hpp>
#include <OpenCAL/boundaries/moment/moving_wall.hpp>

namespace opencal::boundaries::moment {

/// Registers every condition that acts on a solid wall.
template <int D, class MacroT = core::real_t, class PiT = core::real_t>
void register_wall_conditions(BoundaryRegistry<D, MacroT, PiT> &registry)
{
    registry.add(BoundaryKind::BounceBack,
                 &BounceBack<D, MacroT, PiT>::make);
    registry.add(BoundaryKind::MovingWall,
                 &MovingWall<D, MacroT, PiT>::make);
}

} // namespace opencal::boundaries::moment
