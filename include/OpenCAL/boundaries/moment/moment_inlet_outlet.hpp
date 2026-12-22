#pragma once

#include <OpenCAL/boundaries/moment/boundary.hpp>
#include <OpenCAL/boundaries/moment/convective_outlet.hpp>
#include <OpenCAL/boundaries/moment/pressure_outlet.hpp>
#include <OpenCAL/boundaries/moment/velocity_inlet.hpp>
#include <OpenCAL/boundaries/moment/zero_gradient.hpp>

namespace opencal::boundaries::moment {

/// Registers the conditions that prescribe or extrapolate a boundary value.
template <int D, class MacroT = core::real_t, class PiT = core::real_t>
void register_inlet_outlet_conditions(BoundaryRegistry<D, MacroT, PiT> &registry)
{
    registry.add(BoundaryKind::VelocityInlet,
                 &VelocityInlet<D, MacroT, PiT>::make);
    registry.add(BoundaryKind::ZeroGradientOutlet,
                 &ZeroGradientOutlet<D, MacroT, PiT>::make);
    registry.add(BoundaryKind::ConvectiveOutlet,
                 &ConvectiveOutlet<D, MacroT, PiT>::make);
    registry.add(BoundaryKind::PressureOutlet,
                 &PressureOutlet<D, MacroT, PiT>::make);
}

} // namespace opencal::boundaries::moment
