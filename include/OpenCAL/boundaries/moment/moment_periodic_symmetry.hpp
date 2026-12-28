#pragma once

#include <OpenCAL/boundaries/moment/boundary.hpp>
#include <OpenCAL/boundaries/moment/periodic.hpp>
#include <OpenCAL/boundaries/moment/symmetry.hpp>

namespace opencal::boundaries::moment
{

    /// Registers the conditions that copy or mirror a patch across a face.
    template <int D, class MacroT = core::real_t, class PiT = core::real_t>
    void register_periodic_symmetry_conditions(BoundaryRegistry<D, MacroT, PiT> &registry)
    {
        registry.add(BoundaryKind::Periodic, &Periodic<D, MacroT, PiT>::make);
        registry.add(BoundaryKind::Symmetry, &Symmetry<D, MacroT, PiT>::make);
    }

} // namespace opencal::boundaries::moment
