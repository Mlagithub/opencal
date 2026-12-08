#pragma once
// ============================================================================
//  observer_registry.hpp — observers that sample the moment representation
// ============================================================================
//
//  Moment observers need the concrete engine (its `current_view()` is part of
//  the engine type), so the registry takes a small callback bundle instead of
//  a type-erased simulation pointer.  The builder supplies the sampling
//  closures; this module owns the CSV writing and the observer lifecycle.

#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/interfaces/IObserver.hpp>

#include <functional>
#include <memory>
#include <ostream>
#include <string>

namespace opencal::observers::moment
{

struct MomentObserverArgs
{
    core::Index interval = 0;
    std::string output_path;
    /// Total kinetic energy of the committed layer.
    std::function<double()> kinetic_energy;
    /// Append one spectrum block for the given step.
    std::function<void(std::ostream &, core::Index)> write_spectrum;
};

using MomentObserverRegistry =
    core::Registry<std::string, std::shared_ptr<core::IObserver>,
                   const MomentObserverArgs &>;

/// Registry anchor — call this (not `instance()`) so the built-in moment
/// observers are linked in.
MomentObserverRegistry &moment_observer_registry();

} // namespace opencal::observers::moment
