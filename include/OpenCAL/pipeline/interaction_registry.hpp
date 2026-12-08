#pragma once
// ============================================================================
//  interaction_registry.hpp — couples distributions per CouplingSpec
// ============================================================================
//
//  Each coupling type is a handler registered into the generic core::Registry.
//  apply_interactions() looks the handler up and invokes it; the registry lives
//  beside the registrations in interaction_registry.cpp.

#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/pipeline/distribution_spec.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>

#include <functional>
#include <string>
#include <vector>

namespace opencal {

using InteractionHandler =
    std::function<void(SimulationAssembly&, const CouplingSpec&)>;

using InteractionRegistry = core::Registry<std::string, InteractionHandler>;

InteractionRegistry& interaction_registry();

void apply_interactions(SimulationAssembly& sim,
                        const std::vector<CouplingSpec>& couplings);

} // namespace opencal
