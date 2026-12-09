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

void apply_interactions(SimulationAssembly& sim,
                        const std::vector<CouplingSpec>& couplings);

/// Built-in coupling handlers, defined in interaction_registry.cpp.  They are
/// registered from this header, so any translation unit that includes it also
/// links the handlers and populates the registry.
void register_pseudopotential(SimulationAssembly& sim, const CouplingSpec& spec);
void register_boussinesq(SimulationAssembly& sim, const CouplingSpec& spec);
void register_phasefield(SimulationAssembly& sim, const CouplingSpec& spec);

OPENCAL_REGISTER_VALUE(
    InteractionRegistry::instance(), std::string("Pseudopotential"),
    InteractionHandler{&register_pseudopotential}, interaction_pseudopotential);
OPENCAL_REGISTER_VALUE(
    InteractionRegistry::instance(), std::string("Boussinesq"),
    InteractionHandler{&register_boussinesq}, interaction_boussinesq);
OPENCAL_REGISTER_VALUE(
    InteractionRegistry::instance(), std::string("PhaseField"),
    InteractionHandler{&register_phasefield}, interaction_phasefield);

} // namespace opencal
