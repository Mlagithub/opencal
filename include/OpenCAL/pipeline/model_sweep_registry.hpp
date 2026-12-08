#pragma once
// ============================================================================
//  model_sweep_registry.hpp — cold-path builders for declared model sweeps
// ============================================================================
//
//  A model describes the sweeps it needs in ModelDefinition-style SweepSpec
//  entries.  The pipeline resolves each kind through this registry and appends
//  the resulting ISweep to the scheduler phase declared by the spec.  Models
//  therefore never touch the scheduler or construct sweeps.

#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/interfaces/ISweep.hpp>
#include <OpenCAL/physics/model_definition.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>

#include <memory>
#include <string>
#include <vector>

namespace opencal::pipeline {

using ModelSweepRegistry =
    core::Registry<std::string, std::shared_ptr<core::ISweep>,
                   SimulationAssembly&, const SweepSpec&>;

/// The registry instance lives beside the registrations in
/// model_sweep_builders.cpp, so calling create_model_sweeps() also links them.
ModelSweepRegistry& model_sweep_registry();

/// Builds every declared sweep and dispatches it to the phase named by the
/// spec.  Throws on an unknown kind.
void create_model_sweeps(SimulationAssembly& sim,
                         const std::vector<SweepSpec>& specs);

} // namespace opencal::pipeline
