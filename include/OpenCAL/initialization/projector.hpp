#pragma once

#include <OpenCAL/initialization/initial_condition.hpp>
#include <OpenCAL/physics/model_definition.hpp>

namespace opencal
{

struct SimulationAssembly;
struct SimulationSpec;

namespace domain { class FlagField; }
namespace preprocessing { struct PreprocessingResult; }

namespace initialization
{

/// Write the macro state into every fluid block whose `written` flag is set.
/// PDF blocks receive the equilibrium distribution; moment blocks receive
/// rho/u/Pi = 0 in both layers.
void project_initial_fields(SimulationAssembly &sim,
                            const InitialFieldSet &fields,
                            const ModelDefinition &definition);

/// Resolve `spec.init_conditions`, fill an InitialFieldSet, and project it.
/// `flags` is local in serial / MPI-PDF and global for the moment path.
void apply_initial_conditions(SimulationAssembly &sim,
                              const SimulationSpec &spec,
                              const preprocessing::PreprocessingResult &prep,
                              const domain::FlagField &flags,
                              const ModelDefinition &definition);

} // namespace initialization
} // namespace opencal
