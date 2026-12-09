#pragma once

#include <OpenCAL/core/config.hpp>
#include <OpenCAL/initialization/initial_condition.hpp>
#include <OpenCAL/physics/model_definition.hpp>

namespace opencal
{

struct SimulationAssembly;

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

/// Read `InitialCondition` from `config.root`, fill an InitialFieldSet and
/// project it.  The initial conditions own their parameter parsing, so the
/// thin Config only has to carry the root view and the grid.
/// `flags` is local in serial / MPI-PDF and global for the moment path.
void apply_initial_conditions(SimulationAssembly &sim,
                              const Config &config,
                              const preprocessing::PreprocessingResult &prep,
                              const domain::FlagField &flags,
                              const ModelDefinition &definition);

} // namespace initialization
} // namespace opencal
