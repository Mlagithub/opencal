#pragma once

#include <OpenCAL/core/config.hpp>
#include <OpenCAL/initialization/initial_condition.hpp>
#include <OpenCAL/physics/model_definition.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>

namespace opencal
{

    namespace preprocessing
    {
        struct PreprocessingResult;
    }

    namespace initialization
    {

        /// Write the macro state into every fluid distribution of one block whose
        /// `written` flag is set.  PDF blocks receive the equilibrium distribution;
        /// moment blocks receive rho/u/Pi = 0 in both layers.
        void project_initial_fields(SimulationAssembly::BlockState &blk,
                                    const InitialFieldSet &fields,
                                    const ModelDefinition &definition);

        /// Read `InitialCondition` from `config.root`, fill a per-block InitialFieldSet
        /// and project it.  The initial conditions own their parameter parsing, so the
        /// thin Config only has to carry the root view and the grid.  Each local block
        /// samples its own nodes (halo included), so blocks do not restart from the
        /// same global phase.
        void apply_initial_conditions(SimulationAssembly &sim, const Config &config,
                                      const preprocessing::PreprocessingResult &prep,
                                      const ModelDefinition &definition);

    } // namespace initialization
} // namespace opencal
