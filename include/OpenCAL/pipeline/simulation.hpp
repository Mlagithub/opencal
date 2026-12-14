#pragma once
// ============================================================================
//  simulation.hpp — unified LBM simulation API (de-templated)
// ============================================================================
//
//  Usage:
//    auto sim = Simulation::init(params.view(), "cavity");
//    sim.run();
//

#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/config.hpp>
#include <OpenCAL/core/config_utils.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/core/timer.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/index_lists.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/physics/IPhysicsModel.hpp>
#include <OpenCAL/pipeline/material_spec.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>

#include <configweave/config.h>

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace opencal
{

    // ============================================================================
    //  ParamValue + param_get — keeps existing definitions (compat w/ distribution_spec.hpp)
    // ============================================================================

    // ParamValue and param_get now live in core/config_utils.hpp
    using core::ParamValue;

    // ============================================================================
    //  Simulation — de-templated unified API
    // ============================================================================
    class Simulation
    {
    public:
        /// Parse the case, validate the representation/scheme combination and
        /// compile it.  Creating a Simulation has side effects: it creates the
        /// output directory, initialises the logger, runs preprocessing and
        /// allocates storage.
        static Simulation init(cfg::View root_view,
                               const std::string &name,
                               const std::string &output_dir = ".");

        const Config &config() const { return config_; }
        const std::string &output_dir() const { return output_dir_; }

        /// Advance exactly one step.  Returns false when a stop condition
        /// fires (divergence / convergence) or the assembly is not ready.
        bool step();

        /// Advance until `target_step` committed steps have run, or a stop
        /// condition fires.  This is the library entry point for staged runs
        /// (checkpointing, in-process analysis, custom drivers).
        bool run_to(core::Index target_step);

        /// initialize() + advance until Execution.MaxSteps or a stop.
        void run();

        /// Write a snapshot of the committed state at the current step.
        bool save_checkpoint();

        /// Restore the newest snapshot and publish its clock; the next step
        /// continues from the file instead of starting at zero.
        bool restore_checkpoint();

        /// Compiled state.  Intended for read-only inspection.
        SimulationAssembly &assembly()
        {
            ASSERT_ENSURE(assembly_ != nullptr, InvalidArgument, "Simulation",
                          "assembly() on a moved-from Simulation");
            return *assembly_;
        }
        const SimulationAssembly &assembly() const
        {
            ASSERT_ENSURE(assembly_ != nullptr, InvalidArgument, "Simulation",
                          "assembly() on a moved-from Simulation");
            return *assembly_;
        }

    private:
        Simulation() = default; // private — only init() constructs
        void compile();

        /**
         * @brief Print an end-of-simulation summary to the log.
         *
         * @param num_nodes  Total lattice nodes (active).
         * @param steps      Total time steps executed.
         */
        void report(core::Index num_nodes, core::Index steps) const;
        
        Config config_;
        std::string output_dir_;
        std::shared_ptr<SimulationAssembly> assembly_;
        core::Timer timer_;
    };

} // namespace opencal
