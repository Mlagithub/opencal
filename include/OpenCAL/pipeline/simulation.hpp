#pragma once
// ============================================================================
//  simulation.hpp — unified LBM simulation API (de-templated)
// ============================================================================
//
//  Usage:
//    auto sim = Simulation::from_yaml(params.view(), "cavity");
//    sim.run();
//

#include <OpenCAL/backend/cpu_omp.hpp>
#include <OpenCAL/backend/cpu_serial.hpp>
#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/core/config_utils.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/observers/observer_config.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/model_registry.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/field_storage.hpp>
#include <OpenCAL/domain/macro_field_view.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/force_field.hpp>
#include <OpenCAL/domain/index_lists.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/observers/observer_output.hpp>
#include <OpenCAL/physics/IPhysicsModel.hpp>
#include <OpenCAL/pipeline/convergence_monitor.hpp>
#include <OpenCAL/pipeline/grid_spec.hpp>
#include <OpenCAL/pipeline/material_spec.hpp>
#include <OpenCAL/pipeline/driver.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/pipeline/simulation_timer.hpp>
#include <OpenCAL/pipeline/sweeps.hpp>
#include <OpenCAL/preprocessing/grid_from_zones.hpp>
#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>

#include <configweave/config.h>

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace opencal
{

    // ============================================================================
    //  1. ParamValue + param_get — keeps existing definitions (compat w/ distribution_spec.hpp)
    // ============================================================================

    // ParamValue and param_get now live in core/config_utils.hpp
    using core::ParamValue;

    // ============================================================================
    //  2. Component specs — one type per pipeline component
    // ============================================================================

    /// One observer declaration, parsed from `Execution.Observers`.
    struct ObserverSpec
    {
        std::string type;
        cfg::View config{nullptr};
        ObserverSpec() = default;
        ObserverSpec(std::string t, cfg::View c = cfg::View{nullptr})
            : type(std::move(t)), config(c) {}
    };

    /// One boundary declaration, parsed from `Zones[].boundary` / specs.
    struct BoundarySpec
    {
        std::string type;
        cfg::View config{nullptr};
        BoundarySpec() = default;
        BoundarySpec(std::string t, cfg::View c = cfg::View{nullptr})
            : type(std::move(t)), config(c) {}
    };

    // ============================================================================
    //  3. Convergence config types (variant — no string-typed union)
    // ============================================================================

    struct AbsoluteConvergence
    {
        core::real_t tolerance = 1e-6;
    };

    struct TrendConvergence
    {
        core::real_t factor = 0.1;
        core::Index warmup = 200;
    };

    struct StatisticsConvergence
    {
        core::Index window_size = 20;
        core::real_t tolerance = 1e-5;
    };

    struct ConvergenceSpec
    {
        core::Index interval = 100;
        std::variant<
            std::monostate,
            AbsoluteConvergence,
            TrendConvergence,
            StatisticsConvergence>
            config;
    };

    enum class Backend : int
    {
        CpuSerial,
        CpuOmp,
        Cuda
    };

    // ============================================================================
    //  4. ExecutionSpec
    // ============================================================================

    struct ExecutionSpec
    {
        int64_t max_steps = 10000;
        int64_t log_interval = 100;
        Backend backend = Backend::CpuSerial;
        ConvergenceSpec convergence;
        std::vector<ObserverSpec> observers;
        /// MPI: perform a global Allreduce(BOR) on the stability error mask
        /// every N steps.  1 = every step (safest), higher values reduce
        /// the synchronisation overhead at the cost of delayed cross-rank
        /// divergence detection.
        int64_t stability_check_interval = 1;

        static ExecutionSpec from_view(cfg::View root_view);
    };

    // ============================================================================
    //  5. SimulationSpec — de-templated
    // ============================================================================

    struct InitialConditionSpec
    {
        std::string type = "ModelDefault";
        cfg::View params{nullptr};
        initialization::InitRegion region = initialization::InitRegion::All;
    };

    struct SimulationSpec
    {
        std::string name;
        GridSpec grid;
        ExecutionSpec execution;
        core::RepresentationKind representation = core::RepresentationKind::Pdf;
        std::string scheme = "Pull";
        std::vector<BoundarySpec> boundaries;
        std::vector<InitialConditionSpec> init_conditions;
    };

    // ============================================================================
    //  7. Simulation — de-templated unified API
    // ============================================================================

    class Simulation
    {
    public:
        static Simulation from_yaml(cfg::View root_view,
                                    const std::string &name,
                                    const std::string &output_dir = ".");

        SimulationSpec &spec() { return spec_; }
        const SimulationSpec &spec() const { return spec_; }
        const std::string &output_dir() const { return output_dir_; }

        void add_observer(ObserverSpec obs)
        {
            spec_.execution.observers.push_back(std::move(obs));
        }

        /// Compile once and publish the initial state.  Idempotent: calling
        /// run() afterwards reuses the same assembly.
        void initialize();

        /// Advance exactly one step.  Returns false when a stop condition
        /// fires (divergence / convergence) or the assembly is not ready.
        bool step();

        /// Advance until `target_step` committed steps have run, or a stop
        /// condition fires.  This is the library entry point for staged runs
        /// (checkpointing, in-process analysis, custom drivers).
        bool run_to(core::Index target_step);

        /// initialize() + advance until Execution.MaxSteps or a stop.
        void run();

        /// Compiled state.  Valid after initialize(); intended for read-only
        /// inspection (e.g. `visit_macro_field`).
        SimulationAssembly &assembly()
        {
            ASSERT_ENSURE(assembly_.has_value(), InvalidArgument, "Simulation",
                          "assembly() requires initialize()");
            return *assembly_;
        }
        const SimulationAssembly &assembly() const
        {
            ASSERT_ENSURE(assembly_.has_value(), InvalidArgument, "Simulation",
                          "assembly() requires initialize()");
            return *assembly_;
        }

    private:
        Simulation() = default; // private — only from_yaml constructs
        void compile();
        SimulationSpec spec_;
        std::string output_dir_;
        std::optional<cfg::View> root_view_;
        std::unique_ptr<IPhysicsModel> model_;
        std::optional<SimulationAssembly> assembly_;
        core::Index step_ = 0;

        // Material scratch (populated in from_yaml, consumed in compile)
        std::vector<int16_t> _material_ids_;
        MaterialTable _material_table_;
    };

} // namespace opencal
