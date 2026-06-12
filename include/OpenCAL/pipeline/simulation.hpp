#pragma once
// ============================================================================
//  simulation.hpp — unified LBM simulation API (de-templated)
// ============================================================================
//
//  Usage:
//    auto sim = Simulation::from_yaml(params.view(), "cavity");
//    sim.run();
//
//  Lattice type is determined by YAML (Physics.Lattice) or inferred from
//  zone geometry.  No C++ template parameter needed.

#include <OpenCAL/backend/cpu_omp.hpp>
#include <OpenCAL/backend/cpu_serial.hpp>
#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/component_factory.hpp>
#include <OpenCAL/core/config_utils.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/core/interfaces/ObserverConfig.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/model_registry.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/field_storage.hpp>
#include <OpenCAL/domain/field_view.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/force_field.hpp>
#include <OpenCAL/domain/index_lists.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/observers/observer_output.hpp>
#include <OpenCAL/observers/performance_observer.hpp>
#include <OpenCAL/physics/IPhysicsModel.hpp>
#include <OpenCAL/pipeline/convergence_monitor.hpp>
#include <OpenCAL/pipeline/distribution_spec.hpp>
#include <OpenCAL/pipeline/grid_spec.hpp>
#include <OpenCAL/pipeline/interaction_registry.hpp>
#include <OpenCAL/pipeline/material_spec.hpp>
#include <OpenCAL/pipeline/physics_spec.hpp>
#include <OpenCAL/pipeline/scheduler.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/pipeline/simulation_timer.hpp>
#include <OpenCAL/pipeline/sweeps.hpp>
#include <OpenCAL/preprocessing/grid_from_zones.hpp>
#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>
#include <OpenCAL/preprocessing/zone_flag_mapping.hpp>

#include <configweave/config.h>

#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace opencal {

// ============================================================================
//  1. ParamValue + param_get — keeps existing definitions (compat w/ distribution_spec.hpp)
// ============================================================================

// ParamValue and param_get now live in distribution_spec.hpp
using ParamValue = std::variant<int64_t, double, std::string, bool>;

// ============================================================================
//  2. ComponentSpec — keeps (used for boundaries, observers)
// ============================================================================

struct ComponentSpec {
    std::string type;
    std::map<std::string, ParamValue> params;
    ComponentSpec() = default;
    ComponentSpec(std::string t, std::map<std::string, ParamValue> p = {})
        : type(std::move(t)), params(std::move(p)) {}
};

// ============================================================================
//  3. Convergence config types (variant — no string-typed union)
// ============================================================================

struct AbsoluteConvergence {
    core::real_t tolerance = 1e-6;
    core::Index interval = 100;
};

struct TrendConvergence {
    core::real_t factor = 0.1;
    core::Index warmup = 200;
    core::Index interval = 100;
};

struct StatisticsConvergence {
    core::Index window_size = 20;
    core::real_t tolerance = 1e-5;
    core::Index interval = 100;
};

using ConvergenceConfig = std::variant<
    std::monostate,
    AbsoluteConvergence,
    TrendConvergence,
    StatisticsConvergence
>;

enum class Backend : int { CpuSerial, CpuOmp };

struct PerformanceConfig {
    core::Index interval = 100;
    std::string csv_path = "performance.csv";
};

// ============================================================================
//  4. ExecutionSpec
// ============================================================================

struct ExecutionSpec {
    int64_t max_steps = 10000;
    int64_t log_interval = 100;
    Backend backend = Backend::CpuSerial;
    ConvergenceConfig convergence = StatisticsConvergence{};
    std::optional<PerformanceConfig> performance;

    static ExecutionSpec from_view(cfg::View root_view);
};

// ============================================================================
//  5. SimulationSpec — de-templated
// ============================================================================

struct SimulationSpec {
    std::string name;
    GridSpec grid;
    PhysicsSpec physics;
    ExecutionSpec execution;
    std::vector<ComponentSpec> boundaries;
    std::vector<ComponentSpec> observers;
    ComponentSpec init{"Equilibrium", {}};

    using StepCallback = std::function<void(core::Index, domain::MacroView &,
                                             observers::ObserverOutput &)>;
    StepCallback step_callback;
};

// ============================================================================
//  6. add_zones_to_pipeline — keeps existing implementation
// ============================================================================

void add_zones_to_pipeline(preprocessing::PreprocessingPipeline &pp, cfg::View zones_view);

// ============================================================================
//  7. Simulation — de-templated unified API
// ============================================================================

class Simulation {
public:
    static Simulation from_yaml(cfg::View root_view,
                                 const std::string &name,
                                 const std::string &output_dir = ".");

    SimulationSpec& spec() { return spec_; }
    const SimulationSpec& spec() const { return spec_; }
    const std::string& output_dir() const { return output_dir_; }

    void add_observer(ComponentSpec obs) {
        spec_.observers.push_back(std::move(obs));
    }
    void on_step(SimulationSpec::StepCallback cb) {
        spec_.step_callback = std::move(cb);
    }

    void run();

private:
    Simulation() = default;  // private — only from_yaml constructs
    UntypedSimulationAssembly compile();
    SimulationSpec spec_;
    std::string output_dir_;
    std::optional<cfg::View> root_view_;
    std::unique_ptr<IPhysicsModel> model_;

    // Material scratch (populated in from_yaml, consumed in compile)
    std::vector<int16_t> _material_ids_;
    MaterialTable _material_table_;
};

// ============================================================================
//  8. from_yaml
// ============================================================================



// ============================================================================
//  9. compile — declaration-driven assembly
// ============================================================================



// ============================================================================
//  10. run — main time loop
// ============================================================================



// ============================================================================
//  11. ExecutionSpec::from_view
// ============================================================================



} // namespace opencal
