#pragma once
// ============================================================================
//  simulation.hpp --- unified LBM simulation API
// ============================================================================
//
//  Usage:
//    auto sim = Simulation<D2Q9>::from_yaml(params.view(), "cavity");
//    sim.run();
//
//  Internal layers (user never touches):
//    IPhysicsModel      --- physical model abstraction (physics/)
//    SimulationBuilder  --- field allocation, backend dispatch, scheduler
//    SimulationAssembly --- the compiled, runnable result
// ============================================================================

#include <OpenCAL/backend/cpu_omp.hpp>
#include <OpenCAL/backend/cpu_serial.hpp>
#include <OpenCAL/config/lbm_keys.hpp>
#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/component_factory.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/core/interfaces/ObserverConfig.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/field_storage.hpp>
#include <OpenCAL/domain/field_view.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/force_field.hpp>
#include <OpenCAL/domain/index_lists.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/observers/observer_output.hpp>
#include <OpenCAL/observers/performance_observer.hpp>
#include <OpenCAL/pipeline/convergence_monitor.hpp>
#include <OpenCAL/pipeline/statistics_convergence_monitor.hpp>
#include <OpenCAL/pipeline/grid_spec.hpp>
#include <OpenCAL/pipeline/material_spec.hpp>
#include <OpenCAL/pipeline/physics_spec.hpp>
#include <OpenCAL/pipeline/scheduler.hpp>
#include <OpenCAL/pipeline/simulation_timer.hpp>
#include <OpenCAL/pipeline/sweeps.hpp>
#include <OpenCAL/physics/IPhysicsModel.hpp>
#include <OpenCAL/preprocessing/grid_from_zones.hpp>
#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>
#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>
#include <OpenCAL/preprocessing/zone_flag_mapping.hpp>
#include <OpenCAL/core/config_utils.hpp>


#include <configweave/config.h>

#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace opencal {

// ============================================================================
//  1. Data structures --- SimulationSpec
// ============================================================================

using ParamValue = std::variant<int64_t, double, std::string, bool>;

template <typename T>
T param_get(const std::map<std::string, ParamValue> &params,
            const std::string &key, T fallback) {
  auto it = params.find(key);
  if (it == params.end())
    return fallback;
  const T *val = std::get_if<T>(&it->second);
  if (!val) {
    OPENCAL_WARN("param_get: type mismatch for key '", key, "'; using fallback");
    return fallback;
  }
  return *val;
}

struct ComponentSpec {
  std::string type;
  std::map<std::string, ParamValue> params;
  ComponentSpec() = default;
  ComponentSpec(std::string t, std::map<std::string, ParamValue> p = {})
      : type(std::move(t)), params(std::move(p)) {}

};

// ============================================================================
//  Convergence & Performance config types (used by ExecutionSpec)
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

/// Convergence strategy: disabled (monostate) or one of the three modes.
using ConvergenceConfig = std::variant<
    std::monostate,              // convergence disabled
    AbsoluteConvergence,
    TrendConvergence,
    StatisticsConvergence
>;

enum class Backend : int { CpuSerial, CpuOmp };

struct PerformanceConfig {
    core::Index interval = 100;
    std::string csv_path = "performance.csv";
};

struct ExecutionSpec {
  int64_t max_steps = 10000;
  int64_t log_interval = 100;
  Backend backend = Backend::CpuSerial;
  ConvergenceConfig convergence = StatisticsConvergence{};
  std::optional<PerformanceConfig> performance;

  static ExecutionSpec from_view(cfg::View root_view);
};

// ============================================================================
//  2. SimulationAssembly --- the compiled, runnable result
// ============================================================================

template <typename Lattice> struct SimulationAssembly {
  /// Distribution storage: owning FieldStorage + non-owning PdfView.
  /// distributions[0] is the primary (single-distribution) PDF.
  struct Distribution {
    std::shared_ptr<domain::FieldStorage> storage;
    domain::PdfView<Lattice> pdfs;
    Distribution(std::shared_ptr<domain::FieldStorage> s, domain::PdfView<Lattice> p)
        : storage(std::move(s)), pdfs(p) {}
  };
  std::vector<Distribution> distributions;

  std::shared_ptr<domain::FieldStorage> macro_storage;
  domain::MacroView macro;
  std::shared_ptr<domain::FieldStorage> force_storage;
  std::optional<domain::ForceView> force_field;
  std::shared_ptr<domain::FlagField> flag_field;
  std::shared_ptr<domain::IndexLists> index_lists;
  std::unique_ptr<pipeline::Scheduler> scheduler;
  std::shared_ptr<pipeline::ConvergenceMonitor> conv_monitor_;
  std::shared_ptr<pipeline::StatisticsConvergenceMonitor> stats_conv_monitor_;
  std::shared_ptr<core::IDynamics> dynamics;  // keeps sweep references alive
  // ── Material system ────────────────────────────────────────────────
  std::vector<int16_t> material_ids;           // per-node material index
  MaterialTable material_table;                // material properties
  // ── Multi-distribution & additional fields ─────────────────────────
  /// Additional scalar fields allocated by compile() based on model
  /// declarations (e.g. "temperature" → ScalarView).
  std::unordered_map<std::string, domain::ScalarView> additional_fields;
  /// Storage keep-alive for additional fields.
  std::vector<std::shared_ptr<domain::FieldStorage>> additional_field_storage;
  /// Additional distributions (index 1..N-1). distributions[0] is primary.
  std::vector<Distribution> additional_distributions;
  /// Dynamic type-erased holders for additional PdfViews.
  std::vector<std::shared_ptr<void>> additional_pdf_holders;
  /// Dynamics for additional distributions.
  std::vector<std::shared_ptr<core::IDynamics>> additional_dynamics;
  pipeline::SimulationTimer timer;

  /// Convenience accessors for primary (index 0) distribution.
  domain::PdfView<Lattice>& primary_pdf() { return distributions.at(0).pdfs; }
  const domain::PdfView<Lattice>& primary_pdf() const { return distributions.at(0).pdfs; }
  std::shared_ptr<domain::FieldStorage> primary_storage() { return distributions.at(0).storage; }

  bool has_converged() const {
    return (conv_monitor_ && conv_monitor_->has_converged()) ||
           (stats_conv_monitor_ && stats_conv_monitor_->has_converged());
  }
  bool has_diverged() const {
    return conv_monitor_ && conv_monitor_->has_diverged();
  }
  core::real_t residual() const {
    return conv_monitor_ ? conv_monitor_->residual() : core::real_t(-1.0);
  }
  core::real_t stats_relative_std() const {
    return stats_conv_monitor_ ? stats_conv_monitor_->relative_std() : core::real_t(-1.0);
  }
};

template <typename Lattice> class Simulation; // forward

template <typename Lattice> struct SimulationSpec {
  std::string name;
  GridSpec grid;
  PhysicsSpec physics;
  ExecutionSpec execution;
  std::vector<ComponentSpec> dynamics;
  std::vector<ComponentSpec> boundaries;
  std::vector<ComponentSpec> observers;
  ComponentSpec init{"Equilibrium", {}};

  using StepCallback = std::function<void(core::Index, domain::MacroView &,
                                          observers::ObserverOutput &)>;
  StepCallback step_callback;
};

// ============================================================================
//  3. SimulationBuilder --- internal assembly engine
// ============================================================================

template <typename Lattice> class SimulationBuilder {
public:
  explicit SimulationBuilder(core::Index Nx, core::Index Ny, core::Index Nz = 1)
      : Nx_(Nx), Ny_(Ny), Nz_(Nz), num_nodes_(Nx * Ny * Nz),
        macro_storage_(std::make_shared<domain::FieldStorage>(num_nodes_, 4)),
        macro_(macro_storage_->component(0), macro_storage_->component(1),
               macro_storage_->component(2), macro_storage_->component(3),
               num_nodes_, Nx_, Ny_, Nz_, per_x_, per_y_, per_z_) {
    // Primary distribution (N=1 for all current examples)
    auto primary_storage =
        std::make_shared<domain::FieldStorage>(num_nodes_, 2 * Lattice::Q);
    distributions_.emplace_back(primary_storage,
        domain::PdfView<Lattice>(primary_storage->data(), num_nodes_,
                                 Nx_, Ny_, Nz_, per_x_, per_y_, per_z_));
    index_lists_ = std::make_shared<domain::IndexLists>();
    scheduler_ = std::make_unique<pipeline::Scheduler>();
  }

  SimulationBuilder &periodic(bool x, bool y, bool z = false) {
    per_x_ = x;
    per_y_ = y;
    per_z_ = z;
    rebuild_views();
    return *this;
  }
  SimulationBuilder &flag_field(std::shared_ptr<domain::FlagField> ff) {
    flag_field_ = std::move(ff);
    return *this;
  }
  SimulationBuilder &index_lists(std::shared_ptr<domain::IndexLists> il) {
    index_lists_ = std::move(il);
    return *this;
  }
  SimulationBuilder &enable_force_field() {
    if (!force_storage_) {
      force_storage_ = std::make_shared<domain::FieldStorage>(num_nodes_, 3);
      force_field_.emplace(*force_storage_, Nx_, Ny_, Nz_, per_x_, per_y_,
                           per_z_);
      scheduler_->set_force_field(force_field_.value());
    }
    return *this;
  }

  domain::PdfView<Lattice> pdfs() const { return distributions_.at(0).pdfs; }
  domain::MacroView macro() const { return macro_; }
  domain::ForceView force() const { return force_field_.value(); }

  SimulationBuilder &converge_when_residual_below(core::real_t tol,
                                                  core::Index interval = 100,
                                                  core::Index warmup = 200) {
    conv_monitor_ = std::make_shared<pipeline::ConvergenceMonitor>(
        macro_, dim_, interval, tol);
    conv_monitor_->set_warmup_steps(warmup);
    periodic_observers_.push_back({conv_monitor_, interval});
    return *this;
  }
  SimulationBuilder &converge_when_trend_decays(core::real_t factor = 0.1,
                                                core::Index warmup = 200,
                                                core::Index interval = 100) {
    conv_monitor_ = std::make_shared<pipeline::ConvergenceMonitor>(
        macro_, dim_, interval, 1e-6);
    conv_monitor_->enable_trend_mode(factor, 3, warmup);
    periodic_observers_.push_back({conv_monitor_, interval});
    return *this;
  }
  SimulationBuilder &enable_residual_csv(const std::string& path) {
    if (conv_monitor_) conv_monitor_->set_csv_output(path);
    // Stats monitor CSV is set in build() after creation
    stats_csv_path_ = path;
    return *this;
  }
  SimulationBuilder &converge_when_statistics_stationary(
      core::Index window_size = 10,
      core::real_t tolerance = 1e-5,
      core::Index interval = 100) {
    // Created in build() once fluid_nodes are available
    stats_window_size_ = window_size;
    stats_tolerance_ = tolerance;
    stats_interval_ = interval;
    stats_needs_build_ = true;
    return *this;
  }
  SimulationAssembly<Lattice> build() {
    OPENCAL_INFO("SimulationBuilder: Lattice D", Lattice::D, "Q", Lattice::Q,
                 "  nodes=", static_cast<long long>(num_nodes_));
    if (Nx_ > 0 && Ny_ > 0)
      index_lists_->template build_inner_outer_lattice<Lattice>(Nx_, Ny_, Nz_);

    // Convergence monitor (if enabled via converge_when_*)
    for (auto &[obs, iv] : periodic_observers_)
      scheduler_->add_periodic_observer(std::move(obs), iv);

    // Statistics convergence monitor (if enabled via converge_when_statistics_stationary)
    std::shared_ptr<pipeline::StatisticsConvergenceMonitor> stats_mon;
    if (stats_needs_build_) {
      auto fluid_span = index_lists_->fluid();
      stats_mon = std::make_shared<pipeline::StatisticsConvergenceMonitor>(
          macro_, std::span<const core::Index>(fluid_span.data(), fluid_span.size()),
          stats_interval_, stats_window_size_, stats_tolerance_);
      if (!stats_csv_path_.empty())
        stats_mon->enable_csv_output(stats_csv_path_);
      scheduler_->add_periodic_observer(stats_mon, stats_interval_);
    }

    return SimulationAssembly<Lattice>{
        std::move(distributions_),
        std::move(macro_storage_),
        macro_,
        std::move(force_storage_),
        force_field_,
        std::move(flag_field_),
        std::move(index_lists_),
        std::move(scheduler_),
        std::move(conv_monitor_),
        std::move(stats_mon),
        nullptr,  // dynamics — wired by compile()
        {}
    };
  }

private:
  core::Index Nx_, Ny_, Nz_, num_nodes_;
  bool per_x_ = false, per_y_ = false, per_z_ = false;
  int dim_ = Lattice::D;

  // Statistics convergence monitor parameters
  bool stats_needs_build_ = false;
  core::Index stats_window_size_ = 10;
  core::real_t stats_tolerance_ = 1e-5;
  core::Index stats_interval_ = 100;
  std::string stats_csv_path_;

  void rebuild_views() {
    for (auto& d : distributions_)
      d.pdfs = domain::PdfView<Lattice>(*d.storage, Nx_, Ny_, Nz_, per_x_,
                                        per_y_, per_z_);
    macro_ = domain::MacroView(*macro_storage_, Nx_, Ny_, Nz_, per_x_, per_y_,
                               per_z_);
    if (force_field_)
      force_field_.emplace(*force_storage_, Nx_, Ny_, Nz_, per_x_, per_y_,
                           per_z_);
  }

  std::vector<SimulationAssembly<Lattice>::Distribution> distributions_;
  std::shared_ptr<domain::FieldStorage> macro_storage_, force_storage_;
  domain::MacroView macro_;
  std::optional<domain::ForceView> force_field_;
  std::shared_ptr<domain::FlagField> flag_field_;
  std::shared_ptr<domain::IndexLists> index_lists_;
  std::unique_ptr<pipeline::Scheduler> scheduler_;
  std::shared_ptr<pipeline::ConvergenceMonitor> conv_monitor_;
  struct PerObs {
    std::shared_ptr<core::IObserver> observer;
    core::Index interval;
  };
  std::vector<PerObs> periodic_observers_;
};

// ============================================================================
//  4. Free functions --- config → assembly helpers
// ============================================================================

inline void add_zones_to_pipeline(preprocessing::PreprocessingPipeline &pp,
                                  cfg::View zones_view) {
  auto arr = zones_view.array_view();
  if (!arr)
    return;
  for (size_t i = 0; i < arr->size(); ++i) {
    auto zv = zones_view.at(i);
    if (!zv)
      continue;
    std::string name, bk;
    name = core::get_val_or<std::string>(zv.value(), "name", name);
    bk = core::get_val_or<std::string>(zv.value(), "boundary", bk);
    core::NodeFlag flag = preprocessing::map_boundary_kind_to_flag(bk);
    if (flag == core::NodeFlag::FLUID && !bk.empty()) {
      OPENCAL_WARN("add_zones_to_pipeline: unknown boundary kind '", bk,
                   "' for zone '", name, "' --- treating as FLUID");
    }

    core::Vector<float, 3> vel = core::get_vec_or<float, 3>(zv.value(), "velocity");
    core::real_t density = core::get_val_or<core::real_t>(zv.value(), "density", 1.0);
    double temperature = core::get_val_or<double>(zv.value(), "temperature", 0.0);
    int wall_dir = core::get_val_or<int>(zv.value(), "wall_dir", 1);
    int wall_axis = core::get_val_or<int>(zv.value(), "wall_axis", 0);
    std::string material_name = core::get_val_or<std::string>(zv.value(), "material", std::string{});

    auto geom = zv->subobj("geometry");
    if (!geom)
      continue;
    auto gt = core::get_opt<std::string>(geom.value(), "type");
    if (!gt)
      continue;
    std::shared_ptr<preprocessing::IGeometryIndicator> ind;
    if (*gt == "Box") {
      if (!geom->lookup("min") || !geom->lookup("max"))
        continue;
      ind = std::make_shared<preprocessing::BoxIndicator>(
          core::get_vec_or<float, 3>(geom.value(), "min"),
          core::get_vec_or<float, 3>(geom.value(), "max"));
    } else if (*gt == "Plane") {
      if (!geom->lookup("origin") || !geom->lookup("normal"))
        continue;
      ind = std::make_shared<preprocessing::PlaneIndicator>(
          core::get_vec_or<float, 3>(geom.value(), "origin"),
          core::get_vec_or<float, 3>(geom.value(), "normal"));
    } else if (*gt == "Cylinder") {
      auto c = core::get_vec_or<float, 3>(geom.value(), "center");
      float r = core::get_val_or<float>(geom.value(), "radius", 0.0f);
      int ax = 2;
      std::string s_ax = core::get_val_or<std::string>(geom.value(), "axis", "z");
      if (s_ax == "x") ax = 0;
      else if (s_ax == "y") ax = 1;
      float h = core::get_val_or<float>(geom.value(), "height", 0.0f);
      ind = std::make_shared<preprocessing::CylinderIndicator>(c, r, ax, h);
    } else if (*gt == "Sphere") {
      auto c = core::get_vec_or<float, 3>(geom.value(), "center");
      float r = core::get_val_or<float>(geom.value(), "radius", 0.0f);
      ind = std::make_shared<preprocessing::SphereIndicator>(c, r);
    }
    if (ind)
      pp.add_zone(name, std::move(ind), flag, bk, vel, density, wall_dir, wall_axis, temperature, material_name);
  }
}

// ============================================================================
//  6. Simulation<Lattice> --- unified public API
// ============================================================================

template <typename Lattice> class Simulation {
public:
  /// Create a Simulation from a YAML config using a model built from
  /// ComponentFactory<IPhysicsModel>.  The Physics.Model key selects the
  /// concrete implementation.
  static Simulation from_yaml(cfg::View root_view,
                              const std::string &name,
                              const std::string &output_dir = ".") {
    // 1. Determine model name (trim whitespace from YAML value)
    std::string model_name = core::get_val_or<std::string>(root_view, "Physics.Model", "IsothermalFlow");

    // 2. Create model via ComponentFactory
    auto phys_view = root_view.subobj("Physics");
    auto model = core::ComponentFactory<IPhysicsModel<Lattice>, cfg::View>
        ::instance().create(model_name,
                            phys_view ? *phys_view : root_view);
    if (!model) {
      OPENCAL_ERROR("Unknown physics model '", model_name, "'");
    }
    ASSERT_ENSURE(model != nullptr, ConfigValidationFailed, "Physics.Model",
                   "Unknown model: " + model_name);

    OPENCAL_INFO("Physics model: ", model->name());

    // 3. Grid computation — Resolution driven
    Simulation sim;
    sim.spec_.name = name;
    sim.output_dir_ = output_dir;
    sim.root_view_ = root_view;

    // Resolution: cells across characteristic length (required)
    int64_t resolution = core::get_val_or<int64_t>(root_view, "Domain.Resolution", 0);
    ASSERT_ENSURE(resolution >= 2, ConfigValidationFailed, "Domain.Resolution",
                   "Domain.Resolution must be >= 2");

    // Determine L0 (characteristic physical length):
    //   1. User-specified Physics.L0 (highest priority)
    //   2. Auto-detected from Cylinder/Sphere zone (2 × radius)
    //   3. Heuristic: max non-periodic domain dimension from zone AABB
    //   4. All periodic → error
    double L0_phys = 0.0;
    bool has_L0 = false;

    // Priority 1: user-specified L0
    if (phys_view) {
        auto L0_opt = core::get_opt<double>(phys_view.value(), "L0");
        if (L0_opt && *L0_opt > 0) {
            L0_phys = *L0_opt;
            has_L0 = true;
            OPENCAL_INFO("L0 from user config: ", L0_phys, " m");
        }
    }

    // Priority 2: auto-detect from zone geometry
    auto zones_obj = root_view.subobj("Zones");
    if (!has_L0 && zones_obj) {
        auto detected = preprocessing::detect_L0_from_zones(*zones_obj);
        if (detected) {
            L0_phys = *detected;
            has_L0 = true;
        }
    }

    // Compute grid from zones
    if (zones_obj) {
        auto zones_arr = zones_obj->array_view();
        if (zones_arr && zones_arr->size() > 0) {
            // Priority 3: domain-extent heuristic (need AABB first)
            if (!has_L0) {
                // Compute a temporary AABB to get domain extent
                core::Vector<float, 3> vmin{1e30f, 1e30f, 1e30f};
                core::Vector<float, 3> vmax{-1e30f, -1e30f, -1e30f};
                for (size_t i = 0; i < zones_arr->size(); ++i) {
                    auto zv = zones_obj->at(i);
                    if (!zv) continue;
                    auto geom = zv->subobj("geometry");
                    if (!geom) continue;
                    auto gt = core::get_opt<std::string>(geom.value(), "type");
                    if (!gt || *gt == "Plane") continue;
                    if (*gt == "Box") {
                        if (!geom->lookup("min") || !geom->lookup("max")) continue;
                        auto lo = core::get_vec_or<float, 3>(geom.value(), "min");
                        auto hi = core::get_vec_or<float, 3>(geom.value(), "max");
                        for (int j = 0; j < 3; ++j) {
                            vmin[j] = std::min(vmin[j], lo[j]);
                            vmax[j] = std::max(vmax[j], hi[j]);
                        }
                    } else if (*gt == "Cylinder") {
                        auto c = core::get_vec_or<float, 3>(geom.value(), "center");
                        float r = core::get_val_or<float>(geom.value(), "radius", 0.0f);
                        float h = core::get_val_or<float>(geom.value(), "height", 0.0f);
                        std::string s_ax = core::get_val_or<std::string>(geom.value(), "axis", "z");
                        float hh = h * 0.5f;
                        core::Vector<float, 3> ext{r, r, r};
                        if (s_ax == "x") ext[0] = hh;
                        else if (s_ax == "y") ext[1] = hh;
                        else ext[2] = hh;
                        for (int j = 0; j < 3; ++j) {
                            vmin[j] = std::min(vmin[j], c[j] - ext[j]);
                            vmax[j] = std::max(vmax[j], c[j] + ext[j]);
                        }
                    } else if (*gt == "Sphere") {
                        auto c = core::get_vec_or<float, 3>(geom.value(), "center");
                        float r = core::get_val_or<float>(geom.value(), "radius", 0.0f);
                        for (int j = 0; j < 3; ++j) {
                            vmin[j] = std::min(vmin[j], c[j] - r);
                            vmax[j] = std::max(vmax[j], c[j] + r);
                        }
                    }
                }
                // Use max domain extent as fallback L0
                if (vmin[0] < 1e29f) {
                    double extent_x = static_cast<double>(vmax[0] - vmin[0]);
                    double extent_y = static_cast<double>(vmax[1] - vmin[1]);
                    double extent_z = static_cast<double>(vmax[2] - vmin[2]);
                    L0_phys = extent_x;
                    if (extent_y > L0_phys) L0_phys = extent_y;
                    if (extent_z > L0_phys) L0_phys = extent_z;
                    has_L0 = true;
                    OPENCAL_INFO("L0 from domain extent: ", L0_phys, " m (max of x=", extent_x,
                                 " y=", extent_y, " z=", extent_z, ")");
                }
            }
            ASSERT_ENSURE(has_L0, ConfigValidationFailed, "Physics.L0",
                "IsothermalFlow: all dimensions are periodic or no zones found — "
                "specify Physics.L0 (characteristic length in meters)");

            sim.spec_.grid = preprocessing::compute_grid(*zones_obj, resolution, L0_phys);
        }
    }

    // Periodicity
    if (auto periodic = root_view.lookup("Domain.Periodic")) {
      if (auto per_arr = periodic->array_view()) {
        for (size_t i = 0; i < per_arr->size(); ++i) {
          if (auto n = periodic->at(i)) {
            auto ax = core::get_val_or<std::string>(n.value(), "");
            if (ax == "x" || ax == "X") sim.spec_.grid.per_x = true;
            if (ax == "y" || ax == "Y") sim.spec_.grid.per_y = true;
            if (ax == "z" || ax == "Z") sim.spec_.grid.per_z = true;
          }
        }
      }
    }

    // 4. Derive physics from model
    // Pass auto-detected L0 to model (if user didn't set it explicitly)
    if (L0_phys > 0) model->set_L0(L0_phys);
    sim.spec_.physics = model->derive_physics(sim.spec_.grid);
    sim.spec_.physics.validate();

    // 5. Populate dynamics from model's collision_type(0)
    sim.spec_.dynamics.push_back({model->collision_type(0), {}});

    // 6. Execution spec
    sim.spec_.execution = ExecutionSpec::from_view(root_view);

    // 6.5 Parse InitialCondition
    if (auto init_view = root_view.lookup("InitialCondition")) {
        sim.spec_.init.type = core::get_val_or<std::string>(init_view.value(), "type", "Equilibrium");
        auto obj_res = init_view.value().object_view();
        if (obj_res && *obj_res) {
            for (const auto& [k, v] : (*obj_res)->props) {
                if (k == "type") continue;
                if (std::holds_alternative<int64_t>(v)) {
                    sim.spec_.init.params[k] = std::get<int64_t>(v);
                } else if (std::holds_alternative<double>(v)) {
                    sim.spec_.init.params[k] = std::get<double>(v);
                } else if (std::holds_alternative<std::string>(v)) {
                    sim.spec_.init.params[k] = std::get<std::string>(v);
                } else if (std::holds_alternative<bool>(v)) {
                    sim.spec_.init.params[k] = std::get<bool>(v);
                } else {
                    OPENCAL_WARN("InitialCondition: unknown type for parameter '", k, "'; skipping");
                }
            }
        }
    }

    // 7. Keep model alive (init_fields in compile() needs it)
    sim.model_ = std::move(model);
    return sim;
  }

  // ── Accessors ──────────────────────────────────────────────────────
  SimulationSpec<Lattice> &spec() { return spec_; }
  const SimulationSpec<Lattice> &spec() const { return spec_; }
  const std::string &output_dir() const { return output_dir_; }

  // ── Convenience ────────────────────────────────────────────────────
  void add_observer(ComponentSpec obs) {
    spec_.observers.push_back(std::move(obs));
  }
  void on_step(typename SimulationSpec<Lattice>::StepCallback cb) {
    spec_.step_callback = std::move(cb);
  }
  // ── Compile ────────────────────────────────────────────────────────
  SimulationAssembly<Lattice> compile() {
    auto &s = spec_;
    core::Index Nx = s.grid.Nx, Ny = s.grid.Ny, Nz = s.grid.Nz;
    OPENCAL_INFO("Compiling '", s.name, "': ", static_cast<long long>(Nx), "x",
                 static_cast<long long>(Ny), "x", static_cast<long long>(Nz));

    preprocessing::PreprocessingPipeline pp;
    pp.set_domain(Nx, Ny, Nz, s.grid.domain_min, s.grid.dx);
    if (auto zv = root_view_.subobj("Zones"))
        add_zones_to_pipeline(pp, *zv);
    auto prep = pp.execute();
    OPENCAL_INFO(
        "Preprocessing: fluid=",
        static_cast<long long>(prep.index_lists.fluid().size()), " solid=",
        static_cast<long long>(prep.index_lists.solid_bounce_back().size()));

    SimulationBuilder<Lattice> builder(Nx, Ny, Nz);
    builder.periodic(s.grid.per_x, s.grid.per_y, s.grid.per_z)
        .flag_field(std::make_shared<domain::FlagField>(prep.flag_field))
        .index_lists(std::make_shared<domain::IndexLists>(prep.index_lists));

    // Material system: per-node zone→material mapping
    {
        MaterialTable mat_table;
        std::unordered_map<std::string, int> name_to_id;

        // Index 0: default material for unassigned nodes
        mat_table.push_back({"default"});
        name_to_id[""] = 0;

        // ── Parse YAML Materials section (if present) ──────────────────
        if (auto mat_section = root_view_.subobj("Materials")) {
            auto obj_res = mat_section->object_view();
            if (obj_res && *obj_res) {
                const auto& mat_obj = **obj_res;
                for (const auto& [mat_name, mat_val] : mat_obj.props) {
                    if (mat_name.empty() || name_to_id.count(mat_name)) continue;

                    // Each material value is an Object with typed sub-keys
                    auto mat_obj_ptr = std::get_if<std::shared_ptr<const cfg::Object>>(&mat_val);
                    if (!mat_obj_ptr || !*mat_obj_ptr) continue;
                    const auto& props = (*mat_obj_ptr)->props;

                    Material m;
                    m.name = mat_name;

                    auto read_num = [&](const char* key) -> std::optional<core::real_t> {
                        auto it = props.find(key);
                        if (it == props.end()) return std::nullopt;
                        if (auto pd = std::get_if<double>(&it->second))
                            return static_cast<core::real_t>(*pd);
                        if (auto pi = std::get_if<int64_t>(&it->second))
                            return static_cast<core::real_t>(*pi);
                        return std::nullopt;
                    };

                    m.temperature = read_num("temperature");
                    m.viscosity   = read_num("viscosity");
                    m.density     = read_num("density");
                    m.thermal_diffusivity = read_num("thermal_diffusivity");

                    int id = static_cast<int>(mat_table.size());
                    name_to_id[mat_name] = id;
                    mat_table.push_back(std::move(m));
                    OPENCAL_INFO("Material: '", mat_name, "' registered");
                }
            }
        }

        // ── Zone-level properties merge into material table ────────────
        for (const auto& zd : prep.zones) {
            std::string mat_key = zd.material_name.empty() ? zd.name : zd.material_name;
            int id = -1;
            auto it = name_to_id.find(mat_key);
            if (it != name_to_id.end()) {
                id = it->second;
            } else {
                id = static_cast<int>(mat_table.size());
                name_to_id[mat_key] = id;
                mat_table.push_back({mat_key});
            }
            // Zone-level overrides
            if (zd.temperature != 0.0)
                mat_table[id].temperature = zd.temperature;
            if (zd.density != 1.0)
                mat_table[id].density = zd.density;
        }

        // ── Remap material_ids: zone index → material table index ──────
        auto mat_ids = prep.material_ids;
        for (auto& mid : mat_ids) {
            if (mid >= 0 && static_cast<size_t>(mid) < prep.zones.size()) {
                const auto& zd = prep.zones[mid];
                std::string mat_key = zd.material_name.empty() ? zd.name : zd.material_name;
                auto it = name_to_id.find(mat_key);
                mid = static_cast<int16_t>(it != name_to_id.end() ? it->second : 0);
            } else {
                mid = 0;
            }
        }
        _material_ids_ = std::move(mat_ids);
        _material_table_ = std::move(mat_table);
    }
    if (s.physics.need_force_field)
      builder.enable_force_field();

    // ── Convergence configuration ──────────────────────────────────────
    std::visit([&](auto& config) {
        using T = std::decay_t<decltype(config)>;
        if constexpr (std::is_same_v<T, std::monostate>) {
            // convergence disabled
        } else if constexpr (std::is_same_v<T, AbsoluteConvergence>) {
            builder.converge_when_residual_below(
                config.tolerance,
                static_cast<core::Index>(config.interval),
                200);
            builder.enable_residual_csv(output_dir_ + "/" + s.name + "_residual.csv");
        } else if constexpr (std::is_same_v<T, TrendConvergence>) {
            builder.converge_when_trend_decays(
                config.factor,
                static_cast<core::Index>(config.warmup),
                static_cast<core::Index>(config.interval));
            builder.enable_residual_csv(output_dir_ + "/" + s.name + "_residual.csv");
        } else if constexpr (std::is_same_v<T, StatisticsConvergence>) {
            builder.converge_when_statistics_stationary(
                static_cast<core::Index>(config.window_size),
                config.tolerance,
                static_cast<core::Index>(config.interval));
            builder.enable_residual_csv(output_dir_ + "/" + s.name + "_residual.csv");
        }
    }, s.execution.convergence);
    // Step 1: build assembly first — fields, index lists, scheduler allocated
    auto sim = builder.build();

    // Attach material system to assembly
    sim.material_ids = std::move(_material_ids_);
    sim.material_table = std::move(_material_table_);

    // Step 2: wire components using assembly views (which outlive compile())
    auto& pdfs = sim.primary_pdf();
    auto& macro = sim.macro;
    auto& flag_field = *sim.flag_field;
    auto& idx_lists = *sim.index_lists;

    // Dynamics — via ComponentFactory
    if (s.dynamics.empty()) {
      OPENCAL_ERROR("No dynamics specified in SimulationSpec");
    }
    ASSERT_ENSURE(!s.dynamics.empty(), ConfigValidationFailed, "Dynamics", "No dynamics specified");
    auto dyn_ptr = core::ComponentFactory<core::IDynamics,
        domain::PdfView<Lattice>&, domain::MacroView&, core::real_t
    >::instance().create(s.dynamics[0].type, pdfs, macro, s.physics.omega());
    if (!dyn_ptr) {
      OPENCAL_ERROR("Unknown dynamics type '", s.dynamics[0].type, "'");
    }
    ASSERT_ENSURE(dyn_ptr != nullptr, InvalidArgument, s.dynamics[0].type, "Unknown dynamics type");
    auto dyn = std::shared_ptr<core::IDynamics>(std::move(dyn_ptr));
    OPENCAL_INFO("Dynamics: ", s.dynamics[0].type);
    sim.dynamics = dyn;  // keep alive

    // Wire per-node force field (for Boussinesq buoyancy, etc.)
    if (s.physics.need_force_field && sim.force_field) {
      sim.dynamics->set_force_field(&sim.force_field.value());
    }

    // ── Diagnostic Dashboard ──────────────────────────────────────────
    {
        core::Index total_nodes = s.grid.num_nodes();
        constexpr double bytes_per_node =
            2.0 * Lattice::Q * sizeof(core::real_t)  // PDF (2 buffers)
            + 4.0 * sizeof(core::real_t)              // macro (rho, ux, uy, uz)
            + 1.0                                       // flag (uint8_t)
            + 16.0;                                     // indexing overhead
        double est_mem_mb = static_cast<double>(total_nodes) * bytes_per_node / (1024.0 * 1024.0);

        OPENCAL_INFO("── Diagnostic Dashboard ──");
        OPENCAL_INFO("  Grid: ", static_cast<long long>(s.grid.Nx), " × ",
                     static_cast<long long>(s.grid.Ny), " × ",
                     static_cast<long long>(s.grid.Nz),
                     "  nodes=", static_cast<long long>(total_nodes));
        OPENCAL_INFO("  Dx = ", s.grid.dx[0]);
        if (s.physics.L_lb.has_value()) {
            OPENCAL_INFO("  L_lb = ", *s.physics.L_lb,
                         "  Re = ", *s.physics.Re,
                         "  u_lbm = ", *s.physics.u_lbm);
            core::real_t nu_lb = (s.physics.tau - core::real_t(0.5)) / core::real_t(3.0);
            OPENCAL_INFO("  nu_lb = ", nu_lb,
                         "  tau = ", s.physics.tau,
                         "  omega = ", s.physics.omega());
        } else {
            OPENCAL_INFO("  tau = ", s.physics.tau,
                         "  omega = ", s.physics.omega(),
                         "  (Nu direct)");
        }
        OPENCAL_INFO("  Estimated memory: ~", static_cast<long long>(est_mem_mb), " MB");
        OPENCAL_INFO("──────────────────────────────");
    }

    // Inject global body force
    if (s.physics.body_force) {
        sim.dynamics->set_body_force(*s.physics.body_force);
    }

    // Collision sweeps (backend dispatch, same logic as builder::build())
    auto make_sweep = [&](auto& d, auto span) -> std::shared_ptr<core::ISweep> {
      if (s.execution.backend == Backend::CpuOmp)
        return std::make_shared<pipeline::BackendDynamicsSweep<backend::CpuOmp>>(d, span);
      return std::make_shared<pipeline::BackendDynamicsSweep<backend::CpuSerial>>(d, span);
    };
    auto inner = idx_lists.inner_nodes();
    if (!inner.empty()) sim.scheduler->add_inner_collision(make_sweep(*dyn, inner));
    auto outer = idx_lists.outer_nodes();
    if (!outer.empty()) sim.scheduler->add_outer_collision(make_sweep(*dyn, outer));
    if (dyn->needs_pre_collision_hook()) {
      auto fluid = idx_lists.fluid();
      if (!fluid.empty()) sim.scheduler->add_pre_collision_sweep(
          std::make_shared<pipeline::PreCollisionSweep>(*dyn, fluid));
    }
    if (dyn->needs_post_collision_hook()) {
      auto fluid = idx_lists.fluid();
      if (!fluid.empty()) sim.scheduler->add_post_collision_sweep(
          std::make_shared<pipeline::PostCollisionSweep>(*dyn, fluid));
    }

    // Boundaries — via ComponentFactory
    for (const auto &zd : prep.zones) {
      auto indices = idx_lists.get_nodes(zd.flag_type);
      if (indices.empty()) continue;
      auto vec = std::vector<core::Index>(indices.begin(), indices.end());
      auto bc = core::ComponentFactory<core::IBoundaryProcessor,
          domain::PdfView<Lattice>&, domain::MacroView&,
          const domain::FlagField&, std::span<const core::Index>,
          const preprocessing::ZoneDescriptor&,
          core::Index, core::Index, core::Index
      >::instance().create(zd.boundary_kind, pdfs, macro,
                           flag_field, std::span<const core::Index>(vec),
                           zd, s.grid.Nx, s.grid.Ny, s.grid.Nz);
      if (bc)
        sim.scheduler->add_boundary_sweep(
            std::make_shared<pipeline::BoundarySweep>(std::move(bc)));
    }

    // Observers — via ComponentFactory
    for (const auto &obs_spec : s.observers) {
      auto obs = core::ComponentFactory<core::IObserver,
          const core::ObserverConfig&
      >::instance().create(obs_spec.type, core::ObserverConfig{});
      if (obs)
        sim.scheduler->add_periodic_observer(
            std::shared_ptr<core::IObserver>(std::move(obs)),
            static_cast<core::Index>(
                param_get<int64_t>(obs_spec.params, "interval", int64_t(100))));
    }

    // Performance observer
    if (s.execution.performance) {
      auto& p = *s.execution.performance;
      sim.scheduler->perf_registry().set_active_nodes(s.grid.num_nodes());
      sim.scheduler->add_periodic_observer(
          std::make_shared<observers::PerformanceObserver>(
              sim.scheduler->perf_registry(), p.csv_path,
              s.grid.num_nodes(),
              static_cast<core::Index>(p.interval)),
          static_cast<core::Index>(p.interval));
    }

    // ── Allocate storage for additional distributions & scalar fields ──
    // compile() owns storage allocation based on model declarations.
    // Typed PdfViews, dynamics, and sweeps are created by the model's
    // init_fields() since they require compile-time lattice knowledge.
    for (int d = 1; d < model_->num_distributions(); ++d) {
        auto tag = model_->distribution_tag(d);
        core::Index Q = 0;
        switch (tag) {
            case LatticeTag::D2Q5: Q = 5; break;
            case LatticeTag::D3Q7: Q = 7; break;
            default: Q = static_cast<core::Index>(Lattice::Q); break;
        }
        sim.additional_field_storage.push_back(
            std::make_shared<domain::FieldStorage>(s.grid.num_nodes(), 2 * Q));
    }
    for (const auto& fname : model_->additional_scalar_fields()) {
        auto st = std::make_shared<domain::FieldStorage>(s.grid.num_nodes(), 1);
        sim.additional_field_storage.push_back(st);
        sim.additional_fields.emplace(fname, domain::ScalarView(
            *st, s.grid.Nx, s.grid.Ny, s.grid.Nz,
            s.grid.per_x, s.grid.per_y, s.grid.per_z));
    }

    // Init fields via model (creates typed views from pre-allocated storage)
    model_->init_fields(sim, s, prep.zones, /*sdf*/nullptr);
    // Assemble model-specific typed components (dynamics, sweeps)
    model_->assemble(sim, s);
    OPENCAL_INFO("Compilation complete: '", s.name, "'");
    return sim;
  }

  // ── Run ────────────────────────────────────────────────────────────
  void run() {
    namespace fs = std::filesystem;
    fs::create_directories(output_dir_);
    init_lbm_logger(output_dir_ + "/" + spec_.name + ".log");
    OPENCAL_INFO("=== Case: ", spec_.name, " ===");

    auto sim = compile();
    auto &s = spec_;
    core::Index max_steps = static_cast<core::Index>(s.execution.max_steps);
    core::Index log_interval =
        static_cast<core::Index>(s.execution.log_interval);
    core::Index step = 0;

    observers::ObserverOutput obs_out(output_dir_);
    obs_out.register_vti("field");

    OPENCAL_INFO("Starting main loop: ", static_cast<long long>(max_steps),
                 " steps, log every ", static_cast<long long>(log_interval));
    for (; step < max_steps; ++step) {
      sim.scheduler->execute_step();
      if (sim.has_diverged()) {
        OPENCAL_ERROR("DIVERGED at step ", static_cast<long long>(step));
        sim.timer.report(sim.index_lists ? sim.index_lists->fluid().size()
                                         : core::Index{0},
                         step);
        return;
      }
      if (sim.has_converged()) {
        if (sim.stats_conv_monitor_)
          OPENCAL_INFO("Converged at step ", static_cast<long long>(step),
                       ", σ/E: ", sim.stats_relative_std());
        else
          OPENCAL_INFO("Converged at step ", static_cast<long long>(step),
                       ", residual: ", sim.residual());
        break;
      }
      if (step % log_interval == 0) {
        obs_out.write_vti_snapshot("field", sim.macro, step);
        if (s.step_callback)
          s.step_callback(step, sim.macro, obs_out);
      }
    }
    core::Index num_nodes =
        sim.index_lists ? sim.index_lists->fluid().size() : core::Index{0};
    sim.timer.report(num_nodes, step);
  }

private:
  SimulationSpec<Lattice> spec_;
  std::string output_dir_ = ".";
  cfg::View root_view_{nullptr};
  std::unique_ptr<IPhysicsModel<Lattice>> model_;
  // Material staging (built before compile, attached after)
  std::vector<int16_t> _material_ids_;
  MaterialTable _material_table_;
};

// ============================================================================
//  ExecutionSpec::from_view
// ============================================================================

inline ExecutionSpec ExecutionSpec::from_view(cfg::View root_view) {
  ExecutionSpec e;

  e.max_steps = core::get_val_or<int64_t>(root_view, "Execution.MaxSteps", e.max_steps);
  e.log_interval = core::get_val_or<int64_t>(root_view, "Execution.LogInterval", e.log_interval);
  {
    auto be = core::get_val_or<std::string>(root_view, "Execution.Backend", "CpuSerial");
    if (be == "CpuOmp") e.backend = Backend::CpuOmp;
    else e.backend = Backend::CpuSerial;
  }

  if (auto cv = root_view.lookup("Execution.Convergence")) {
    const auto& cv_val = cv.value();
    bool enabled  = core::get_val_or<bool>(cv_val, "Enabled", true);
    if (!enabled) {
      e.convergence = std::monostate{};
    } else {
      std::string mode = core::get_val_or<std::string>(cv_val, "Mode", "Absolute");
      core::Index interval = static_cast<core::Index>(
          core::get_val_or<int64_t>(cv_val, "Interval", 100));
      if (mode == "Statistics") {
        e.convergence = StatisticsConvergence{
            static_cast<core::Index>(core::get_val_or<int64_t>(cv_val, "WindowSize", 20)),
            core::get_val_or<core::real_t>(cv_val, "Tolerance", 1e-5),
            interval
        };
      } else if (mode == "Trend") {
        e.convergence = TrendConvergence{
            core::get_val_or<core::real_t>(cv_val, "Factor", 0.1),
            static_cast<core::Index>(core::get_val_or<int64_t>(cv_val, "Warmup", 200)),
            interval
        };
      } else {
        e.convergence = AbsoluteConvergence{
            core::get_val_or<core::real_t>(cv_val, "Tolerance", 1e-6),
            interval
        };
      }
    }
  }

  if (auto pv = root_view.lookup("Execution.Performance")) {
    const auto& pv_val = pv.value();
    bool enabled = core::get_val_or<bool>(pv_val, "Enabled", false);
    if (enabled) {
      e.performance = PerformanceConfig{
          static_cast<core::Index>(core::get_val_or<int64_t>(pv_val, "Interval", 100)),
          core::get_val_or<std::string>(pv_val, "CsvPath", "performance.csv")
      };
    }
  }
  return e;
}

} // namespace opencal
