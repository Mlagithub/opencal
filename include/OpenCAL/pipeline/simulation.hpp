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
#include <OpenCAL/pipeline/grid_spec.hpp>
#include <OpenCAL/pipeline/physics_spec.hpp>
#include <OpenCAL/pipeline/scheduler.hpp>
#include <OpenCAL/pipeline/simulation_timer.hpp>
#include <OpenCAL/pipeline/sweeps.hpp>
#include <OpenCAL/physics/IPhysicsModel.hpp>
#include <OpenCAL/preprocessing/grid_from_zones.hpp>
#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>
#include <OpenCAL/preprocessing/zone_flag_mapping.hpp>


#include <configweave/config.h>

#include <cmath>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <string>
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
  return val ? *val : fallback;
}

struct ComponentSpec {
  std::string type;
  std::map<std::string, ParamValue> params;
  ComponentSpec() = default;
  ComponentSpec(std::string t, std::map<std::string, ParamValue> p = {})
      : type(std::move(t)), params(std::move(p)) {}

};

struct ExecutionSpec {
  int64_t max_steps = 10000;
  int64_t log_interval = 100;
  std::string backend = "CpuSerial";
  bool convergence_enabled = true;
  core::real_t convergence_tolerance = 1e-6;
  int64_t convergence_interval = 100;
  std::string convergence_mode = "Absolute";
  core::real_t convergence_factor = 0.1;
  int64_t convergence_warmup = 200;
  bool performance_enabled = false;
  int64_t performance_interval = 100;
  std::string performance_csv = "performance.csv";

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
  std::optional<domain::ForceView> force_field;
  std::shared_ptr<domain::FlagField> flag_field;
  std::shared_ptr<domain::IndexLists> index_lists;
  std::unique_ptr<pipeline::Scheduler> scheduler;
  std::shared_ptr<pipeline::ConvergenceMonitor> conv_monitor_;
  std::shared_ptr<core::IDynamics> dynamics;  // keeps sweep references alive
  pipeline::SimulationTimer timer;

  /// Convenience accessors for primary (index 0) distribution.
  domain::PdfView<Lattice>& primary_pdf() { return distributions.at(0).pdfs; }
  const domain::PdfView<Lattice>& primary_pdf() const { return distributions.at(0).pdfs; }
  std::shared_ptr<domain::FieldStorage> primary_storage() { return distributions.at(0).storage; }

  bool has_converged() const {
    return conv_monitor_ && conv_monitor_->has_converged();
  }
  bool has_diverged() const {
    return conv_monitor_ && conv_monitor_->has_diverged();
  }
  core::real_t residual() const {
    return conv_monitor_ ? conv_monitor_->residual() : core::real_t(-1.0);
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
      scheduler_->set_force_field(&force_field_.value());
    }
    return *this;
  }

  domain::PdfView<Lattice> pdfs() const { return distributions_.at(0).pdfs; }
  domain::MacroView macro() const { return macro_; }
  domain::ForceView force() const { return force_field_.value(); }

  SimulationBuilder &converge_when_residual_below(core::real_t tol,
                                                  core::Index interval = 100) {
    conv_monitor_ = std::make_shared<pipeline::ConvergenceMonitor>(
        macro_, dim_, interval, tol);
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

    return SimulationAssembly<Lattice>{
        std::move(distributions_),
        std::move(macro_storage_),
        macro_,
        force_field_,
        std::move(flag_field_),
        std::move(index_lists_),
        std::move(scheduler_),
        std::move(conv_monitor_),
        nullptr,  // dynamics — wired by compile()
        {}
    };
  }

private:
  core::Index Nx_, Ny_, Nz_, num_nodes_;
  bool per_x_ = false, per_y_ = false, per_z_ = false;
  int dim_ = Lattice::D;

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
    if (auto nv = zv->subobj("name")) {
      if (auto s = nv->get_string())
        name = *s;
    }
    if (auto bv = zv->subobj("boundary")) {
      if (auto s = bv->get_string())
        bk = *s;
    }
    core::NodeFlag flag = preprocessing::map_boundary_kind_to_flag(bk);
    if (flag == core::NodeFlag::FLUID && !bk.empty()) {
      OPENCAL_WARN("add_zones_to_pipeline: unknown boundary kind '", bk,
                   "' for zone '", name, "' --- treating as FLUID");
    }

    core::Vector<float, 3> vel{0, 0, 0};
    if (auto vv = zv->subobj("velocity")) {
      auto v2f_v = [](cfg::View v, size_t j) -> float {
        auto n = v.at(j);
        if (!n)
          return 0.0f;
        if (auto d = n->get_number())
          return static_cast<float>(*d);
        if (auto i = n->get_int64())
          return static_cast<float>(*i);
        return 0.0f;
      };
      vel[0] = v2f_v(*vv, 0);
      vel[1] = v2f_v(*vv, 1);
      vel[2] = v2f_v(*vv, 2);
    }
    auto geom = zv->subobj("geometry");
    if (!geom)
      continue;
    auto type_node = geom->subobj("type");
    if (!type_node)
      continue;
    auto gt = type_node->get_string();
    if (!gt)
      continue;
    std::shared_ptr<preprocessing::IGeometryIndicator> ind;
    auto v2f = [](cfg::View v, size_t j) -> float {
      auto n = v.at(j);
      if (!n)
        return 0.0f;
      if (auto d = n->get_number())
        return static_cast<float>(*d);
      if (auto i = n->get_int64())
        return static_cast<float>(*i);
      return 0.0f;
    };
    if (*gt == "Box") {
      auto mn = geom->subobj("min"), mx = geom->subobj("max");
      if (!mn || !mx)
        continue;
      ind = std::make_shared<preprocessing::BoxIndicator>(
          core::Vector<float, 3>{v2f(*mn, 0), v2f(*mn, 1), v2f(*mn, 2)},
          core::Vector<float, 3>{v2f(*mx, 0), v2f(*mx, 1), v2f(*mx, 2)});
    } else if (*gt == "Plane") {
      auto o = geom->subobj("origin"), n = geom->subobj("normal");
      if (!o || !n)
        continue;
      ind = std::make_shared<preprocessing::PlaneIndicator>(
          core::Vector<float, 3>{v2f(*o, 0), v2f(*o, 1), v2f(*o, 2)},
          core::Vector<float, 3>{v2f(*n, 0), v2f(*n, 1), v2f(*n, 2)});
    } else if (*gt == "Cylinder") {
      auto c = geom->subobj("center");
      float cx = c ? v2f(*c, 0) : 0, cy = c ? v2f(*c, 1) : 0,
            cz = c ? v2f(*c, 2) : 0;
      auto rv = geom->lookup("radius");
      float r = 0;
      if (rv) {
        if (auto d = rv->get_number())
          r = static_cast<float>(*d);
        else if (auto i = rv->get_int64())
          r = static_cast<float>(*i);
      }
      auto av = geom->lookup("axis");
      int ax = 2;
      if (av) {
        auto s = av->get_string();
        if (s) {
          if (*s == "x")
            ax = 0;
          else if (*s == "y")
            ax = 1;
        }
      }
      auto hv = geom->lookup("height");
      float h = 0;
      if (hv) {
        if (auto d = hv->get_number())
          h = static_cast<float>(*d);
        else if (auto i = hv->get_int64())
          h = static_cast<float>(*i);
      }
      ind = std::make_shared<preprocessing::CylinderIndicator>(
          core::Vector<float, 3>{cx, cy, cz}, r, ax, h);
    } else if (*gt == "Sphere") {
      auto c = geom->subobj("center");
      float cx = c ? v2f(*c, 0) : 0, cy = c ? v2f(*c, 1) : 0,
            cz = c ? v2f(*c, 2) : 0;
      auto rv = geom->lookup("radius");
      float r = 0;
      if (rv) {
        if (auto d = rv->get_number())
          r = static_cast<float>(*d);
        else if (auto i = rv->get_int64())
          r = static_cast<float>(*i);
      }
      ind = std::make_shared<preprocessing::SphereIndicator>(
          core::Vector<float, 3>{cx, cy, cz}, r);
    }
    if (ind)
      pp.add_zone(name, std::move(ind), flag, bk, vel);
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
    std::string model_name = "IsothermalFlow";  // default
    if (auto phys = root_view.subobj("Physics"))
      if (auto mv = phys->lookup("Model"))
        if (auto s = mv->get_string()) {
          model_name = *s;
          // Trim leading/trailing whitespace
          auto start = model_name.find_first_not_of(" \t\n\r");
          auto end   = model_name.find_last_not_of(" \t\n\r");
          if (start != std::string::npos)
            model_name = model_name.substr(start, end - start + 1);
        }

    // 2. Create model via ComponentFactory
    auto phys_view = root_view.subobj("Physics");
    auto model = core::ComponentFactory<IPhysicsModel<Lattice>, cfg::View>
        ::instance().create(model_name,
                            phys_view ? *phys_view : root_view);
    if (!model) {
      OPENCAL_ERROR("Unknown physics model '", model_name, "'");
      throw ConfigValidationFailed("Physics.Model",
                                   "Unknown model: " + model_name);
    }

    OPENCAL_INFO("Physics model: ", model->spec().name);

    // 3. Grid computation (shared with from_view)
    Simulation sim;
    sim.spec_.name = name;
    sim.output_dir_ = output_dir;
    sim.root_view_ = root_view;

    float dx = 1.0f;
    if (auto dxv = root_view.lookup("Domain.Dx"))
      if (auto n = dxv->get_number()) dx = static_cast<float>(*n);

    auto zones_obj = root_view.subobj("Zones");
    if (zones_obj) {
      auto zones_arr = zones_obj->array_view();
      if (zones_arr && zones_arr->size() > 0)
        sim.spec_.grid = preprocessing::compute_grid(*zones_obj, dx);
    }
    if (sim.spec_.grid.Nx == 0 || sim.spec_.grid.Ny == 0) {
      if (auto v = root_view.lookup("Domain.SizeX"))
        if (auto n = v->get_int64())
          sim.spec_.grid.Nx = static_cast<core::Index>(*n);
      if (auto v = root_view.lookup("Domain.SizeY"))
        if (auto n = v->get_int64())
          sim.spec_.grid.Ny = static_cast<core::Index>(*n);
      if (auto v = root_view.lookup("Domain.SizeZ"))
        if (auto n = v->get_int64())
          sim.spec_.grid.Nz = static_cast<core::Index>(*n);
      sim.spec_.grid.dx = {dx, dx, dx};
    }

    // 4. Derive physics from model
    sim.spec_.physics = model->derive_physics(sim.spec_.grid);

    // 5. Populate dynamics from model's collision_type(0)
    sim.spec_.dynamics.push_back({model->collision_type(0), {}});

    // 6. Execution spec
    sim.spec_.execution = ExecutionSpec::from_view(root_view);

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
    if (s.physics.need_force_field)
      builder.enable_force_field();

    if (s.execution.convergence_enabled) {
      if (s.execution.convergence_mode == "Trend")
        builder.converge_when_trend_decays(
            s.execution.convergence_factor,
            static_cast<core::Index>(s.execution.convergence_warmup),
            static_cast<core::Index>(s.execution.convergence_interval));
      else
        builder.converge_when_residual_below(
            s.execution.convergence_tolerance,
            static_cast<core::Index>(s.execution.convergence_interval));
      builder.enable_residual_csv(output_dir_ + "/" + s.name + "_residual.csv");
    }
    // Step 1: build assembly first — fields, index lists, scheduler allocated
    auto sim = builder.build();

    // Step 2: wire components using assembly views (which outlive compile())
    auto& pdfs = sim.primary_pdf();
    auto& macro = sim.macro;
    auto& flag_field = *sim.flag_field;
    auto& idx_lists = *sim.index_lists;

    // Dynamics — via ComponentFactory
    if (s.dynamics.empty()) {
      OPENCAL_ERROR("No dynamics specified in SimulationSpec");
      throw ConfigValidationFailed("Dynamics", "No dynamics specified");
    }
    auto dyn_ptr = core::ComponentFactory<core::IDynamics,
        domain::PdfView<Lattice>&, domain::MacroView&, core::real_t
    >::instance().create(s.dynamics[0].type, pdfs, macro, s.physics.omega);
    if (!dyn_ptr) {
      OPENCAL_ERROR("Unknown dynamics type '", s.dynamics[0].type, "'");
      throw InvalidArgument(s.dynamics[0].type, "Unknown dynamics type");
    }
    auto dyn = std::shared_ptr<core::IDynamics>(std::move(dyn_ptr));
    OPENCAL_INFO("Dynamics: ", s.dynamics[0].type);
    sim.dynamics = dyn;  // keep alive

    // Collision sweeps (backend dispatch, same logic as builder::build())
    const auto& backend_name = s.execution.backend;
    auto make_sweep = [&](auto& d, auto span) -> std::shared_ptr<core::ISweep> {
      if (backend_name == "CpuOmp")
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
    if (s.execution.performance_enabled) {
      sim.scheduler->perf_registry().set_active_nodes(s.grid.num_nodes());
      sim.scheduler->add_periodic_observer(
          std::make_shared<observers::PerformanceObserver>(
              sim.scheduler->perf_registry(), s.execution.performance_csv,
              s.grid.num_nodes(),
              static_cast<core::Index>(s.execution.performance_interval)),
          static_cast<core::Index>(s.execution.performance_interval));
    }

    // Init fields via model
    model_->init_fields(sim, s, /*zones*/{}, /*sdf*/nullptr);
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
};

// ============================================================================
//  ExecutionSpec::from_view
// ============================================================================

inline ExecutionSpec ExecutionSpec::from_view(cfg::View root_view) {
  ExecutionSpec e;
  auto vn = [](cfg::View v, const char *key, double def) {
    if (auto s = v.subobj(key))
      if (auto n = s->get_number())
        return *n;
    return def;
  };
  auto vi = [](cfg::View v, const char *key, int64_t def) {
    if (auto s = v.subobj(key))
      if (auto n = s->get_int64())
        return *n;
    return def;
  };

  if (auto v = root_view.lookup("Execution.MaxSteps")) {
    if (auto n = v->get_int64())
      e.max_steps = *n;
  }
  if (auto v = root_view.lookup("Execution.LogInterval")) {
    if (auto n = v->get_int64())
      e.log_interval = *n;
  }
  if (auto v = root_view.lookup("Execution.Backend")) {
    if (auto s = v->get_string())
      e.backend = *s;
  }

  if (auto cv = root_view.lookup("Execution.Convergence")) {
    e.convergence_enabled =
        cv->subobj("Enabled") ? cv->lookup("Enabled")->get_bool().value_or(true)
                              : true;
    e.convergence_tolerance = vn(*cv, "Tolerance", 1e-6);
    e.convergence_interval = vi(*cv, "Interval", 100);
    e.convergence_mode =
        cv->subobj("Mode")
            ? cv->lookup("Mode")->get_string().value_or("Absolute")
            : "Absolute";
    e.convergence_factor = vn(*cv, "Factor", 0.1);
    e.convergence_warmup = vi(*cv, "Warmup", 200);
  }
  if (auto pv = root_view.lookup("Execution.Performance")) {
    e.performance_enabled =
        pv->subobj("Enabled")
            ? pv->lookup("Enabled")->get_bool().value_or(false)
            : false;
    e.performance_interval = vi(*pv, "Interval", 100);
    e.performance_csv =
        pv->subobj("CsvPath")
            ? pv->lookup("CsvPath")->get_string().value_or("performance.csv")
            : "performance.csv";
  }
  return e;
}

} // namespace opencal
