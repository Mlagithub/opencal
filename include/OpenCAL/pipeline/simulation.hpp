#pragma once
// ============================================================================
//  simulation.hpp --- unified LBM simulation API
// ============================================================================
//
//  Usage:
//    auto sim = Simulation<D2Q9>::from_view(params.view(), "cavity");
//    sim.spec().output_dir = args.output_dir();
//    sim.add_observer(ComponentSpec::point_probe(idx, 10, "probe.csv"));
//    sim.on_step([](auto step, auto& macro, auto& out) { ... });
//    sim.run();
//
//  Internal layers (user never touches):
//    SimulationBuilder  --- field allocation, backend dispatch, scheduler
//    wiring SimulationAssembly --- the compiled, runnable result
// ============================================================================

#include <OpenCAL/backend/cpu_omp.hpp>
#include <OpenCAL/backend/cpu_serial.hpp>
#include <OpenCAL/boundaries/inlet_outlet/outflow/convective_outflow.hpp>
#include <OpenCAL/boundaries/inlet_outlet/velocity_inlet/nee.hpp>
#include <OpenCAL/boundaries/wall/bounce_back.hpp>
#include <OpenCAL/boundaries/wall/moving_wall.hpp>
#include <OpenCAL/config/lbm_keys.hpp>
#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/component_factory.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/field_storage.hpp>
#include <OpenCAL/domain/field_view.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/force_field.hpp>
#include <OpenCAL/domain/index_lists.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <OpenCAL/dynamics/relaxation/bgk.hpp>
#include <OpenCAL/dynamics/relaxation/mrt.hpp>
#include <OpenCAL/dynamics/relaxation/regularized.hpp>
#include <OpenCAL/dynamics/relaxation/trt.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/observers/enstrophy.hpp>
#include <OpenCAL/observers/kinetic_energy.hpp>
#include <OpenCAL/observers/observer_output.hpp>
#include <OpenCAL/observers/performance_observer.hpp>
#include <OpenCAL/observers/point_probe.hpp>
#include <OpenCAL/pipeline/convergence_monitor.hpp>
#include <OpenCAL/pipeline/scheduler.hpp>
#include <OpenCAL/pipeline/simulation_timer.hpp>
#include <OpenCAL/pipeline/sweeps.hpp>
#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>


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

struct GridSpec {
  core::Index Nx = 0, Ny = 0, Nz = 1;
  core::Vector<float, 3> domain_min{0, 0, 0};
  core::Vector<float, 3> dx{1, 1, 1};
  bool per_x = false, per_y = false, per_z = false;
  core::Index num_nodes() const { return Nx * Ny * Nz; }
};

struct PhysicsSpec {
  core::real_t omega = 1.0;
  core::real_t tau = 1.0;
  std::optional<core::Vector<core::real_t, 3>> body_force;
  bool need_force_field = false;
};

struct ComponentSpec {
  std::string type;
  std::map<std::string, ParamValue> params;
  ComponentSpec() = default;
  ComponentSpec(std::string t, std::map<std::string, ParamValue> p = {})
      : type(std::move(t)), params(std::move(p)) {}

  static ComponentSpec bgk() { return {"BGK", {}}; }
  static ComponentSpec mrt() { return {"MRT", {}}; }
  static ComponentSpec trt() { return {"TRT", {}}; }
  static ComponentSpec regularized() { return {"Regularized", {}}; }
  static ComponentSpec smagorinsky(double Cs) {
    return {"Smagorinsky", {{"Cs", Cs}}};
  }

  static ComponentSpec kinetic_energy(core::Index interval,
                                      const std::string &output) {
    return {"KineticEnergy",
            {{"interval", int64_t(interval)}, {"output", output}}};
  }
  static ComponentSpec point_probe(core::Index idx, core::Index interval,
                                   const std::string &output) {
    return {"PointProbe",
            {{"node_index", int64_t(idx)},
             {"interval", int64_t(interval)},
             {"output", output}}};
  }
  static ComponentSpec enstrophy(core::Index interval,
                                 const std::string &output) {
    return {"Enstrophy", {{"interval", int64_t(interval)}, {"output", output}}};
  }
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
  std::shared_ptr<domain::FieldStorage> pdf_storage;
  std::shared_ptr<domain::FieldStorage> macro_storage;
  std::shared_ptr<domain::FieldStorage> force_storage;
  domain::PdfView<Lattice> pdfs;
  domain::MacroView macro;
  std::optional<domain::ForceView> force_field;
  std::shared_ptr<domain::FlagField> flag_field;
  std::shared_ptr<domain::IndexLists> index_lists;
  std::unique_ptr<pipeline::Scheduler> scheduler;
  std::shared_ptr<pipeline::ConvergenceMonitor> conv_monitor_;
  std::shared_ptr<core::IDynamics> dynamics;  // keeps sweep references alive
  pipeline::SimulationTimer timer;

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

  using PostAssembleHook = std::function<void(SimulationAssembly<Lattice> &)>;
  using StepCallback = std::function<void(core::Index, domain::MacroView &,
                                          observers::ObserverOutput &)>;
  PostAssembleHook post_assemble;
  StepCallback step_callback;
};

// ============================================================================
//  3. SimulationBuilder --- internal assembly engine
// ============================================================================

template <typename Lattice> class SimulationBuilder {
public:
  explicit SimulationBuilder(core::Index Nx, core::Index Ny, core::Index Nz = 1)
      : Nx_(Nx), Ny_(Ny), Nz_(Nz), num_nodes_(Nx * Ny * Nz),
        pdf_storage_(
            std::make_shared<domain::FieldStorage>(num_nodes_, 2 * Lattice::Q)),
        macro_storage_(std::make_shared<domain::FieldStorage>(num_nodes_, 4)),
        pdfs_(pdf_storage_->data(), num_nodes_, Nx_, Ny_, Nz_, per_x_, per_y_,
              per_z_),
        macro_(macro_storage_->component(0), macro_storage_->component(1),
               macro_storage_->component(2), macro_storage_->component(3),
               num_nodes_, Nx_, Ny_, Nz_, per_x_, per_y_, per_z_) {
    index_lists_ = std::make_shared<domain::IndexLists>();
    scheduler_ = std::make_unique<pipeline::Scheduler>();
  }

  SimulationBuilder &omega(core::real_t w) {
    omega_ = w;
    return *this;
  }
  SimulationBuilder &backend(std::string name) {
    backend_name_ = std::move(name);
    return *this;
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

  domain::PdfView<Lattice> pdfs() const { return pdfs_; }
  domain::MacroView macro() const { return macro_; }
  domain::ForceView force() const { return force_field_.value(); }

  SimulationBuilder &use_dynamics(std::shared_ptr<core::IDynamics> dyn) {
    dynamics_ = std::move(dyn);
    return *this;
  }
  SimulationBuilder &
  add_boundary(std::shared_ptr<core::IBoundaryProcessor> bc) {
    boundaries_.push_back(std::move(bc));
    return *this;
  }
  SimulationBuilder &add_observer(std::shared_ptr<core::IObserver> obs,
                                  core::Index interval = 0) {
    if (interval > 0)
      periodic_observers_.push_back({std::move(obs), interval});
    else
      observers_.push_back(std::move(obs));
    return *this;
  }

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
  SimulationBuilder &
  enable_performance(core::Index interval = 100,
                     const std::string &csv_path = "performance.csv") {
    perf_interval_ = interval;
    perf_csv_path_ = csv_path;
    perf_enabled_ = true;
    return *this;
  }

  SimulationAssembly<Lattice> build() {
    OPENCAL_INFO("SimulationBuilder: Lattice D", Lattice::D, "Q", Lattice::Q,
                 "  nodes=", static_cast<long long>(num_nodes_));
    if (Nx_ > 0 && Ny_ > 0)
      index_lists_->template build_inner_outer_lattice<Lattice>(Nx_, Ny_, Nz_);
    if (dynamics_) {
      auto make_sweep = [&](auto &dyn,
                            auto span) -> std::shared_ptr<core::ISweep> {
        if (backend_name_ == "CpuOmp")
          return std::make_shared<
              pipeline::BackendDynamicsSweep<backend::CpuOmp>>(dyn, span);
        if (backend_name_ == "CpuSerial")
          return std::make_shared<
              pipeline::BackendDynamicsSweep<backend::CpuSerial>>(dyn, span);
        OPENCAL_ERROR("Unknown backend '", backend_name_,
                      "' --- expected CpuSerial or CpuOmp");
        throw InvalidArgument(
            backend_name_, "Unknown backend --- expected CpuSerial or CpuOmp");
      };
      auto inner = index_lists_->inner_nodes();
      if (!inner.empty())
        scheduler_->add_inner_collision(make_sweep(*dynamics_, inner));
      auto outer = index_lists_->outer_nodes();
      if (!outer.empty())
        scheduler_->add_outer_collision(make_sweep(*dynamics_, outer));
      if (dynamics_->needs_pre_collision_hook()) {
        auto fluid = index_lists_->fluid();
        if (!fluid.empty())
          scheduler_->add_pre_collision_sweep(
              std::make_shared<pipeline::PreCollisionSweep>(*dynamics_, fluid));
      }
      if (dynamics_->needs_post_collision_hook()) {
        auto fluid = index_lists_->fluid();
        if (!fluid.empty())
          scheduler_->add_post_collision_sweep(
              std::make_shared<pipeline::PostCollisionSweep>(*dynamics_,
                                                             fluid));
      }
    }
    for (auto &bc : boundaries_)
      scheduler_->add_boundary_sweep(
          std::make_shared<pipeline::BoundarySweep>(std::move(bc)));
    for (auto &obs : observers_)
      scheduler_->add_observer(std::move(obs));
    for (auto &[obs, iv] : periodic_observers_)
      scheduler_->add_periodic_observer(std::move(obs), iv);
    if (perf_enabled_) {
      scheduler_->perf_registry().set_active_nodes(num_nodes_);
      scheduler_->add_periodic_observer(
          std::make_shared<observers::PerformanceObserver>(
              scheduler_->perf_registry(), perf_csv_path_, num_nodes_,
              perf_interval_),
          perf_interval_);
    }
    SimulationAssembly<Lattice> asm_{pdf_storage_,
                                     macro_storage_,
                                     force_storage_,
                                     pdfs_,
                                     macro_,
                                     force_field_,
                                     flag_field_,
                                     index_lists_,
                                     std::move(scheduler_),
                                     conv_monitor_,
                                     dynamics_,
                                     {}};
    asm_.timer.start();
    return asm_;
  }

private:
  core::Index Nx_, Ny_, Nz_, num_nodes_;
  bool per_x_ = false, per_y_ = false, per_z_ = false;
  core::real_t omega_ = 0.0;
  int dim_ = Lattice::D;
  std::string backend_name_ = "CpuSerial";

  void rebuild_views() {
    pdfs_ = domain::PdfView<Lattice>(*pdf_storage_, Nx_, Ny_, Nz_, per_x_,
                                     per_y_, per_z_);
    macro_ = domain::MacroView(*macro_storage_, Nx_, Ny_, Nz_, per_x_, per_y_,
                               per_z_);
    if (force_field_)
      force_field_.emplace(*force_storage_, Nx_, Ny_, Nz_, per_x_, per_y_,
                           per_z_);
  }

  std::shared_ptr<domain::FieldStorage> pdf_storage_, macro_storage_,
      force_storage_;
  domain::PdfView<Lattice> pdfs_;
  domain::MacroView macro_;
  std::optional<domain::ForceView> force_field_;
  std::shared_ptr<domain::FlagField> flag_field_;
  std::shared_ptr<domain::IndexLists> index_lists_;
  std::unique_ptr<pipeline::Scheduler> scheduler_;
  std::shared_ptr<core::IDynamics> dynamics_;
  std::shared_ptr<pipeline::ConvergenceMonitor> conv_monitor_;
  bool perf_enabled_ = false;
  core::Index perf_interval_ = 100;
  std::string perf_csv_path_ = "performance.csv";
  std::vector<std::shared_ptr<core::IBoundaryProcessor>> boundaries_;
  std::vector<std::shared_ptr<core::IObserver>> observers_;
  struct PerObs {
    std::shared_ptr<core::IObserver> observer;
    core::Index interval;
  };
  std::vector<PerObs> periodic_observers_;
};

// ============================================================================
//  4. Free functions --- config → assembly helpers
// ============================================================================

inline GridSpec compute_grid(cfg::View zones_view, float dx_val) {
  GridSpec g;
  g.dx = {dx_val, dx_val, dx_val};
  auto arr = zones_view.array_view();
  if (!arr)
    return g;
  float xmin = 1e30f, ymin = 1e30f, zmin = 1e30f;
  float xmax = -1e30f, ymax = -1e30f, zmax = -1e30f;
  bool found = false;
  for (size_t i = 0; i < arr->size(); ++i) {
    auto zv = zones_view.at(i);
    if (!zv)
      continue;
    auto geom = zv->subobj("geometry");
    if (!geom)
      continue;
    auto type_node = geom->subobj("type");
    if (!type_node)
      continue;
    auto gt = type_node->get_string();
    if (!gt || *gt == "Plane")
      continue;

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
      float x0 = v2f(*mn, 0), y0 = v2f(*mn, 1), z0 = v2f(*mn, 2);
      float x1 = v2f(*mx, 0), y1 = v2f(*mx, 1), z1 = v2f(*mx, 2);
      xmin = std::min(xmin, x0);
      ymin = std::min(ymin, y0);
      zmin = std::min(zmin, z0);
      xmax = std::max(xmax, x1);
      ymax = std::max(ymax, y1);
      zmax = std::max(zmax, z1);
      found = true;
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
      auto hv = geom->lookup("height");
      float h = 0;
      if (hv) {
        if (auto d = hv->get_number())
          h = static_cast<float>(*d);
        else if (auto i = hv->get_int64())
          h = static_cast<float>(*i);
      }
      float hh = h * 0.5f;
      xmin = std::min(xmin, cx - hh);
      ymin = std::min(ymin, cy - r);
      zmin = std::min(zmin, cz - r);
      xmax = std::max(xmax, cx + hh);
      ymax = std::max(ymax, cy + r);
      zmax = std::max(zmax, cz + r);
      found = true;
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
      xmin = std::min(xmin, cx - r);
      ymin = std::min(ymin, cy - r);
      zmin = std::min(zmin, cz - r);
      xmax = std::max(xmax, cx + r);
      ymax = std::max(ymax, cy + r);
      zmax = std::max(zmax, cz + r);
      found = true;
    }
  }
  if (!found) {
    OPENCAL_DEBUG("compute_grid: no finite zones found in config");
    return g;
  }
  g.domain_min = {xmin, ymin, zmin};
  if (std::abs(dx_val - 1.0f) < 1e-6f) {
    g.Nx = static_cast<core::Index>(xmax - xmin) + 1;
    g.Ny = static_cast<core::Index>(ymax - ymin) + 1;
    g.Nz = std::max<core::Index>(1, static_cast<core::Index>(zmax - zmin) + 1);
  } else {
    g.Nx = std::max<core::Index>(
        1, static_cast<core::Index>(
               std::llround(static_cast<double>(xmax - xmin) / dx_val) + 1));
    g.Ny = std::max<core::Index>(
        1, static_cast<core::Index>(
               std::llround(static_cast<double>(ymax - ymin) / dx_val) + 1));
    g.Nz = std::max<core::Index>(
        1, static_cast<core::Index>(
               std::llround(static_cast<double>(zmax - zmin) / dx_val) + 1));
  }
  return g;
}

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
    core::NodeFlag flag = core::NodeFlag::FLUID;
    if (bk == "BounceBack")
      flag = core::NodeFlag::SOLID_BOUNCE_BACK;
    else if (bk == "CurvedWall")
      flag = core::NodeFlag::SOLID_CURVED;
    else if (bk == "MovingWall")
      flag = core::NodeFlag::MOVING_WALL;
    else if (bk == "VelocityInlet")
      flag = core::NodeFlag::INLET_VELOCITY;
    else if (bk == "PressureInlet")
      flag = core::NodeFlag::INLET_PRESSURE;
    else if (bk == "ZeroGradientOutlet" || bk == "ConvectiveOutlet" ||
             bk == "ConvectiveOutflow")
      flag = core::NodeFlag::OUTLET;
    else if (bk == "Symmetry")
      flag = core::NodeFlag::SYMMETRY;
    else if (bk == "Periodic")
      flag = core::NodeFlag::PERIODIC;
    else {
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
//  5. Detail helpers (dynamics / boundary / observer / init factories)
// ============================================================================

namespace detail {

template <typename Lattice>
std::shared_ptr<core::IDynamics>
make_dynamics(const ComponentSpec &comp, domain::PdfView<Lattice> &pdfs,
              domain::MacroView &macro, core::real_t omega, core::real_t tau) {
  if (comp.type == "BGK")
    return std::make_shared<dynamics::relaxation::BgkDynamics<Lattice>>(
        pdfs, macro, omega);
  if constexpr (Lattice::D <= 2) {
    if (comp.type == "MRT")
      return std::make_shared<dynamics::relaxation::MrtDynamics<Lattice>>(
          pdfs, macro, tau);
    if (comp.type == "TRT")
      return std::make_shared<dynamics::relaxation::TrtDynamics<Lattice>>(
          pdfs, macro, tau);
  }
  if (comp.type == "Regularized")
    return std::make_shared<dynamics::relaxation::RegularizedDynamics<Lattice>>(
        pdfs, macro, omega);
  OPENCAL_ERROR("Unknown dynamics type '", comp.type, "' --- not registered");
  throw InvalidArgument(comp.type, "Unknown dynamics type");
}

template <typename Lattice>
std::shared_ptr<core::IBoundaryProcessor>
make_boundary(const preprocessing::ZoneDescriptor &zd,
              domain::PdfView<Lattice> &pdfs, domain::MacroView &macro,
              const domain::FlagField &flag_field,
              std::span<const core::Index> indices) {
  if (indices.empty())
    return nullptr;
  auto vec = std::vector<core::Index>(indices.begin(), indices.end());
  if (zd.boundary_kind == "BounceBack")
    return std::make_shared<boundaries::wall::BounceBack<Lattice>>(
        pdfs, flag_field, vec);
  if (zd.boundary_kind == "MovingWall") {
    core::Vector<core::real_t, Lattice::D> wu{};
    for (int d = 0; d < Lattice::D; ++d)
      wu[d] = static_cast<core::real_t>(zd.velocity[d]);
    return std::make_shared<boundaries::wall::MovingWall<Lattice>>(
        pdfs, macro, flag_field, vec, wu);
  }
  if (zd.boundary_kind == "VelocityInlet") {
    core::Vector<core::real_t, Lattice::D> ut{};
    for (int d = 0; d < Lattice::D; ++d)
      ut[d] = static_cast<core::real_t>(zd.velocity[d]);
    return std::make_shared<
        boundaries::inlet_outlet::velocity_inlet::NeeVelocityInlet<Lattice>>(
        pdfs, macro, flag_field, vec, ut, zd.wall_dir, zd.wall_axis);
  }
  if (zd.boundary_kind == "ConvectiveOutlet" ||
      zd.boundary_kind == "ZeroGradientOutlet" ||
      zd.boundary_kind == "ConvectiveOutflow")
    return std::make_shared<
        boundaries::inlet_outlet::outflow::ConvectiveOutflow<Lattice>>(
        pdfs, macro, flag_field, vec, zd.wall_dir, zd.wall_axis);
  OPENCAL_WARN("make_boundary: unknown boundary kind '", zd.boundary_kind,
               "' for zone '", zd.name, "' --- skipping");
  return nullptr;
}

template <typename Lattice>
std::shared_ptr<core::IObserver>
make_observer(const ComponentSpec &comp, domain::PdfView<Lattice> &,
              domain::MacroView &macro, const std::string &output_dir) {
  auto interval = static_cast<core::Index>(
      param_get<int64_t>(comp.params, "interval", int64_t(100)));
  auto output = param_get<std::string>(comp.params, "output",
                                       output_dir + "/" + comp.type + ".csv");
  if (output.find('/') == std::string::npos &&
      output.find('\\') == std::string::npos)
    output = output_dir + "/" + output;
  if (comp.type == "KineticEnergy")
    return std::make_shared<observers::KineticEnergy>(macro, interval, output);
  if (comp.type == "Enstrophy")
    return std::make_shared<observers::Enstrophy>(macro, interval, output);
  if (comp.type == "PointProbe") {
    auto idx = static_cast<core::Index>(
        param_get<int64_t>(comp.params, "node_index", int64_t(0)));
    return std::make_shared<observers::PointProbe>(macro, idx, interval,
                                                   output);
  }
  OPENCAL_ERROR("Unknown observer type '", comp.type, "' --- not registered");
  throw InvalidArgument(comp.type, "Unknown observer type");
}

template <typename Lattice>
void init_fields(SimulationAssembly<Lattice> &sim,
                 const SimulationSpec<Lattice> &spec) {
  const auto &init = spec.init;
  auto num_nodes = spec.grid.num_nodes();
  if (init.type == "Equilibrium") {
    auto rho0 = param_get<double>(init.params, "rho", 1.0);
    auto ux = param_get<double>(init.params, "ux", 0.0);
    auto uy = param_get<double>(init.params, "uy", 0.0);
    auto uz = param_get<double>(init.params, "uz", 0.0);
    core::Vector<core::real_t, Lattice::D> u{};
    u[0] = static_cast<core::real_t>(ux);
    if constexpr (Lattice::D >= 2)
      u[1] = static_cast<core::real_t>(uy);
    if constexpr (Lattice::D >= 3)
      u[2] = static_cast<core::real_t>(uz);
    for (core::Index i = 0; i < num_nodes; ++i)
      for (int q = 0; q < Lattice::Q; ++q)
        sim.pdfs.f(i, q, 0) = sim.pdfs.f(i, q, 1) =
            dynamics::compute_feq<Lattice>(q, static_cast<core::real_t>(rho0),
                                           u);
    return;
  }
  if (init.type == "TaylorGreenVortex") {
    auto u0 = param_get<double>(init.params, "u0", 0.05);
    auto Nx = spec.grid.Nx, Ny = spec.grid.Ny;
    for (core::Index iy = 0; iy < Ny; ++iy)
      for (core::Index ix = 0; ix < Nx; ++ix) {
        core::Index idx = iy * Nx + ix;
        core::real_t rx =
            2.0 * 3.141592653589793 * static_cast<core::real_t>(ix) / Nx;
        core::real_t ry =
            2.0 * 3.141592653589793 * static_cast<core::real_t>(iy) / Ny;
        core::real_t ux =
            static_cast<core::real_t>(u0) * std::sin(rx) * std::cos(ry);
        core::real_t uy =
            -static_cast<core::real_t>(u0) * std::cos(rx) * std::sin(ry);
        core::Vector<core::real_t, Lattice::D> u{};
        u[0] = ux;
        if constexpr (Lattice::D >= 2)
          u[1] = uy;
        for (int q = 0; q < Lattice::Q; ++q) {
          auto feq = dynamics::compute_feq<Lattice>(q, core::RHO_0, u);
          sim.pdfs.f(idx, q, 0) = feq;
          sim.pdfs.f(idx, q, 1) = feq;
        }
      }
    return;
  }
  OPENCAL_ERROR("Unknown initial condition type '", init.type, "'");
  throw InvalidArgument(init.type, "Unknown initial condition type");
}

} // namespace detail

// ============================================================================
//  6. Simulation<Lattice> --- unified public API
// ============================================================================

template <typename Lattice> class Simulation {
public:
  // ── Factory ────────────────────────────────────────────────────────
  /// @param root_view  Validated config view (from paramweave::Parameter)
  /// @param name       Case name (used for log files and diagnostics)
  /// @param output_dir Directory for logs, VTK, CSV --- auto-created in run()
  static Simulation from_view(cfg::View root_view, const std::string &name,
                              const std::string &output_dir = ".") {
    Simulation sim;
    sim.spec_.name = name;
    sim.output_dir_ = output_dir;
    sim.root_view_ = root_view; // keep for late validation in run()

    // Grid --- from Zones array, or from explicit Domain.SizeX/Y/Z
    float dx = 1.0f;
    if (auto dxv = root_view.lookup("Domain.Dx"))
      if (auto n = dxv->get_number())
        dx = static_cast<float>(*n);

    // Debug: enumerate available root keys when Zones is missing
    auto zones_obj = root_view.subobj("Zones");
    if (zones_obj) {
      auto zones_arr = zones_obj->array_view();
      if (zones_arr && zones_arr->size() > 0)
        sim.spec_.grid = opencal::compute_grid(*zones_obj, dx);
      else
        OPENCAL_WARN("'Zones' key exists but is not a non-empty array");
    } else {
      OPENCAL_WARN("'Zones' key not found. Dumping root keys:");
      auto obj_ptr = root_view.object_view();
      if (obj_ptr && *obj_ptr) {
        for (const auto &[k, _] : (*obj_ptr)->props)
          OPENCAL_WARN("  root key: '", k, "'");
      } else {
        OPENCAL_WARN("  (root view has no object — config may be empty)");
      }
    }

    if (sim.spec_.grid.Nx == 0 || sim.spec_.grid.Ny == 0) {
      // No zones --- try explicit dimensions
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

    if (sim.spec_.grid.Nx == 0 || sim.spec_.grid.Ny == 0) {
      OPENCAL_ERROR("Grid dimensions could not be determined: Nx=",
                    static_cast<long long>(sim.spec_.grid.Nx),
                    " Ny=", static_cast<long long>(sim.spec_.grid.Ny),
                    ".  Add Zones or Domain.SizeX/SizeY to the config.");
      throw ConfigValidationFailed("Grid",
                                   "Dimensions undetermined --- add Zones or "
                                   "Domain.SizeX/SizeY to config");
    }

    // Physics --- tau/omega from config, or leave at defaults for programmatic override
    // Standard LBM relation:  tau = 3 * nu_lb + 0.5
    //   nu_lb = u_lbm * L_lb / Re    (Reynolds similarity)
    //   nu_lb = Nu_lb                (if directly specified)
    // Precedence:
    //   1. If config has Physics.Nu → tau = 3 * Nu_lb + 0.5
    //   2. If config has Physics.Re → tau = 3 * u_lbm * L_lb / Re + 0.5
    //   3. Otherwise keep tau/omega at struct defaults (user sets programmatically)
    double u_lbm = sim.spec_.physics.omega > 0 ? 1.0 / sim.spec_.physics.tau : 0.0;
    if (auto v = root_view.lookup("Physics.LatticeVelocity")) {
      if (auto n = v->get_number()) u_lbm = *n;
    }

    // Try direct viscosity first (Nu in lattice units)
    if (auto v = root_view.lookup("Physics.Nu")) {
      if (auto n = v->get_number()) {
        sim.spec_.physics.tau   = 3.0 * (*n) + 0.5;
        sim.spec_.physics.omega = 1.0 / sim.spec_.physics.tau;
      }
    }
    // Otherwise derive from Reynolds number
    else if (auto v = root_view.lookup("Physics.Re")) {
      double Re = 0;
      if (auto n = v->get_number()) Re = *n;
      if (Re > 0 && u_lbm > 0) {
        // L_lb: characteristic length in lattice nodes.
        // Default to Ny (domain height); use Physics.L0 if it denotes a
        // physical length (dx != 1.0 and L0 > 1.0, meaning L0/dx makes sense).
        double L_lb = static_cast<double>(sim.spec_.grid.Ny);
        if (auto lv = root_view.lookup("Physics.L0")) {
          if (auto n = lv->get_number()) {
            double L0 = *n;
            if (std::abs(dx - 1.0) > 1e-6 && L0 > 1.0)
              L_lb = L0 / static_cast<double>(dx);
          }
        }
        sim.spec_.physics.tau   = 3.0 * u_lbm * L_lb / Re + 0.5;
        sim.spec_.physics.omega = 1.0 / sim.spec_.physics.tau;
      }
    }
    sim.spec_.physics.omega = 1.0 / sim.spec_.physics.tau;
    if (auto v = root_view.lookup("Physics.Force"))
      if (auto s = v->get_string(); s && *s != "None")
        sim.spec_.physics.need_force_field = true;

    // Dynamics
    std::string dyn = "BGK";
    if (auto v = root_view.lookup("Physics.Dynamics")) {
      if (auto s = v->get_string())
        dyn = *s;
    }
    if (dyn == "BGK")
      sim.spec_.dynamics.push_back(ComponentSpec::bgk());
    else if (dyn == "MRT")
      sim.spec_.dynamics.push_back(ComponentSpec::mrt());
    else if (dyn == "TRT")
      sim.spec_.dynamics.push_back(ComponentSpec::trt());
    else if (dyn == "Regularized")
      sim.spec_.dynamics.push_back(ComponentSpec::regularized());
    else
      sim.spec_.dynamics.push_back({dyn, {}});

    if (auto v = root_view.lookup("Physics.Sgs"))
      if (auto s = v->get_string(); s && *s == "Smagorinsky")
        sim.spec_.dynamics.push_back(ComponentSpec::smagorinsky(0.12));

    // Observers from YAML
    if (auto ov = root_view.lookup("Execution.Observers")) {
      auto arr = ov->array_view();
      if (arr)
        for (size_t i = 0; i < arr->size(); ++i) {
          auto elem = ov->at(i);
          if (!elem)
            continue;
          if (auto ts = elem->subobj("type"); ts && ts->get_string()) {
            ComponentSpec cs;
            cs.type = *ts->get_string();
            if (auto iv = elem->subobj("interval"); iv && iv->get_int64())
              cs.params["interval"] = *iv->get_int64();
            if (auto ov2 = elem->subobj("output"); ov2 && ov2->get_string())
              cs.params["output"] = *ov2->get_string();
            if (auto nv = elem->subobj("node_index"); nv && nv->get_int64())
              cs.params["node_index"] = *nv->get_int64();
            sim.spec_.observers.push_back(std::move(cs));
          } else if (auto s = elem->get_string()) {
            sim.spec_.observers.push_back({*s, {}});
          }
        }
    }

    sim.spec_.execution = ExecutionSpec::from_view(root_view);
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
  void on_post_assemble(typename SimulationSpec<Lattice>::PostAssembleHook fn) {
    spec_.post_assemble = std::move(fn);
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
    builder.backend(s.execution.backend)
        .periodic(s.grid.per_x, s.grid.per_y, s.grid.per_z)
        .omega(s.physics.omega)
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
    }
    if (s.execution.performance_enabled)
      builder.enable_performance(
          static_cast<core::Index>(s.execution.performance_interval),
          s.execution.performance_csv);

    // Step 1: build assembly first — fields, index lists, scheduler allocated
    auto sim = builder.build();

    // Step 2: wire components using assembly views (which outlive compile())
    auto& pdfs = sim.pdfs;
    auto& macro = sim.macro;
    auto& flag_field = *sim.flag_field;
    auto& idx_lists = *sim.index_lists;

    // Dynamics
    if (s.dynamics.empty()) {
      OPENCAL_ERROR("No dynamics specified in SimulationSpec");
      throw ConfigValidationFailed("Dynamics", "No dynamics specified");
    }
    auto dyn = detail::make_dynamics<Lattice>(s.dynamics[0], pdfs, macro,
                                               s.physics.omega, s.physics.tau);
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

    // Boundaries
    for (const auto &zd : prep.zones) {
      auto indices = idx_lists.get_nodes(zd.flag_type);
      if (auto bc = detail::make_boundary<Lattice>(zd, pdfs, macro, flag_field, indices))
        sim.scheduler->add_boundary_sweep(
            std::make_shared<pipeline::BoundarySweep>(std::move(bc)));
    }

    // Observers
    for (const auto &obs_spec : s.observers)
      if (auto obs = detail::make_observer<Lattice>(obs_spec, pdfs, macro, output_dir_))
        sim.scheduler->add_periodic_observer(
            obs, static_cast<core::Index>(
                     param_get<int64_t>(obs_spec.params, "interval", int64_t(100))));

    detail::init_fields<Lattice>(sim, s);
    if (s.post_assemble)
      s.post_assemble(sim);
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
        OPENCAL_INFO("Step ", static_cast<long long>(step));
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
