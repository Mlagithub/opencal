#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/domain/field_view.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/index_lists.hpp>
#include <OpenCAL/domain/force_field.hpp>
#include <OpenCAL/domain/field_storage.hpp>
#include <OpenCAL/pipeline/scheduler.hpp>
#include <OpenCAL/pipeline/sweeps.hpp>
#include <OpenCAL/pipeline/convergence_monitor.hpp>
#include <OpenCAL/pipeline/simulation_timer.hpp>
#include <OpenCAL/backend/cpu_serial.hpp>
#include <OpenCAL/backend/cpu_omp.hpp>
#include <OpenCAL/core/component_factory.hpp>
#include <memory>
#include <optional>
#include <OpenCAL/io/config.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/observers/performance_observer.hpp>

#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>
#include <OpenCAL/boundaries/wall/bounce_back.hpp>
#include <OpenCAL/boundaries/wall/moving_wall.hpp>
#include <OpenCAL/boundaries/inlet_outlet/velocity_inlet/nee.hpp>
#include <OpenCAL/boundaries/inlet_outlet/outflow/convective_outflow.hpp>
#include <OpenCAL/boundaries/inlet_outlet/outflow/zero_gradient.hpp>

namespace opencal::pipeline {

template <typename Lattice>
struct SimulationAssembly {
    std::shared_ptr<domain::FieldStorage> pdf_storage;
    std::shared_ptr<domain::FieldStorage> macro_storage;
    std::shared_ptr<domain::FieldStorage> force_storage;

    domain::PdfView<Lattice> pdfs;
    domain::MacroView macro;
    std::optional<domain::ForceView> force_field;

    std::shared_ptr<domain::FlagField> flag_field;
    std::shared_ptr<domain::IndexLists> index_lists;
    std::unique_ptr<Scheduler> scheduler;

    /// Convenience: whether the ConvergenceMonitor (if registered) has converged.
    bool has_converged() const {
        return conv_monitor_ && conv_monitor_->has_converged();
    }
    /// Convenience: whether numerical blowup was detected.
    bool has_diverged() const {
        return conv_monitor_ && conv_monitor_->has_diverged();
    }
    /// Convenience: normalized residual from the last check, or -1 if no monitor.
    core::real_t residual() const {
        return conv_monitor_ ? conv_monitor_->residual() : core::real_t(-1.0);
    }

    std::shared_ptr<ConvergenceMonitor> conv_monitor_;

    /// Always-on wall-clock timer (no compile-time gate).
    SimulationTimer timer;
};

template <typename Lattice>
class SimulationBuilder {
public:
    explicit SimulationBuilder(core::Index num_nodes)
        : num_nodes_(num_nodes)
        , pdf_storage_(std::make_shared<domain::FieldStorage>(num_nodes, 2 * Lattice::Q))
        , macro_storage_(std::make_shared<domain::FieldStorage>(num_nodes, 4))
        , pdfs_(pdf_storage_->data(), num_nodes, Nx_, Ny_, Nz_, per_x_, per_y_, per_z_)
        , macro_(macro_storage_->component(0), macro_storage_->component(1),
                 macro_storage_->component(2), macro_storage_->component(3),
                 num_nodes, Nx_, Ny_, Nz_, per_x_, per_y_, per_z_)
    {
        index_lists_ = std::make_shared<domain::IndexLists>();
        scheduler_ = std::make_unique<Scheduler>();
    }

    SimulationBuilder& with_omega(core::real_t omega) { omega_ = omega; return *this; }

    /// Set the parallel backend at runtime (overrides YAML default).
    /// Supported values: "CpuSerial", "CpuOmp".
    SimulationBuilder& with_backend(std::string name) {
        backend_name_ = std::move(name); return *this;
    }

    SimulationBuilder& with_grid(core::Index Nx, core::Index Ny, core::Index Nz = 1) {
        Nx_ = Nx; Ny_ = Ny; Nz_ = Nz;
        rebuild_views();  // Views now carry correct dimensions
        return *this;
    }

    /// Set periodicity flags.  Must be called after with_grid().
    SimulationBuilder& with_periodic(bool per_x, bool per_y, bool per_z = false) {
        per_x_ = per_x; per_y_ = per_y; per_z_ = per_z;
        rebuild_views();
        return *this;
    }

    SimulationBuilder& with_flag_field(std::shared_ptr<domain::FlagField> ff) {
        flag_field_ = std::move(ff); return *this;
    }

    SimulationBuilder& with_index_lists(std::shared_ptr<domain::IndexLists> il) {
        index_lists_ = std::move(il); return *this;
    }

    SimulationBuilder& with_force_field(bool needed = true) {
        need_force_field_ = needed;
        if (needed && !force_storage_) {
            force_storage_ = std::make_shared<domain::FieldStorage>(num_nodes_, 3);
            force_field_.emplace(*force_storage_, Nx_, Ny_, Nz_, per_x_, per_y_, per_z_);
            scheduler_->set_force_field(&force_field_.value());
        }
        return *this;
    }

    domain::PdfView<Lattice> pdfs() const { return pdfs_; }
    domain::MacroView macro() const { return macro_; }
    domain::ForceView force() const { return force_field_.value(); }

    SimulationBuilder& with_dynamics(std::shared_ptr<core::IDynamics> dyn) {
        dynamics_ = std::move(dyn); return *this;
    }

    template <typename SgsDecoratorType>
    SimulationBuilder& with_sgs_decorator(std::shared_ptr<SgsDecoratorType> decorated) {
        dynamics_ = std::move(decorated); return *this;
    }

    template <typename BoundaryT>
    SimulationBuilder& with_boundary(core::NodeFlag flag,
                                     std::shared_ptr<core::IBoundaryProcessor> bc) {
        boundary_processors_.push_back({flag, std::move(bc)}); return *this;
    }

    SimulationBuilder& with_boundary_processor(
        std::shared_ptr<core::IBoundaryProcessor> bc) {
        extra_boundaries_.push_back(std::move(bc)); return *this;
    }

    SimulationBuilder& with_observer(std::shared_ptr<core::IObserver> obs) {
        observers_.push_back(std::move(obs)); return *this;
    }

    SimulationBuilder& with_periodic_observer(
        std::shared_ptr<core::IObserver> obs, core::Index interval) {
        periodic_observers_.push_back({std::move(obs), interval}); return *this;
    }

    SimulationBuilder& with_zones(
        const std::vector<preprocessing::ZoneDescriptor>& zones) {
        for (const auto& zd : zones) {
            auto bc = make_boundary(zd);
            if (bc) {
                with_boundary(zd.flag_type, std::move(bc));
            }
        }
        return *this;
    }

    SimulationBuilder& with_preprocessing_result(
        const preprocessing::PreprocessingResult& result) {
        flag_field_ = std::make_shared<domain::FlagField>(result.flag_field);
        index_lists_ = std::make_shared<domain::IndexLists>(result.index_lists);
        return with_zones(result.zones);
    }

    SimulationBuilder& with_yaml_config(const io::LBMConfig& config) {
        backend_name_ = config.backend();

        std::string dyn_name = config.dynamics();
        double tau = 1.0 / config.get_or<paramweave::PhysicsNuKey>(0.1);
        double omega = 1.0 / tau;

        auto dyn = core::ComponentFactory<core::IDynamics,
            domain::PdfView<Lattice>, domain::MacroView,
            core::real_t
        >::instance().create(dyn_name, pdfs_, macro_, omega);

        if (dyn) {
            std::string sgs_name = config.sgs();
            if (sgs_name != "None" && !sgs_name.empty()) {
                auto sgs_dyn = core::ComponentFactory<core::IDynamics,
                    domain::PdfView<Lattice>, domain::MacroView,
                    core::real_t
                >::instance().create(sgs_name, pdfs_, macro_, omega);
                if (sgs_dyn) {
                    dynamics_ = std::move(sgs_dyn);
                } else {
                    dynamics_ = std::move(dyn);
                }
            } else {
                dynamics_ = std::move(dyn);
            }
        }

        with_convergence_from_config(config);
        with_performance_from_config(config);

        // TODO: Factory integration for Force and Observers

        return *this;
    }

    // =========================================================================
    // Convergence configuration
    // =========================================================================

    /// Configure convergence monitoring from YAML config (no-op if disabled).
    SimulationBuilder& with_convergence_from_config(const io::LBMConfig& config) {
        auto enabled = config.get_or<paramweave::ExecutionConvergenceEnabledKey>(true);
        if (!enabled) return *this;

        auto tol = config.get_or<paramweave::ExecutionConvergenceToleranceKey>(1e-6);
        // Negative tolerance = explicitly disabled
        if (tol < 0) return *this;

        auto interval = static_cast<core::Index>(
            config.get_or<paramweave::ExecutionConvergenceIntervalKey>(int64_t(100)));
        auto mode_str = config.get_or<paramweave::ExecutionConvergenceModeKey>(
            std::string("Absolute"));

        conv_monitor_ = std::make_shared<ConvergenceMonitor>(
            macro_, dim_, interval, tol);

        if (mode_str == "Trend") {
            auto factor = config.get_or<paramweave::ExecutionConvergenceFactorKey>(0.1);
            auto checks = 3;  // consecutive decreases required
            auto warmup = static_cast<core::Index>(
                config.get_or<paramweave::ExecutionConvergenceWarmupKey>(int64_t(200)));
            conv_monitor_->enable_trend_mode(factor, checks, warmup);
        } else {
            auto warmup = static_cast<core::Index>(
                config.get_or<paramweave::ExecutionConvergenceWarmupKey>(int64_t(200)));
            conv_monitor_->set_warmup_steps(warmup);
        }

        // Register as periodic observer
        with_periodic_observer(conv_monitor_, interval);
        return *this;
    }

    /// Explicitly enable convergence checking (ignores YAML).
    SimulationBuilder& with_convergence_check(
        core::real_t tolerance, core::Index interval = 100) {
        conv_monitor_ = std::make_shared<ConvergenceMonitor>(
            macro_, dim_, interval, tolerance);
        with_periodic_observer(conv_monitor_, interval);
        return *this;
    }

    /// Enable trend-mode convergence (for quick-test scenarios).
    SimulationBuilder& with_convergence_trend(
        core::real_t factor = 0.1, core::Index warmup = 200,
        core::Index interval = 100) {
        conv_monitor_ = std::make_shared<ConvergenceMonitor>(
            macro_, dim_, interval, 1e-6);  // tolerance ignored in Trend mode
        conv_monitor_->enable_trend_mode(factor, 3, warmup);
        with_periodic_observer(conv_monitor_, interval);
        return *this;
    }

    // =========================================================================
    // Performance monitoring
    // =========================================================================

    /// Configure performance monitoring from YAML config.
    /// When enabled, a PerformanceObserver is registered to report MLUPS
    /// and per-phase / per-sweep timing every N steps.
    SimulationBuilder& with_performance_from_config(const io::LBMConfig& config) {
        auto enabled = config.get_or<paramweave::ExecutionPerformanceEnabledKey>(false);
        if (!enabled) return *this;

        perf_interval_ = static_cast<core::Index>(
            config.get_or<paramweave::ExecutionPerformanceIntervalKey>(int64_t(100)));
        perf_csv_path_ = config.get_or<paramweave::ExecutionPerformanceCsvpathKey>(
            std::string("performance.csv"));
        perf_enabled_ = true;
        return *this;
    }

    SimulationAssembly<Lattice> build() {
        OPENCAL_INFO("SimulationBuilder: Assembling pipeline for Lattice D", Lattice::D, "Q", Lattice::Q, " with ", static_cast<long long>(num_nodes_), " nodes");

        if (Nx_ > 0 && Ny_ > 0) {
            OPENCAL_INFO("SimulationBuilder: Building inner/outer domain split...");
            index_lists_->template build_inner_outer_lattice<Lattice>(Nx_, Ny_, Nz_);
        }

        if (dynamics_) {
            OPENCAL_INFO("SimulationBuilder: Initializing dynamics with backend '",
                         backend_name_, "' ...");

            // Runtime backend dispatch — each branch instantiates a concrete
            // BackendDynamicsSweep<B>.  Hot-path Backend::execute() is fully
            // resolved at compile time; only the Sweep vtable call is runtime.
            auto make_sweep = [&](auto& dyn, auto span)
                -> std::shared_ptr<core::ISweep> {
                if (backend_name_ == "CpuOmp")
                    return std::make_shared<BackendDynamicsSweep<backend::CpuOmp>>(
                        dyn, span);
                if (backend_name_ == "CpuSerial")
                    return std::make_shared<BackendDynamicsSweep<backend::CpuSerial>>(
                        dyn, span);
                throw std::runtime_error("Unknown backend: " + backend_name_);
            };

            auto inner_span = index_lists_->inner_nodes();
            if (!inner_span.empty()) {
                scheduler_->add_inner_collision(
                    make_sweep(*dynamics_, inner_span));
            }

            auto outer_span = index_lists_->outer_nodes();
            if (!outer_span.empty()) {
                scheduler_->add_outer_collision(
                    make_sweep(*dynamics_, outer_span));
            }

            if (dynamics_->needs_pre_collision_hook()) {
                auto fluid = index_lists_->fluid();
                if (!fluid.empty()) {
                    scheduler_->add_pre_collision_sweep(
                        std::make_shared<PreCollisionSweep>(*dynamics_, fluid));
                }
            }
            if (dynamics_->needs_post_collision_hook()) {
                auto fluid = index_lists_->fluid();
                if (!fluid.empty()) {
                    scheduler_->add_post_collision_sweep(
                        std::make_shared<PostCollisionSweep>(*dynamics_, fluid));
                }
            }
        }

        for (auto& [flag, bc] : boundary_processors_) {
            OPENCAL_INFO("SimulationBuilder: Adding boundary processor for flag ", static_cast<int>(flag));
            (void)flag;
            scheduler_->add_boundary_sweep(
                std::make_shared<BoundarySweep>(std::move(bc)));
        }
        for (auto& bc : extra_boundaries_) {
            scheduler_->add_boundary_sweep(
                std::make_shared<BoundarySweep>(std::move(bc)));
        }

        for (auto& obs : observers_)
            scheduler_->add_observer(std::move(obs));
        for (auto& [obs, interval] : periodic_observers_)
            scheduler_->add_periodic_observer(std::move(obs), interval);

        // ---- Performance observer (if enabled) ----
        if (perf_enabled_) {
            scheduler_->perf_registry().set_active_nodes(num_nodes_);
            scheduler_->add_periodic_observer(
                std::make_shared<observers::PerformanceObserver>(
                    scheduler_->perf_registry(),
                    perf_csv_path_, num_nodes_, perf_interval_),
                perf_interval_);
            OPENCAL_INFO("SimulationBuilder: Performance monitoring enabled (interval=",
                         static_cast<long long>(perf_interval_),
                         ", csv=", perf_csv_path_, ")");
        }

        SimulationAssembly<Lattice> assembly{
            pdf_storage_,
            macro_storage_,
            force_storage_,
            pdfs_,
            macro_,
            force_field_,
            flag_field_,
            index_lists_,
            std::move(scheduler_),
            conv_monitor_,      // may be nullptr (convergence disabled)
            {}                  // SimulationTimer default-constructed
        };
        assembly.timer.start();
        return assembly;
    }

private:
    core::Index num_nodes_;
    core::Index Nx_ = 0, Ny_ = 0, Nz_ = 1;
    bool per_x_ = false, per_y_ = false, per_z_ = false;
    core::real_t omega_ = 0.0;
    bool need_force_field_ = false;

    /// Reconstruct Views with the current dimensions and periodicity flags.
    void rebuild_views() {
        pdfs_ = domain::PdfView<Lattice>(*pdf_storage_, Nx_, Ny_, Nz_,
                                          per_x_, per_y_, per_z_);
        macro_ = domain::MacroView(*macro_storage_, Nx_, Ny_, Nz_,
                                    per_x_, per_y_, per_z_);
        if (force_field_) {
            force_field_.emplace(*force_storage_, Nx_, Ny_, Nz_,
                                 per_x_, per_y_, per_z_);
        }
    }

    std::shared_ptr<domain::FieldStorage> pdf_storage_;
    std::shared_ptr<domain::FieldStorage> macro_storage_;
    std::shared_ptr<domain::FieldStorage> force_storage_;

    domain::PdfView<Lattice> pdfs_;
    domain::MacroView macro_;
    std::optional<domain::ForceView> force_field_;

    int dim_ = Lattice::D;
    std::string backend_name_ = "CpuSerial";

    std::shared_ptr<domain::FlagField> flag_field_;
    std::shared_ptr<domain::IndexLists> index_lists_;
    std::unique_ptr<Scheduler> scheduler_;
    std::shared_ptr<core::IDynamics> dynamics_;
    std::shared_ptr<ConvergenceMonitor> conv_monitor_;

    // Performance monitoring
    bool perf_enabled_ = false;
    core::Index perf_interval_ = 100;
    std::string perf_csv_path_ = "performance.csv";

    struct FlaggedBoundary {
        core::NodeFlag flag;
        std::shared_ptr<core::IBoundaryProcessor> processor;
    };
    std::vector<FlaggedBoundary> boundary_processors_;
    std::vector<std::shared_ptr<core::IBoundaryProcessor>> extra_boundaries_;

    struct PeriodicObserverEntry {
        std::shared_ptr<core::IObserver> observer;
        core::Index interval;
    };
    std::vector<std::shared_ptr<core::IObserver>> observers_;
    std::vector<PeriodicObserverEntry> periodic_observers_;

    std::shared_ptr<core::IBoundaryProcessor> make_boundary(
        const preprocessing::ZoneDescriptor& zd) {
        auto indices = index_lists_->get_nodes(zd.flag_type);
        if (indices.empty()) return nullptr;

        const auto& bk = zd.boundary_kind;

        auto bc = core::ComponentFactory<core::IBoundaryProcessor,
            domain::PdfView<Lattice>, domain::MacroView, const domain::FlagField&,
            std::span<const core::Index>, const preprocessing::ZoneDescriptor&
        >::instance().create(bk, pdfs_, macro_, *flag_field_, indices, zd);

        if (bc) return bc;
        return nullptr;
    }
};

} // namespace opencal::pipeline
