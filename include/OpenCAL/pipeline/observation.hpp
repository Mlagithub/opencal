#pragma once
// ============================================================================
//  observation.hpp — observer construction, configuration and installation
// ============================================================================
//
//  One small class owns the observer lifecycle:
//    - `compile()` parses `Execution.Observers` and configures each observer;
//    - builders append representation-specific observers;
//    - `install()` hands them to the Driver exactly once.
//
//  `ObserverFactoryArgs` is the only other type: it is the bundle every
//  observer's `configure()` receives, so it cannot be hidden behind the class.

#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/config_utils.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/index_lists.hpp>
#include <OpenCAL/observers/observation_services.hpp>
#include <OpenCAL/pipeline/distribution_spec.hpp>
#include <OpenCAL/pipeline/driver.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>

#include <configweave/config.h>

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace opencal {

struct Config;

namespace pipeline {

/// Compilation bundle received by every observer's `configure()`.
struct ObserverFactoryArgs {
    cfg::View             config;
    core::Index           interval;
    std::string           output_path;
    /// Root output directory.  Observers that own several files (snapshots)
    /// build their own output manager from it.
    std::string           output_dir;
    SimulationAssembly&   sim;
    const Config&         run_config;
    const preprocessing::PreprocessingResult& prep;
    const domain::IndexLists& idx_lists;
    Driver&               driver;
    /// Representation capabilities.  Common (macro) accessors are always
    /// available; optional extensions (moment) may return nullptr.
    observers::IObservationServices& services;
};

/// Every observer of one compiled case.  Termination inputs (convergence
/// monitors, divergence probe) live on the Driver and are registered there
/// directly by the builders that own them.
class Observation
{
public:
    /// Construct and configure every observer declared in
    /// `Execution.Observers`.  Generic keys are parsed once here.
    void compile(const Config& config,
                 cfg::View root,
                 SimulationAssembly& sim,
                 const preprocessing::PreprocessingResult& prep,
                 const std::string& output_dir);

    /// Append an observer.  `interval > 0` overrides the observer's own
    /// interval immediately, so the class never keeps a second schedule.
    void add(std::shared_ptr<core::IObserver> observer,
             core::Index interval = 0)
    {
        if (!observer)
            return;
        if (interval > 0)
            observer->set_interval(interval);
        observers_.push_back(std::move(observer));
    }

    /// Hand the collected observers to the driver.  Called once, after
    /// compilation.
    void install(Driver &driver)
    {
        ASSERT_ENSURE(!installed_, InvalidArgument, "Observation",
                      "install() may only be called once");
        installed_ = true;

        for (auto &observer : observers_)
            driver.add_observer(observer);
    }

private:
    std::vector<std::shared_ptr<core::IObserver>> observers_;
    bool installed_ = false;
};

} // namespace pipeline
} // namespace opencal
