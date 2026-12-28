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

namespace opencal
{

    struct Config;

    namespace pipeline
    {

        /// Compilation bundle received by every observer's `configure()`.
        struct ObserverFactoryArgs
        {
            cfg::View config;
            core::Index interval;
            std::string output_path;
            /// Root output directory.  Observers that own several files (snapshots)
            /// build their own output manager from it.
            std::string output_dir;
            SimulationAssembly &sim;
            const Config &run_config;
            const preprocessing::PreprocessingResult &prep;
            Driver &driver;
            /// Representation capabilities.  Common (macro) accessors are always
            /// available; optional extensions (moment) may return nullptr.
            observers::IObservationServices &services;
        };

        /// 编译流程需要的宏观能力入口：未安装服务时按表示补一个默认实现。
        /// 收敛监控与观测器共用同一个服务对象，视图缓存的装配前提因此只有一处。
        observers::IObservationServices &ensure_observation_services(SimulationAssembly &sim);

        /// Every observer of one compiled case.  Termination inputs (convergence
        /// monitors, divergence probe) live on the Driver and are registered there
        /// directly by the builders that own them.
        class Observation
        {
          public:
            /// Construct and configure every observer declared in
            /// `Execution.Observers`.  Generic keys are parsed once here.
            void compile(const Config &config, cfg::View root, SimulationAssembly &sim,
                         const preprocessing::PreprocessingResult &prep,
                         const std::string &output_dir);

            /// Append an observer.  `interval > 0` overrides the observer's own
            /// interval immediately, so the class never keeps a second schedule.
            void add(std::shared_ptr<core::IObserver> observer, core::Index interval = 0)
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

            /// 装配期一致性检查，必须在 install() 之前、观测器集合定稿之后调用。
            ///
            /// 1) 每个 rank 至少一块，且每块都能提供宏观视图；
            /// 2) 各 rank 安装的观测器集合完全一致。
            ///
            /// 两个判定都走集合通信，使不一致在所有 rank 上同时失败。否则某一
            /// rank 会在采样时本地返回、跳过后续归约，其余 rank 永远等不到它。
            void validate_collective(const SimulationAssembly &sim) const;

          private:
            std::vector<std::shared_ptr<core::IObserver>> observers_;
            bool installed_ = false;
        };

    } // namespace pipeline
} // namespace opencal
