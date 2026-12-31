#pragma once
// ============================================================================
//  driver.hpp — representation-agnostic time-step driver
// ============================================================================
//
//  The driver owns everything that is independent of how a step is executed:
//  the periodic observers, the step/parity it mirrors from the scheme, the
//  performance registry, the pre-observer hook, and the termination decision.
//  It advances the run by asking an IStepScheme to execute its own schedule.
//
//  A scheme owns the stage work (and, for a distribution scheme, the sweeps).
//  The driver never looks at a representation, a sweep or a collision operator.

#include <OpenCAL/core/enums.hpp>
#include <OpenCAL/core/sampling_domain.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/block_forest.hpp>
#include <OpenCAL/interfaces/IObserver.hpp>
#include <OpenCAL/interfaces/IStepScheme.hpp>
#include <OpenCAL/observers/convergence_monitor.hpp>
#include <OpenCAL/observers/statistics_convergence_monitor.hpp>
#include <OpenCAL/pipeline/performance_timer.hpp>

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace opencal::pipeline
{

    /// Result of one driver step attempt.  The driver is the only component
    /// that turns a step outcome into a terminal RunStatus, so the facade,
    /// the manifest and the CLI cannot disagree about why a run stopped.
    struct StepOutcome
    {
        /// The scheme committed a step (and observers were notified).
        bool advanced = false;
        /// Why the step loop should stop; None while the loop may continue.
        StopReason reason = StopReason::None;
        /// Terminal run state once `terminal()` is true.  A continuing step
        /// leaves it at Completed, which is never consulted.
        RunStatus status = RunStatus::Completed;

        /// True when the run must not attempt another step: a stop condition
        /// fired or the scheme refused to commit.
        bool terminal() const
        {
            return !advanced || reason != StopReason::None;
        }
    };

    /// One level of a static refinement hierarchy and the scheme that advances it.
    /// Each level owns an independent scheme instance, so its step counter and
    /// parity evolve separately from the coarse level.
    struct LevelSchemeBinding
    {
        int level = 0;
        core::IStepScheme *scheme = nullptr;
    };

    class Driver
    {
      public:
        Driver() = default;

        /// Observers run after the scheme commits a step.
        void add_observer(std::shared_ptr<core::IObserver> observer, core::Index interval = 0)
        {
            if (!observer)
                return;
            if (interval > 0)
                observer->set_interval(interval);
            observers_.push_back(std::move(observer));
        }

        /// 已注册的观察器（只读）。收尾阶段按接口探测谁需要 finalize，而不是在
        /// driver 里记住某几个具体观察器类型。
        const std::vector<std::shared_ptr<core::IObserver>> &observers() const
        {
            return observers_;
        }

        /// Stop predicates evaluated after each step attempt.  Kept as a thin
        /// adapter for callers that only have callbacks.
        void set_stop_conditions(std::function<bool()> converged, std::function<bool()> diverged)
        {
            converged_predicate_ = std::move(converged);
            diverged_predicate_ = std::move(diverged);
        }

        /// Installs a plain divergence predicate (used by representations that
        /// have no convergence monitor).
        void set_divergence_probe(std::function<bool()> probe)
        {
            divergence_probe_ = std::move(probe);
        }

        /// Registers the convergence monitors the termination decision reads.
        /// The monitors also run as periodic observers.
        void set_convergence_monitor(std::shared_ptr<observers::ConvergenceMonitor> monitor)
        {
            convergence_ = std::move(monitor);
        }
        void set_statistics_monitor(
            std::shared_ptr<observers::StatisticsConvergenceMonitor> monitor)
        {
            statistics_ = std::move(monitor);
        }

        /// Publish the committed initial state so interval observers record step 0
        /// exactly once before the first step runs.
        void observe_initial(core::Index step, int parity)
        {
            notify_observers(step, parity);
        }

        /// GPU backends install a copy here and the driver calls it before an
        /// observer reads host state, so on-demand D2H transfers happen in one
        /// place instead of inside each observer.  The callback is invoked only on
        /// steps where at least one scheduled observer declares
        /// needs_host_macro(), so an observer set that reads no host macro never
        /// pays for the transfer.
        void set_pre_observer_callback(std::function<void()> cb)
        {
            pre_observer_cb_ = std::move(cb);
        }

        /// Optional callback that fetches only sparse node sets or ranges
        /// requested by scheduled observers (e.g. PointProbe / LineProbe)
        /// instead of pulling the full macroscopic field.
        void set_partial_macro_fetch_callback(
            std::function<void(core::span<const core::SamplingRequest>)> cb)
        {
            partial_macro_fetch_cb_ = std::move(cb);
        }

        /// Distribution data is fetched only for observers that declare they need
        /// it: the transfer is far larger than the macroscopic field.
        void set_pdf_fetch_callback(std::function<void()> cb)
        {
            pdf_fetch_cb_ = std::move(cb);
        }
        void enable_pdf_fetch(bool enabled = true)
        {
            pdf_fetch_enabled_ = enabled;
        }

        /// Publish a clock restored from a snapshot without running a step.
        void set_clock(core::Index step, int parity)
        {
            step_ = step;
            parity_ = parity;
        }

        /// Executes one step of `scheme`, publishes the committed result and
        /// evaluates the termination decision.
        ///
        /// When a level hierarchy is configured the call advances the whole
        /// hierarchy instead: level zero runs once and level L runs 2^L steps, so
        /// every level reaches the same physical time before the interface is
        /// synchronised and observers are notified.
        StepOutcome execute_step(core::IStepScheme &scheme);

        /// Configure a static level hierarchy derived from `forest`.  Every level
        /// present in the forest must have exactly one non-null scheme binding and
        /// the levels must be contiguous starting at zero.  `synchronize` runs at
        /// each coarse sync point before observers see the new state; it is where
        /// a level-transfer operator exchanges interface data.
        void configure_levels(const domain::BlockForest &forest,
                              std::vector<LevelSchemeBinding> levels,
                              std::function<void()> synchronize = {},
                              std::function<void()> before_coarse_step = {},
                              std::function<void(int, int, int)> before_substep = {});

        bool has_level_hierarchy() const
        {
            return !levels_.empty();
        }

        /// Recorded clock of every configured level, sorted by level.
        const std::vector<core::LevelClock> &level_clocks() const
        {
            return level_clocks_;
        }

        /// Publish restored clocks without touching scheme state.  Every clock
        /// must match a configured level.
        void set_level_clocks(const std::vector<core::LevelClock> &clocks);

        /// Publish restored clocks and notify every level scheme that its host
        /// state was rewritten.  Used by checkpoint restore for a hierarchy.
        void restore_level_clocks(const std::vector<core::LevelClock> &clocks);

        PerformanceRegistry &perf_registry()
        {
            return perf_registry_;
        }
        const PerformanceRegistry &perf_registry() const
        {
            return perf_registry_;
        }

        /// Committed step count — the single source of truth for "where are we".
        core::Index current_step() const
        {
            return step_;
        }
        int current_parity() const
        {
            return parity_;
        }

        bool has_converged() const
        {
            return converged();
        }
        bool has_diverged() const
        {
            return diverged();
        }

      private:
        struct LevelPlan
        {
            int level = 0;
            core::IStepScheme *scheme = nullptr;
        };

        void notify_observers(core::Index step, int parity);
        /// True when at least one registered observer runs on `step`.  Used to
        /// decide whether the deferred cross-rank stability reduction has to be
        /// forced before the step is published.
        bool has_scheduled_observer(core::Index step) const;
        bool run_scheme_step(core::IStepScheme &scheme, int level);
        StepOutcome execute_hierarchy_step();

        /// The single converged/diverged decision.  A representation without a
        /// convergence monitor installs a plain divergence probe.
        bool converged() const
        {
            return (convergence_ && convergence_->has_converged()) ||
                   (statistics_ && statistics_->has_converged()) ||
                   (converged_predicate_ && converged_predicate_());
        }

        bool diverged() const
        {
            return (convergence_ && convergence_->has_diverged()) ||
                   (divergence_probe_ && divergence_probe_()) ||
                   (diverged_predicate_ && diverged_predicate_());
        }

        std::shared_ptr<observers::ConvergenceMonitor> convergence_;
        std::shared_ptr<observers::StatisticsConvergenceMonitor> statistics_;
        std::function<bool()> divergence_probe_;
        std::function<bool()> converged_predicate_;
        std::function<bool()> diverged_predicate_;

        std::vector<std::shared_ptr<core::IObserver>> observers_;
        PerformanceRegistry perf_registry_;
        std::function<void()> pre_observer_cb_;
        std::function<void(core::span<const core::SamplingRequest>)> partial_macro_fetch_cb_;
        std::function<void()> pdf_fetch_cb_;
        bool pdf_fetch_enabled_ = false;
        std::vector<LevelPlan> levels_;
        std::function<void()> level_sync_;
        std::function<void()> level_before_coarse_;
        std::function<void(int, int, int)> level_before_substep_;
        std::vector<core::LevelClock> level_clocks_;
        bool level_sync_pending_ = true;
        core::Index step_ = 0;
        int parity_ = 0;
    };

} // namespace opencal::pipeline
