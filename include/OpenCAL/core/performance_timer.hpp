#pragma once

#include <OpenCAL/core/enums.hpp>
#include <OpenCAL/core/timer.hpp>
#include <OpenCAL/core/types.hpp>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace opencal::pipeline
{

    constexpr size_t kNumPhases = static_cast<size_t>(SweepPhase::COUNT);

    // =============================================================================
    // Data structures (always available)
    // =============================================================================

    /// Timing stats for a single sweep (accumulated between resets).
    struct SweepTiming
    {
        std::string label;
        uint64_t total_ns = 0;      // cumulative wall-clock time in nanoseconds
        core::Index call_count = 0; // number of times this sweep executed
    };

    /// Timing stats for a phase (sum of its sweeps).
    struct PhaseTiming
    {
        uint64_t total_ns = 0;
    };

    // =============================================================================
    // PerformanceRegistry — owned by Scheduler, read by PerformanceObserver
    // =============================================================================

    /// Accumulates per-phase and per-sweep timing across time steps.
    ///
    /// Sweep indices are pre-resolved at registration time (cold path):
    ///   size_t id = registry.ensure_sweep("BounceBack");
    ///
    /// Hot-path macros use the integer id for O(1) vector access:
    ///   registry.sweep_at(id).total_ns += delta;
    class PerformanceRegistry
    {
      public:
        PerformanceRegistry() = default;

        /// Reset all accumulators (called by PerformanceObserver after sampling).
        void reset()
        {
            for (auto &p : phases_)
                p.total_ns = 0;
            for (auto &s : sweeps_)
            {
                s.total_ns = 0;
                s.call_count = 0;
            }
            step_wall_ns_ = 0;
            elapsed_steps_ = 0;
        }

        // ---- Phase access ----
        PhaseTiming &phase(SweepPhase id)
        {
            return phases_[static_cast<size_t>(id)];
        }

        // ---- Sweep access ----

        /// Register a sweep label and return its persistent index (cold path).
        /// Idempotent: returns the existing index if the label was already seen.
        size_t ensure_sweep(const std::string &label)
        {
            if (label.empty())
                return kNoSweep;
            for (size_t i = 0; i < sweeps_.size(); ++i)
            {
                if (sweeps_[i].label == label)
                    return i;
            }
            size_t idx = sweeps_.size();
            sweeps_.push_back({label, 0, 0});
            return idx;
        }

        /// Sentry value for unlabeled sweeps.
        static constexpr size_t kNoSweep = ~size_t{0};

        /// Hot-path access by pre-resolved index.
        SweepTiming &sweep_at(size_t idx)
        {
            return sweeps_[idx];
        }

        const std::vector<SweepTiming> &sweeps() const
        {
            return sweeps_;
        }

        // ---- Wall-clock step timing ----
        void record_step_wall(uint64_t ns)
        {
            step_wall_ns_ += ns;
        }
        uint64_t step_wall_ns() const
        {
            return step_wall_ns_;
        }

        // ---- Node / step counters for MLUPS ----
        void set_active_nodes(core::Index n)
        {
            active_nodes_ = n;
        }
        core::Index active_nodes() const
        {
            return active_nodes_;
        }

        void increment_steps()
        {
            ++elapsed_steps_;
        }
        core::Index elapsed_steps() const
        {
            return elapsed_steps_;
        }

      private:
        std::array<PhaseTiming, kNumPhases> phases_{};
        std::vector<SweepTiming> sweeps_;
        uint64_t step_wall_ns_ = 0;
        core::Index active_nodes_ = 0;
        core::Index elapsed_steps_ = 0;
    };

    // =============================================================================
    // RAII Timers
    // =============================================================================

#ifdef OPENCAL_ENABLE_PERFORMANCE

    class ScopedStepTimer
    {
        PerformanceRegistry &reg_;
        core::Timer timer_;

      public:
        explicit ScopedStepTimer(PerformanceRegistry &reg) : reg_(reg)
        {
        }
        ~ScopedStepTimer()
        {
            reg_.record_step_wall(timer_.elapsed_ns());
            reg_.increment_steps();
        }
    };

    class ScopedPhaseTimer
    {
        PerformanceRegistry &reg_;
        SweepPhase phase_;
        core::Timer timer_;

      public:
        ScopedPhaseTimer(PerformanceRegistry &reg, SweepPhase phase) : reg_(reg), phase_(phase)
        {
        }
        ~ScopedPhaseTimer()
        {
            reg_.phase(phase_).total_ns += timer_.elapsed_ns();
        }
    };

    class ScopedSweepTimer
    {
        PerformanceRegistry &reg_;
        size_t sweep_id_;
        core::Timer timer_;

      public:
        ScopedSweepTimer(PerformanceRegistry &reg, size_t sweep_id) : reg_(reg), sweep_id_(sweep_id)
        {
        }
        ~ScopedSweepTimer()
        {
            if (sweep_id_ != PerformanceRegistry::kNoSweep)
            {
                reg_.sweep_at(sweep_id_).total_ns += timer_.elapsed_ns();
                reg_.sweep_at(sweep_id_).call_count++;
            }
        }
    };

#else // !OPENCAL_ENABLE_PERFORMANCE

    class ScopedStepTimer
    {
      public:
        explicit ScopedStepTimer(PerformanceRegistry &)
        {
        }
    };

    class ScopedPhaseTimer
    {
      public:
        ScopedPhaseTimer(PerformanceRegistry &, SweepPhase)
        {
        }
    };

    class ScopedSweepTimer
    {
      public:
        ScopedSweepTimer(PerformanceRegistry &, size_t)
        {
        }
    };

#endif // OPENCAL_ENABLE_PERFORMANCE

} // namespace opencal::pipeline
