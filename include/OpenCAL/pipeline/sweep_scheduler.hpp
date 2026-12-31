#pragma once
// ============================================================================
//  sweep_scheduler.hpp — phase-bucket sweep dispatch shared by schemes
// ============================================================================
//
//  A scheme owns only its stage-specific hooks and passes every phase bucket
//  through this object.  Keeping the bucket storage, stage mapping, halo
//  callbacks and the collective stability decision in one place prevents two
//  representations from drifting apart on scheduling semantics.

#include <OpenCAL/core/enums.hpp>
#include <OpenCAL/core/step_context.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/interfaces/IStabilitySweep.hpp>
#include <OpenCAL/interfaces/ISweep.hpp>
#include <OpenCAL/pipeline/performance_timer.hpp>
#include <OpenCAL/pipeline/tile_scheduler.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace opencal::pipeline
{

    /// Dispatches compile-time registered sweeps in representation-neutral phases.
    class SweepScheduler
    {
      public:
        /// A sweep paired with its label, pre-resolved timing index and the
        /// stability interface resolved once at registration.
        struct LabeledSweep
        {
            std::shared_ptr<core::ISweep> sweep;
            std::string label;
            std::size_t perf_id = PerformanceRegistry::kNoSweep;
            core::IStabilitySweep *stability = nullptr;
            /// Consecutive entries sharing a non-zero group id have no ordering
            /// dependency on each other and execute inside one OpenMP parallel
            /// region; group 0 enforces strict registration order.
            std::uint32_t dependency_group = 0;
        };

        explicit SweepScheduler(PerformanceRegistry &perf_registry);

        /// Register a sweep into a phase bucket.  Returns false for a null sweep
        /// or a phase value outside the supported set.
        bool add_sweep(SweepPhase phase, std::shared_ptr<core::ISweep> sweep,
                       std::string label = {}, std::uint32_t dependency_group = 0);

        /// Read-only view of the sweeps registered in one phase bucket.
        const std::vector<LabeledSweep> &sweeps_for(SweepPhase phase) const;

        void set_halo_exchange(std::function<void(int)> begin_fn, std::function<void()> end_fn);
        void set_crash_handler(std::function<void(std::uint64_t)> dump_fn);
        void set_rollback_handler(std::function<void()> rollback_fn);

        /// Values of 1 or less reduce every step; larger values accumulate local
        /// masks and reduce only on check steps so non-check steps stay free of
        /// collective communication.
        void set_stability_check_interval(core::Index interval);
        void set_mpi_enabled(bool enabled);

        /// Hooks let a scheme attach its own step entry, post-boundary and commit
        /// work without duplicating the stage switch here.
        void set_reconstruct_hook(std::function<void()> hook);
        void set_boundary_done_hook(std::function<void()> hook);
        void set_swap_hook(std::function<void()> hook);
        /// A scheme whose Update stage means "run the whole schedule" installs
        /// this hook; without one Update runs the two collision buckets.
        void set_update_hook(std::function<void(const core::StepContext &)> hook);

        /// Execute one logical stage.  The stage vocabulary maps representation
        /// phases onto buckets: Reconstruct runs PreCollision, InnerCollision and
        /// Collide both run InnerCollision, OuterCollision and Stream both run
        /// OuterCollision, ApplyBoundary runs Boundary, and EvaluateMoments runs
        /// PostCollision.
        void execute(StepStage stage, const core::StepContext &context);

        bool step_completed() const
        {
            return last_step_committed_;
        }
        std::uint64_t last_error_mask() const
        {
            return last_error_mask_;
        }

        /// Clear every stability sweep's accumulated mask at step entry.
        void reset_error_masks();

        /// Forward a host-state sync request to every registered sweep.
        void sync_host_state();

        /// Drop masks accumulated before a restored clock so old failures do not
        /// enter the next collective check.
        void clear_pending_stability();

        /// Force the deferred cross-rank stability reduction now.
        ///
        /// Every rank must call it at the same point (it is a collective when a
        /// reduction is pending).  Returns false when the reduced mask is
        /// non-zero; the crash and rollback handlers have then already run.
        bool flush_pending_stability();

        /// True once a step or pending reduction failed on a non-zero stability
        /// mask.  Cleared at the next step entry, on restore and on success.
        bool stability_failed() const
        {
            return stability_failed_;
        }

        PerformanceRegistry &perf_registry()
        {
            return perf_registry_;
        }
        const PerformanceRegistry &perf_registry() const
        {
            return perf_registry_;
        }

      private:
        void run_sweeps(const std::vector<LabeledSweep> &sweeps, SweepPhase phase,
                        const core::StepContext &context);

        /// Aggregates the per-sweep error masks and resolves the commit decision.
        /// With MPI enabled the reduction runs only on scheduled check steps so
        /// every rank reaches the same verdict before handlers or a rejected step.
        bool stability_ok();

        std::array<std::vector<LabeledSweep>, static_cast<std::size_t>(SweepPhase::COUNT)> buckets_;

        PerformanceRegistry &perf_registry_;

        std::function<void(int)> halo_begin_;
        std::function<void()> halo_end_;
        std::function<void(std::uint64_t)> crash_handler_;
        std::function<void()> rollback_handler_;
        std::function<void()> reconstruct_hook_;
        std::function<void()> boundary_done_hook_;
        std::function<void()> swap_hook_;
        std::function<void(const core::StepContext &)> update_hook_;

        core::Index stability_check_interval_ = 1;
        core::Index steps_since_stability_check_ = 0;
        bool mpi_enabled_ = false;

        /// Local masks accumulated since the last cross-rank check; reduced and
        /// cleared only on a check step so non-check steps perform no collectives.
        std::uint64_t pending_error_mask_ = 0;

        bool last_step_committed_ = true;
        std::uint64_t last_error_mask_ = 0;
        bool stability_failed_ = false;
    };

} // namespace opencal::pipeline
