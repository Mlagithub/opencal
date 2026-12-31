#pragma once

#include <OpenCAL/core/enums.hpp>
#include <OpenCAL/core/step_context.hpp>
#include <OpenCAL/core/types.hpp>

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <vector>
namespace opencal::core
{

    /**
     * @brief Ordered stages a scheme needs to advance one step.
     *
     * The schedule is data rather than a hard-coded call sequence: fusion and
     * optional stages differ by backend and by scheme, while the dependency
     * order stays visible in one place.
     */
    class StepSchedule
    {
      public:
        StepSchedule() = default;
        StepSchedule(std::initializer_list<StepStage> stages) : stages_(stages)
        {
        }

        void add(StepStage stage)
        {
            stages_.push_back(stage);
        }

        core::span<const StepStage> stages() const
        {
            return core::span<const StepStage>(stages_.data(), stages_.size());
        }

        bool empty() const
        {
            return stages_.empty();
        }
        std::size_t size() const
        {
            return stages_.size();
        }

        bool contains(StepStage stage) const
        {
            for (StepStage s : stages_)
            {
                if (s == stage)
                    return true;
            }
            return false;
        }

      private:
        std::vector<StepStage> stages_;
    };

    /**
     * @brief Executes the stages declared by a scheme's schedule.
     *
     * The driver only reads the schedule and invokes stages; it never assumes a
     * particular storage layout. Keeping execution behind this interface lets a
     * backend fuse stages without changing the driver or the schedule data.
     */
    class IStepScheme
    {
      public:
        virtual ~IStepScheme() = default;

        virtual const StepSchedule &schedule() const = 0;

        /// Executes one logical stage with the step clock, level and optional tile range.
        virtual void execute(StepStage stage, const StepContext &context) = 0;

        /// Whether the most recently executed schedule committed a step.
        ///
        /// A scheme that checks stability during Swap may reject a step; a driver
        /// must then stop without observing the result.  Schemes without a commit
        /// barrier always report true.
        virtual bool step_completed() const
        {
            return true;
        }

        /// Step counter reached by the most recent committed step.  A driver that
        /// owns scheduling metadata reads it after the schedule ran; schemes that
        /// leave the counter to their caller return zero.
        virtual core::Index step_index() const
        {
            return 0;
        }

        /// Parity of the layer the next step reads.  Distribution schemes flip it
        /// internally and report it here so observers see the same value as the
        /// sweep loop.
        virtual int current_parity() const
        {
            return 0;
        }

        /// Overwrite the step counter and parity after a restart snapshot was
        /// restored, so the next step continues from the file instead of replaying
        /// the steps that produced it.
        virtual void set_clock(core::Index /*step*/, int /*parity*/)
        {
        }

        /// Called after a restore wrote the host state; a device backend must
        /// re-upload before its next step reads the state.
        virtual void state_restored()
        {
        }

        /// Copy any device-authoritative committed state back to host memory
        /// before a reader encodes it outside the observer cycle (an explicit
        /// checkpoint save between steps).  Schemes that keep the host buffers
        /// authoritative leave this empty so CPU runs pay nothing.
        virtual void sync_host_state()
        {
        }

        /// Stability mask produced by the most recent step.  Drivers that run the
        /// scheme through sweeps read it from the sweep, so a scheme forwarding
        /// its collision operator's mask must override this.
        virtual std::uint64_t last_error_mask() const
        {
            return 0;
        }

        /// Clear the mask at the start of a step.  A step runs several node
        /// batches (inner, then outer); each batch ORs its own findings into the
        /// mask, so without an explicit per-step reset the last batch would erase
        /// what the earlier ones found.
        virtual void reset_error_mask()
        {
        }

        /// Force the deferred cross-rank stability reduction now.
        ///
        /// A scheme that reduces its stability mask only every N steps keeps
        /// local findings pending in between.  Before a step is published
        /// (observers, snapshots, checkpoints) or the run is finalized, the
        /// driver calls this so a pending error cannot slip past the end of the
        /// run.  The call is collective across ranks and returns false when the
        /// reduction finds an error (the scheme has already run its crash and
        /// rollback handlers).  Schemes without deferred checks return true.
        virtual bool flush_pending_stability()
        {
            return true;
        }

        /// True when the most recent step (or the pending reduction) was rejected
        /// by the stability mask rather than by a commit refusal.  A driver uses
        /// this to report Diverged instead of StepRejected; the mask is a
        /// numerical failure, not an invalid input.
        virtual bool stability_failed() const
        {
            return false;
        }
    };

} // namespace opencal::core
