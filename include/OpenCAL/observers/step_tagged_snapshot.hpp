#pragma once
// ============================================================================
//  step_tagged_snapshot.hpp — step-tagged snapshot lifecycle shared by observers
// ============================================================================
//
//  A snapshot buffer is reused across steps, so "which step does this buffer
//  hold" must be decided by a tag, never by the buffer contents.  A rebuild
//  clears the tag first and only re-tags after the whole buffer was written:
//  a rebuild that throws leaves the buffer untagged, so readers cannot mistake
//  half-written data for a valid snapshot, and the rebuild counter does not
//  advance.

#include <OpenCAL/core/types.hpp>

#include <cstddef>

namespace opencal::observers
{

    /// Lifecycle tag of a reusable snapshot: complete, which step it belongs to,
    /// and how many completed rebuilds it has seen.
    class StepTaggedSnapshot
    {
      public:
        /// Start a rebuild: until the whole buffer is written it belongs to no step.
        void begin_rebuild()
        {
            ready_ = false;
        }

        /// Rebuild finished: record the step the data belongs to and count it.
        void complete(core::Index step, int parity)
        {
            step_ = step;
            parity_ = parity;
            ready_ = true;
            ++rebuilds_;
        }

        /// Materialised and tagged for exactly the expected (step, parity).
        bool matches(core::Index step, int parity) const
        {
            return ready_ && step == step_ && parity == parity_;
        }

        std::size_t rebuilds() const
        {
            return rebuilds_;
        }

      private:
        core::Index step_ = 0;
        int parity_ = 0;
        bool ready_ = false;
        std::size_t rebuilds_ = 0;
    };

} // namespace opencal::observers
