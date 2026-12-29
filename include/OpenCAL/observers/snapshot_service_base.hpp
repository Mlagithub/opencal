#pragma once
// ============================================================================
//  snapshot_service_base.hpp — shared step-tagged macro snapshot service
// ============================================================================
//
//  Every representation answers observer queries from a per-block snapshot
//  rebuilt at most once per (step, parity).  This base owns that machinery:
//  the snapshot buffers, the step-tag check, the host-sync gate and the
//  rebuild/sync counters.  A representation only supplies the step/parity it
//  is currently at, the host-sync hook and the per-slot fill.
//
//  Rebuilds are lazy per slot: a query for one block materialises that block
//  only, so a point probe does not pay for the whole grid.  A full rebuild is
//  the loop over every slot, used by callers that are about to read all of
//  them.
//
//  Snapshot contract shared by the representations: a snapshot holds the
//  block's owned inner nodes; halo nodes are not valid physical state for the
//  current step and are written as zero.  Both representations follow the same
//  rule so a sampling target that includes halo nodes gets the same answer
//  from either of them.

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/macro_field_view.hpp>
#include <OpenCAL/observers/macro_snapshot.hpp>
#include <OpenCAL/observers/observation_services.hpp>

#include <cstddef>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace opencal::observers
{

    template <class SnapshotT> class SnapshotServiceBase : public IObservationServices
    {
      public:
        using snapshot_t = SnapshotT;

        /// Snapshot of the current step, rebuilt once for every observer of
        /// that step.  Out-of-range addresses return empty rather than falling
        /// back to block 0.
        std::optional<domain::MacroFieldView> macro(MacroRef where = {}) const override
        {
            const std::optional<std::size_t> slot = slot_of(where);
            if (!slot)
                return std::nullopt;
            const core::Index step = current_step();
            const int parity = current_parity();
            if (!snapshots_[*slot]->matches(step, parity))
                rebuild_slot(*slot, step, parity);
            return snapshots_[*slot]->at(step, parity);
        }

        /// Snapshot of a given step without triggering a rebuild; empty when
        /// the buffer belongs to another step or was never materialised.
        std::optional<domain::MacroFieldView> macro_at(std::size_t block, core::Index step,
                                                       int parity) const
        {
            const std::optional<std::size_t> slot = slot_of(MacroRef{block, 0});
            if (!slot)
                return std::nullopt;
            return snapshots_[*slot]->at(step, parity);
        }

        std::optional<domain::MacroFieldView> macro_at(core::Index step, int parity) const
        {
            return macro_at(0, step, parity);
        }

        /// Number of slot rebuilds; hits on the step tag do not count.  With
        /// one block per rank this equals the number of materialised steps.
        std::size_t macro_rebuilds() const
        {
            return slot_rebuilds_;
        }

        /// Per-block tag count: advances with the slot rebuilds of that block.
        std::size_t macro_rebuilds(std::size_t block) const
        {
            const std::optional<std::size_t> slot = slot_of(MacroRef{block, 0});
            return slot ? snapshots_[*slot]->rebuilds() : 0;
        }

        /// Number of host syncs triggered so far; at most one per (step, parity).
        std::size_t host_syncs() const
        {
            return host_syncs_;
        }

        /// A restored state can land on the same (step, parity) as a cached
        /// snapshot: the content changed while the key did not, so every tag and
        /// the sync mark must be dropped.
        void state_restored() override
        {
            for (auto &snapshot : snapshots_)
                snapshot->invalidate();
            host_synced_ = false;
        }

        /// Make sure the committed layer of the current (step, parity) is on the
        /// host; macro snapshots, kinetic energy and spectrum staging share this
        /// gate, so a step pays for at most one sync.
        void ensure_host_synced() const
        {
            const core::Index step = current_step();
            const int parity = current_parity();
            if (host_synced_ && step == host_sync_step_ && parity == host_sync_parity_)
                return;
            sync_host();
            host_sync_step_ = step;
            host_sync_parity_ = parity;
            host_synced_ = true;
            ++host_syncs_;
        }

      protected:
        explicit SnapshotServiceBase(std::vector<std::unique_ptr<SnapshotT>> snapshots)
            : snapshots_(std::move(snapshots))
        {
        }

        /// Flat snapshot index for an observer address; empty when the address
        /// has no macro field.  Representations with one distribution per block
        /// map block to itself; a representation with several distributions per
        /// block maps (block, distribution) to its own slot.
        virtual std::optional<std::size_t> slot_of(MacroRef where) const = 0;

        /// Step / parity of the committed layer, supplied by the representation.
        virtual core::Index current_step() const = 0;
        virtual int current_parity() const = 0;

        /// Publish the committed layer to the host (device representations).
        virtual void sync_host() const = 0;

        /// Fill one snapshot for the given step and then call
        /// `mark_slot(slot, step, parity)`; a failure must leave the tag
        /// cleared.
        virtual void rebuild_slot(std::size_t slot, core::Index step, int parity) const = 0;

        /// Fill every snapshot; used when a caller reads all blocks.
        void rebuild_all(core::Index step, int parity) const
        {
            for (std::size_t slot = 0; slot < snapshots_.size(); ++slot)
                rebuild_slot(slot, step, parity);
        }

        /// Rebuild every slot that does not carry the given (step, parity) tag.
        void ensure_all_tagged(core::Index step, int parity) const
        {
            for (std::size_t slot = 0; slot < snapshots_.size(); ++slot)
                if (!snapshots_[slot]->matches(step, parity))
                    rebuild_slot(slot, step, parity);
        }

        /// Tag one snapshot after a completed rebuild and count it.
        void mark_slot(std::size_t slot, core::Index step, int parity) const
        {
            snapshots_[slot]->mark(step, parity);
            ++slot_rebuilds_;
        }

        mutable std::vector<std::unique_ptr<SnapshotT>> snapshots_;
        mutable bool host_synced_ = false;
        mutable core::Index host_sync_step_ = 0;
        mutable int host_sync_parity_ = 0;
        mutable std::size_t host_syncs_ = 0;
        mutable std::size_t slot_rebuilds_ = 0;
    };

} // namespace opencal::observers
