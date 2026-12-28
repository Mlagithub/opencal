#pragma once
// ============================================================================
//  checkpoint.hpp — representation-agnostic checkpoint file manager
// ============================================================================
//
//  The manager only knows where checkpoints live and how they are named.  The
//  bytes of a checkpoint — header, node payload, optional fields, checksum —
//  are written and read by an ICheckpointCodec bound to the state, so PDF and
//  moment runs share one retention/rotation policy.
//
//  File name: <dir>/<12-digit step>[_r<rank>].ckpt
//
//  Usage:
//    CheckpointManager ckpt("output/checkpoints");
//    PdfCheckpointCodec<L> codec(pdfs, macro, flags, time_step);
//    ckpt.save(time_step.step(), codec);
//    ckpt.restore(codec);

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/io/ICheckpointCodec.hpp>

#include <string>
#include <vector>

namespace opencal::io
{

    class CheckpointManager
    {
      public:
        /**
         * @param checkpoint_dir  Directory for checkpoint files.
         * @param keep_count      Number of recent checkpoints to retain (0 = keep all).
         */
        explicit CheckpointManager(std::string checkpoint_dir, int keep_count = 3);

        /// Write one checkpoint through `codec` at `step`.
        bool save(core::Index step, const ICheckpointCodec &codec);

        /// Write one checkpoint to an explicit path.  Callers that hand the write to a
        /// background thread resolve the path first: the rank suffix must be decided
        /// on the main thread, and the worker must not depend on MPI state.
        bool save_to_path(const std::string &filepath, core::Index step,
                          const ICheckpointCodec &codec);

        /// File a snapshot of `step` is stored in (rank suffix included).
        std::string path_for(core::Index step) const;

        /// Restore from the newest checkpoint in the directory.
        bool restore(ICheckpointCodec &codec);

        /// Restore from a specific checkpoint file.
        bool restore_from(const std::string &filepath, ICheckpointCodec &codec);

        /// List available checkpoint step numbers, sorted ascending.
        std::vector<core::Index> list() const;

        /// Delete published snapshots beyond `keep_count`; `keep_count == 0` keeps
        /// every snapshot. May run while snapshot writes are still in flight:
        /// temporary files use a different suffix, so only already-published files
        /// are considered, and the newest `keep_count` of them are always retained.
        /// Must not be called from a background write task.
        void cleanup();

        const std::string &dir() const
        {
            return dir_;
        }

      private:
        std::string dir_;
        int keep_count_;
    };

} // namespace opencal::io
