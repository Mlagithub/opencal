#pragma once
// ============================================================================
//  checkpoint.hpp — restart snapshots of a compiled simulation
// ============================================================================
//
//  A snapshot has to contain every buffer that the next step reads, so it is
//  built from the assembly instead of from one representation's view: the
//  distribution payloads, the macroscopic field, the force field, the scalar
//  fields the model advects and the flag field.  Nothing about the layout is
//  derived from YAML, so restoring validates node counts, direction counts and
//  field names against the freshly compiled assembly and refuses a mismatch
//  instead of resuming from a half-compatible file.
//
//  The step counter lives in the scheme, so a restore also publishes the
//  restored clock: a run that resumes at step N must not replay [0, N).

#include <OpenCAL/core/config.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/interfaces/IObserver.hpp>
#include <OpenCAL/io/ICheckpointCodec.hpp>

#include <iosfwd>
#include <string>
#include <vector>

namespace opencal
{
    struct SimulationAssembly;
}

namespace opencal::pipeline
{

    /// Where a resumed run continues.
    struct CheckpointSummary
    {
        core::Index step = 0;
        int parity = 0;
    };

    /// Directory snapshots are written to and restored from.  A relative
    /// `directory` is resolved under the run's output directory.
    std::string checkpoint_directory(const CheckpointSpec &spec,
                                     const std::string &output_dir);

    /**
     * @brief Serialises one assembled simulation.
     *
     * `write` captures the clock passed at construction; `read` stores the
     * clock found in the file and leaves the caller to publish it.
     */
    class AssemblyCheckpointCodec final : public io::ICheckpointCodec
    {
    public:
        AssemblyCheckpointCodec(SimulationAssembly &sim, core::Index step,
                                int parity);

        RepresentationKind representation() const override;

        void write(std::ostream &out) const override;
        void read(std::istream &in) override;

        /// 把整份快照（不含结尾校验和）序列化到内存。主线程调用：后台任务
        /// 只能持有这份拷贝，不能读模拟的活动缓冲区。
        void encode(std::vector<char> &body) const;

        const CheckpointSummary &summary() const { return summary_; }

    private:
        SimulationAssembly &sim_;
        CheckpointSummary summary_;
    };

    /// Write one snapshot; `false` means the file is unusable and already logged.
    bool save_checkpoint(SimulationAssembly &sim, core::Index step, int parity,
                         const CheckpointSpec &spec,
                         const std::string &output_dir);

    /// Drop snapshots beyond `spec.keep`.  Lists the checkpoint directory, so it
    /// must run after every queued snapshot write has been drained.
    void cleanup_checkpoints(const CheckpointSpec &spec,
                             const std::string &output_dir);

    /// Restore the newest snapshot.  Returns false when none exists or it does
    /// not match the compiled assembly.
    bool restore_checkpoint(SimulationAssembly &sim, const CheckpointSpec &spec,
                            const std::string &output_dir,
                            CheckpointSummary &summary);

    /// Copy restored host state to a device backend so the next step reads the
    /// snapshot instead of the freshly initialised device buffers.
    void publish_restored_state(SimulationAssembly &sim, core::Index step,
                                int parity);

    /**
     * @brief Periodic snapshot writer.
     *
     * Runs as an observer so the driver performs its device-to-host fetch
     * first; a save therefore sees the same state an output observer would.
     */
    class CheckpointObserver final : public core::IObserver
    {
    public:
        CheckpointObserver(SimulationAssembly &sim, CheckpointSpec spec,
                           std::string output_dir);

        core::Index interval() const override { return spec_.interval; }
        void set_interval(core::Index interval) override
        {
            if (interval > 0)
                spec_.interval = interval;
        }

        bool should_execute(core::Index step) const override;

        void process(core::Index step, int parity) const override;

        /// The PDF payload is half of a snapshot, so the state must be host
        /// resident before process() reads it.
        bool needs_host_pdf() const override { return true; }

    private:
        SimulationAssembly &sim_;
        CheckpointSpec spec_;
        std::string output_dir_;
    };

} // namespace opencal::pipeline
