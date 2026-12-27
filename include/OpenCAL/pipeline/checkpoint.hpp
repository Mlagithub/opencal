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
#include <OpenCAL/io/state_codec.hpp>
#include <OpenCAL/io/export_sink.hpp>

#include <iosfwd>
#include <optional>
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
        /// Per-level clocks of a static hierarchy; empty for a uniform run.
        std::vector<core::LevelClock> level_clocks;
    };

    /// Directory snapshots are written to and restored from.  A relative
    /// `directory` is resolved under the run's output directory.
    std::string checkpoint_directory(const CheckpointSpec &spec,
                                     const std::string &output_dir);

    /**
     * @brief 把一份已经序列化好的快照字节发布到 `path`。
     *
     * 供后台写盘线程调用：只做「写临时文件 + 校验和 + 原子重命名」，不创建
     * 目录、不写日志、不读 MPI 状态。失败时删除临时文件并返回 false，目录里
     * 不会留下可被 restore 选中的残件。`path` 所在目录必须已经存在。
     */
    bool publish_staged_snapshot(const std::string &path,
                                 const std::vector<char> &body);

    /**
     * @brief Serialises one assembled simulation.
     *
     * `write` captures the clock passed at construction; `read` stores the
     * clock found in the file and leaves the caller to publish it.
     */
    class AssemblyCheckpointCodec final : public io::IStateCodec
    {
    public:
        AssemblyCheckpointCodec(SimulationAssembly &sim, core::Index step,
                                int parity);

        RepresentationKind representation() const override;

        io::StateHeader header() const override;
        void validate_header(const io::StateHeader &file) const override;
        void write_payload(io::StateSink &sink) const override;
        void read_payload(io::StateSource &source, const io::StateHeader &file,
                          bool apply) override;
        void apply_header(const io::StateHeader &file) override;
        std::optional<domain::AnyFieldView> field_snapshot() const override;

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
    void publish_restored_state(SimulationAssembly &sim, const CheckpointSummary &summary);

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

        /// 分布负载（PDF 分布或力矩两层）是快照的一半，读取前权威层必须
        /// 已在宿主：申报这项需求让 driver 在调度到本观察器前触发设备到
        /// 宿主同步；分布与力矩后端都把抓取回调接到各自的同步入口。
        bool needs_host_pdf() const override { return true; }

        /// 快照读的是分布函数与标量缓冲，从不读宏观场：命中步上不值得为它
        /// 做一次全网格宏观 D2H。
        bool needs_host_macro() const override { return false; }

    private:
        SimulationAssembly &sim_;
        CheckpointSpec spec_;
        std::string output_dir_;
        /// 断点交付入口：类别固定为 Checkpoint，失败只作废这一份。
        io::ExportSink sink_;
    };

} // namespace opencal::pipeline
