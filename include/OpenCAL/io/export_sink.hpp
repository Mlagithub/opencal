#pragma once
// ============================================================================
//  export_sink.hpp — 生产者面向的产物交付入口
// ============================================================================
//
//  生产者只做三件事：staging（把数据拷成任务自有的字节）、拼最终路径、调用
//  publish。是否排队、走哪条通道、失败在什么时候暴露，全部由 sink 按产物
//  类别决定，调用方没有机会自行指定通道或策略。
//
//  两种执行模式，只由「是否绑定执行器」决定，与线程数无关：
//    - 立即模式（未绑定）：写入发生在调用线程，Fatal 失败在 publish 内抛出，
//      NonFatal 只记 ERROR；
//    - sink 模式（已绑定，含 IOThreads: 0）：写入可能仍在调用线程，但失败统一
//      由执行器的 drain() 上报。
//
//  publish 的返回不表示落盘成功，只表示「已受理」。

#include <OpenCAL/io/artifact.hpp>
#include <OpenCAL/io/async_export.hpp>
#include <OpenCAL/io/logger.hpp>

#include <cstdint>
#include <exception>
#include <stdexcept>
#include <string>
#include <utility>

namespace opencal::io {

/// 值语义的交付入口：内部只有一个执行器指针，不参与所有权。
class ExportSink {
public:
    /// 一组产物：成员先提交，记录（清单）最后提交。
    ///
    /// 句柄由执行器分配，避免同一 (step, 通道) 的两组互相串账。
    struct Group {
        std::uint64_t id = 0;
        core::Index step = 0;
        std::string name;
    };

    ExportSink() = default;
    explicit ExportSink(AsyncExportQueue* queue) : queue_(queue) {}

    /// 是否绑定了执行器（即是否处于 sink 模式）。
    bool bound() const { return queue_ != nullptr; }

    // =========================================================================
    // Group publication
    // =========================================================================

    Group open_group(core::Index step, std::string name) const
    {
        Group group;
        group.step = step;
        group.name = std::move(name);
        if (queue_ != nullptr)
            group.id = queue_->open_group(group.step, group.name);
        return group;
    }

    /// 组成员：顺序无关，失败按成员自己的类别策略记账。
    void publish_member(const Group& group, StagedArtifact artifact) const
    {
        if (!artifact.commit)
            return;
        if (queue_ != nullptr) {
            queue_->submit_group_member(group.id, artifact);
            return;
        }
        deliver_now(artifact);
    }

    /// 组的记录（清单）：等本组全部成员提交后才写，成员失败则不写。
    void publish_record(const Group& group, StagedArtifact artifact) const
    {
        if (!artifact.commit)
            return;
        if (queue_ != nullptr) {
            queue_->submit_group_record(group.id, artifact);
            return;
        }
        deliver_now(artifact);
    }

    /// 封组：释放组状态。立即模式下无需任何动作。
    void close_group(const Group& group) const
    {
        if (queue_ != nullptr)
            queue_->close_group(group.id);
    }

    // =========================================================================
    // Standalone publication
    // =========================================================================

    void publish(StagedArtifact artifact) const
    {
        if (!artifact.commit)
            return;
        if (queue_ != nullptr) {
            queue_->submit(artifact);
            return;
        }
        deliver_now(artifact);
    }

    /// 排空执行器；未绑定时没有待办，直接成功。
    bool drain()
    {
        return queue_ != nullptr ? queue_->drain() : true;
    }

    /// 是否已有产物失败；未绑定时立即模式已经把失败抛给调用方。
    bool failed() const
    {
        return queue_ != nullptr ? queue_->failed() : false;
    }

private:
    /// 立即模式：写入就在调用线程完成，失败当场处理。
    static void deliver_now(const StagedArtifact& artifact)
    {
        std::string detail;
        bool ok = false;
        try {
            ok = artifact.commit ? artifact.commit() : true;
        } catch (const std::exception& e) {
            detail = e.what();
        } catch (...) {
            detail = "unknown exception";
        }
        if (ok)
            return;

        Failure f;
        f.cls = artifact.cls;
        f.step = artifact.step;
        f.path = artifact.paths.empty() ? std::string{} : artifact.paths.front();
        f.detail = std::move(detail);
        const std::string text = failure_text(f);
        if (policy_of(artifact.cls) == FailurePolicy::Fatal)
            // 与执行器 drain 的日志同构，便于按同一前缀检索。
            throw std::runtime_error("AsyncExportQueue: " + text);
        OPENCAL_ERROR("AsyncExportQueue: ", text,
                      "; the affected artifact is discarded and the run "
                      "continues");
    }

    struct Failure {
        ArtifactClass cls = ArtifactClass::SnapshotPiece;
        core::Index step = 0;
        std::string path;
        std::string detail;
    };

    /// 失败文案与执行器保持同一口径：类 + 步号 + 首个路径 + 原因。
    static std::string failure_text(const Failure& failure)
    {
        std::string text = artifact_class_name(failure.cls);
        text += " write failed at step ";
        text += std::to_string(static_cast<long long>(failure.step));
        if (!failure.path.empty()) {
            text += " (";
            text += failure.path;
            text += ")";
        }
        if (!failure.detail.empty()) {
            text += ": ";
            text += failure.detail;
        }
        return text;
    }

    AsyncExportQueue* queue_ = nullptr;
};

} // namespace opencal::io
