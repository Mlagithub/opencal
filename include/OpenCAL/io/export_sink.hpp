#pragma once
// ============================================================================
//  export_sink.hpp — 生产者面向的产物交付入口
// ============================================================================
//
//  生产者只做三件事：staging（把数据拷成任务自有的字节）、拼最终路径、调用
//  publish。是否排队、走哪条通道、失败在什么时候暴露，全部由 sink 按产物
//  类别决定，调用方没有机会自行指定通道或策略。
//
//  两种受支持的执行模式，由「是否绑定执行器」显式选择，与线程数无关：
//    - 立即模式（未绑定，显式嵌入用法）：写入发生在调用线程，Fatal 失败在
//      publish 内抛出，NonFatal 只记 ERROR。适合没有执行器、希望当场知道
//      写盘结果的一次性调用（如单测或嵌入式装配）；生产运行总是绑定执行器，
//      不依赖这一分支。
//    - sink 模式（已绑定，含 IOThreads: 0）：写入可能仍在调用线程，但失败统一
//      由执行器的 drain() 上报，调用方只需在收尾检查一次结果。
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

namespace opencal::io
{

    /// 值语义的交付入口：内部只有一个执行器指针，不参与所有权。
    class ExportSink
    {
      public:
        /// 一组产物的句柄：由执行器分配，用于把成员与记录绑定到同一组。
        ///
        /// 只保留执行器分配的编号：步骤与组名登记在执行器侧，用于收尾摘要里
        /// 指出「哪一组的清单没写」，生产者不需要再持有第二份副本。
        struct Group
        {
            std::uint64_t id = 0;
        };

        ExportSink() = default;
        explicit ExportSink(AsyncExportQueue *queue) : queue_(queue)
        {
        }

        /// 是否绑定了执行器（即是否处于 sink 模式）。
        bool bound() const
        {
            return queue_ != nullptr;
        }

        // =========================================================================
        // Group publication
        // =========================================================================

        Group open_group(core::Index step, std::string name) const
        {
            Group group;
            if (queue_ != nullptr)
                group.id = queue_->open_group(step, std::move(name));
            return group;
        }

        /// 组成员：顺序无关，失败按成员自己的类别策略记账。
        void publish_member(const Group &group, StagedArtifact artifact) const
        {
            if (!artifact.commit)
                return;
            if (queue_ != nullptr)
            {
                queue_->submit_group_member(group.id, artifact);
                return;
            }
            deliver_now(artifact);
        }

        /// 组的记录（清单）：等本组全部成员提交后才写，成员失败则不写。
        void publish_record(const Group &group, StagedArtifact artifact) const
        {
            if (!artifact.commit)
                return;
            if (queue_ != nullptr)
            {
                queue_->submit_group_record(group.id, artifact);
                return;
            }
            deliver_now(artifact);
        }

        /// 封组：释放组状态。立即模式没有组状态，无需任何动作。
        void close_group(const Group &group) const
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
            if (queue_ != nullptr)
            {
                queue_->submit(artifact);
                return;
            }
            deliver_now(artifact);
        }

        /// 排空执行器；立即模式没有待办，直接成功。
        bool drain()
        {
            return queue_ != nullptr ? queue_->drain() : true;
        }

        /// 是否已有产物失败。
        ///
        /// 立即模式没有执行器可查：`Fatal` 失败已经在 `publish` 内抛出，`NonFatal`
        /// 失败只记一条 ERROR（该份产物作废、运行继续），因此这里恒为 false——
        /// 非致命失败的可见性由那条 ERROR 承担，不是由这个查询承担。
        bool failed() const
        {
            return queue_ != nullptr ? queue_->failed() : false;
        }

      private:
        /// 立即模式：显式嵌入用法，写入就在调用线程完成，失败当场处理。
        static void deliver_now(const StagedArtifact &artifact)
        {
            std::string detail;
            bool ok = false;
            try
            {
                ok = artifact.commit ? artifact.commit() : true;
            }
            catch (const std::exception &e)
            {
                detail = e.what();
            }
            catch (...)
            {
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

        struct Failure
        {
            ArtifactClass cls = ArtifactClass::SnapshotPiece;
            core::Index step = 0;
            std::string path;
            std::string detail;
        };

        /// 失败文案与执行器保持同一口径：类 + 步号 + 首个路径 + 原因。
        static std::string failure_text(const Failure &failure)
        {
            std::string text = artifact_class_name(failure.cls);
            text += " write failed at step ";
            text += std::to_string(static_cast<long long>(failure.step));
            if (!failure.path.empty())
            {
                text += " (";
                text += failure.path;
                text += ")";
            }
            if (!failure.detail.empty())
            {
                text += ": ";
                text += failure.detail;
            }
            return text;
        }

        AsyncExportQueue *queue_ = nullptr;
    };

} // namespace opencal::io
