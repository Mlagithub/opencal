#pragma once
// ============================================================================
//  artifact.hpp — 整文件产物的类别与失败策略表
// ============================================================================
//
//  生产者只描述「这是什么类产物」，通道与失败策略由这张表查出来。类别必须是
//  枚举而不是字符串：字符串拼错不会编译失败，验收里「哪些种类进了队列」就
//  失去意义；表是穷尽的，新增类别时编译器会提醒补全。

#include <OpenCAL/core/types.hpp>

#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace opencal::io
{

    /// 一份整文件产物的种类。
    ///
    /// 快照片与清单、运行元数据、断点、时间平均收尾、能谱追加，就是当前全部写整
    /// 文件的入口；逐点 CSV 不经此处。
    enum class ArtifactClass
    {
        /// 每块一个 `.vti`，写入互不相同的路径。
        SnapshotPiece,
        /// PVTI 清单：引用同一组快照片，必须晚于成员可见。
        SnapshotManifest,
        /// 运行元数据 `metadata.yaml`。
        RunManifest,
        /// 断点快照：可重算，失败只作废那一份。
        Checkpoint,
        /// 时间平均收尾（每块多个 CSV）。
        AveragedField,
        /// 能谱追加行：同一个文件按步追加。
        SpectrumAppend,
    };

    /// 产物失败后如何影响运行。
    enum class FailurePolicy
    {
        /// 该产物属于本次运行的交付物，丢失即视为运行失败。
        Fatal,
        /// 该产物有等价替代来源（可重算），作废后运行继续。
        NonFatal,
    };

    /// 类名，用于日志与异常消息，与枚举同名。
    inline const char *artifact_class_name(ArtifactClass cls)
    {
        switch (cls)
        {
        case ArtifactClass::SnapshotPiece:
            return "SnapshotPiece";
        case ArtifactClass::SnapshotManifest:
            return "SnapshotManifest";
        case ArtifactClass::RunManifest:
            return "RunManifest";
        case ArtifactClass::Checkpoint:
            return "Checkpoint";
        case ArtifactClass::AveragedField:
            return "AveragedField";
        case ArtifactClass::SpectrumAppend:
            return "SpectrumAppend";
        }
        return "UnknownArtifact";
    }

    /// 失败策略：正式输出与元数据致命，断点非致命。
    ///
    /// 判据是「丢失后能否重算」：断点可以在下一次运行里重新生成，其余产物要么是
    /// 本次运行唯一的交付物（快照、时间平均、能谱行），要么是后处理解析命名与
    /// 网格所必需的元数据。
    inline FailurePolicy policy_of(ArtifactClass cls)
    {
        return cls == ArtifactClass::Checkpoint ? FailurePolicy::NonFatal : FailurePolicy::Fatal;
    }

    /// 是否需要保序通道。
    ///
    /// 追加型产物（能谱行）必须按提交顺序执行，否则同一输入两次运行的文件不再
    /// 逐字节相同；清单也一样，它引用同组快照片，必须排在成员之后。其余整文件
    /// 产物写互不相同的路径，顺序无关。
    inline bool ordered_of(ArtifactClass cls)
    {
        return cls == ArtifactClass::SpectrumAppend || cls == ArtifactClass::SnapshotManifest;
    }

    /// 一次写盘请求。
    ///
    /// `paths` 是最终可见路径，首个路径用于失败定位；`bytes` 是常驻负载的估计值，
    /// 只参与阈值与背压；`commit` 是唯一真正写文件的闭包，只能写 `paths` 里的
    /// 文件，成功返回 true、失败返回 false（失败原因由写入方自己打印）。
    ///
    /// `commit` 不持有任何指向模拟缓冲区的视图：主线程必须在构造它之前把数据拷成
    /// 任务自有的字节。
    struct StagedArtifact
    {
        ArtifactClass cls = ArtifactClass::SnapshotPiece;
        core::Index step = 0;
        std::vector<std::string> paths;
        std::size_t bytes = 0;
        std::function<bool()> commit;
    };

    /// 拼一份交付请求。
    ///
    /// 六个生产点（快照片、清单、运行元数据、断点、时间平均、能谱）填的是同一组
    /// 字段；集中在这里可以保证没有哪一处漏掉类别或步号，否则失败策略与 drain
    /// 的定位信息会悄悄漂移。
    inline StagedArtifact staged_artifact(ArtifactClass cls, core::Index step,
                                          std::vector<std::string> paths, std::size_t bytes,
                                          std::function<bool()> commit)
    {
        StagedArtifact artifact;
        artifact.cls = cls;
        artifact.step = step;
        artifact.paths = std::move(paths);
        artifact.bytes = bytes;
        artifact.commit = std::move(commit);
        return artifact;
    }

    /// 拼一份「自有负载 + 写函数」的交付请求。
    ///
    /// staging 的负载必须由任务自己持有，不能捕获模拟缓冲区的视图；把负载放进
    /// `shared_ptr` 并让 `commit` 捕获它，是每处 staging 都一样的信封。集中到
    /// 这里可以保证四处写文件的任务只有写函数不同，负载生命周期与失败返回的
    /// 契约不会各自漂移。
    template <class Payload, class Writer>
    StagedArtifact staged_artifact_with(ArtifactClass cls, core::Index step,
                                        std::vector<std::string> paths, std::size_t bytes,
                                        std::shared_ptr<Payload> payload, Writer &&writer)
    {
        auto commit = [payload = std::move(payload),
                       writer = std::forward<Writer>(writer)]() -> bool
        { return writer(*payload); };
        return staged_artifact(cls, step, std::move(paths), bytes, std::move(commit));
    }

} // namespace opencal::io
