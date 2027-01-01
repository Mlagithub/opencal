// ============================================================================
//  test_export_sink.cpp — 产物交付入口的契约
// ============================================================================
//
//  固定四件事：
//    1. 立即模式是显式嵌入用法：未绑定执行器时在调用线程写，致命失败当场抛；
//       生产运行总是绑定执行器，不依赖这个分支；
//    2. 绑定执行器后（IOThreads 0 / 1 / N 一样）失败一律留到 drain 上报；
//    3. 失败记录必须带类别、步号与首个路径；
//    4. 类别表是穷尽的：每一类都有策略与通道。

#include <OpenCAL/io/artifact.hpp>
#include <OpenCAL/io/async_export.hpp>
#include <OpenCAL/io/atomic_file.hpp>
#include <OpenCAL/io/export_sink.hpp>

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{

    using opencal::core::Index;
    using opencal::io::ArtifactClass;
    using opencal::io::AsyncExportQueue;
    using opencal::io::ExportSink;
    using opencal::io::FailurePolicy;
    using opencal::io::StagedArtifact;

    std::string make_temp_dir(const std::string &name)
    {
        auto dir = std::filesystem::temp_directory_path() / ("opencal_sink_" + name);
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
        return dir.string();
    }

    std::string read_text(const std::string &path)
    {
        std::ifstream in(path);
        return std::string{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    }

    StagedArtifact make_artifact(ArtifactClass cls, Index step, const std::string &path,
                                 std::function<bool()> commit, std::size_t bytes = 1024)
    {
        StagedArtifact artifact;
        artifact.cls = cls;
        artifact.step = step;
        if (!path.empty())
            artifact.paths.push_back(path);
        artifact.bytes = bytes;
        artifact.commit = std::move(commit);
        return artifact;
    }

    // ── 立即模式（显式嵌入用法）─────────────────────────────────────────

    TEST(ExportSink, ImmediateModeWritesFile)
    {
        const std::string dir = make_temp_dir("immediate");
        const std::string path = dir + "/field_step_0001.vti";

        ExportSink sink;
        EXPECT_FALSE(sink.bound());
        sink.publish(make_artifact(ArtifactClass::SnapshotPiece, 1, path,
                                   [path]()
                                   {
                                       std::ofstream out(path, std::ios::binary | std::ios::trunc);
                                       out << "<VTKFile/>";
                                       return static_cast<bool>(out);
                                   }));

        EXPECT_EQ(read_text(path), "<VTKFile/>");
        // 立即模式没有待办：drain 成功，失败已经在 publish 里处理过。
        EXPECT_TRUE(sink.drain());
        EXPECT_FALSE(sink.failed());
        std::filesystem::remove_all(dir);
    }

    TEST(ExportSink, ImmediateModeFatalThrows)
    {
        ExportSink sink;
        std::string message;
        try
        {
            sink.publish(make_artifact(ArtifactClass::SnapshotPiece, 42,
                                       "/nowhere/field_step_0042.vti", []() { return false; }));
            FAIL() << "fatal artifact must throw in immediate mode";
        }
        catch (const std::runtime_error &e)
        {
            message = e.what();
        }

        // 消息必须能定位：类别、步号、首个路径，与执行器 drain 的日志同构。
        EXPECT_NE(message.find("SnapshotPiece"), std::string::npos) << message;
        EXPECT_NE(message.find("42"), std::string::npos) << message;
        EXPECT_NE(message.find("/nowhere/field_step_0042.vti"), std::string::npos) << message;
    }

    TEST(ExportSink, ImmediateModeNonFatalKeepsGoing)
    {
        ExportSink sink;
        // 断点在类别表里是 NonFatal：失败只作废这一份，调用方继续。
        EXPECT_NO_THROW(
            sink.publish(make_artifact(ArtifactClass::Checkpoint, 7,
                                       "/nowhere/000000000007_r0.ckpt", []() { return false; })));
        EXPECT_TRUE(sink.drain());
        // 立即模式没有执行器可查，非致命失败只由那条 ERROR 承担可见性。
        EXPECT_FALSE(sink.failed());
    }

    TEST(ExportSink, ImmediateModeGroupWritesMembersAndRecord)
    {
        const std::string dir = make_temp_dir("immediate_group");
        const std::string piece = dir + "/field_step_0002.vti";
        const std::string record = dir + "/field_step_0002.pvti";

        ExportSink sink;
        const auto group = sink.open_group(2, "field");
        sink.publish_member(group, make_artifact(ArtifactClass::SnapshotPiece, 2, piece,
                                                 [piece]()
                                                 {
                                                     std::ofstream out(piece, std::ios::binary |
                                                                                  std::ios::trunc);
                                                     out << "<VTKFile/>";
                                                     return static_cast<bool>(out);
                                                 }));
        sink.publish_record(group, make_artifact(ArtifactClass::SnapshotManifest, 2, record,
                                                 [record]()
                                                 {
                                                     std::ofstream out(record, std::ios::binary |
                                                                                   std::ios::trunc);
                                                     out << "<PImageData/>";
                                                     return static_cast<bool>(out);
                                                 }));
        sink.close_group(group);

        // 立即模式没有组状态可等：成员与记录都已在调用线程落盘。
        EXPECT_EQ(read_text(piece), "<VTKFile/>");
        EXPECT_EQ(read_text(record), "<PImageData/>");
        EXPECT_TRUE(sink.drain());
        std::filesystem::remove_all(dir);
    }

    TEST(ExportSink, EmptyArtifactIsIgnored)
    {
        ExportSink sink;
        StagedArtifact empty;
        empty.cls = ArtifactClass::SnapshotPiece;
        empty.step = 3;
        EXPECT_NO_THROW(sink.publish(empty));
        EXPECT_FALSE(sink.failed());
    }

    // ── sink 模式：失败一律留到 drain ────────────────────────────────────

    TEST(ExportSink, BoundQueueDefersFailureToDrain)
    {
        for (int threads : {0, 1, 4})
        {
            AsyncExportQueue queue(threads, /*threshold_bytes=*/0);
            ExportSink sink(&queue);
            EXPECT_TRUE(sink.bound());

            // publish 的返回值不表示落盘成功：这里既不抛，也不在 publish 内报错。
            EXPECT_NO_THROW(sink.publish(make_artifact(ArtifactClass::AveragedField, 9,
                                                       "/nowhere/mean_velocity_r0.csv",
                                                       []() { return false; })));

            EXPECT_FALSE(sink.drain()) << "threads=" << threads;
            EXPECT_TRUE(sink.failed());
        }
    }

    TEST(ExportSink, InlineFailureIsReportedNotThrown)
    {
        // IOThreads: 0 属于 sink 模式：写在调用线程完成，但失败仍由 drain 上报。
        AsyncExportQueue queue(/*num_threads=*/0);
        ExportSink sink(&queue);

        EXPECT_NO_THROW(sink.publish(make_artifact(
            ArtifactClass::RunManifest, 0, "/nowhere/metadata.yaml", []() { return false; },
            /*bytes=*/1)));

        EXPECT_TRUE(queue.inline_tasks() == 1u);
        EXPECT_FALSE(sink.drain());
        EXPECT_TRUE(sink.failed());
        // 失败记录必须带类别与首个路径。
        EXPECT_EQ(queue.failure_class(), ArtifactClass::RunManifest);
        EXPECT_EQ(queue.failure_path(), "/nowhere/metadata.yaml");
    }

    TEST(ExportSink, QueueFailureCarriesClassStepAndPath)
    {
        AsyncExportQueue queue(1, /*threshold_bytes=*/64);
        ExportSink sink(&queue);
        sink.publish(make_artifact(
            ArtifactClass::SnapshotManifest, 77, "/nowhere/field_step_0077.pvti",
            []() { return false; }, /*bytes=*/4096));

        EXPECT_FALSE(sink.drain());
        EXPECT_EQ(queue.failure_class(), ArtifactClass::SnapshotManifest);
        EXPECT_EQ(queue.failure_step(), static_cast<Index>(77));
        EXPECT_EQ(queue.failure_path(), "/nowhere/field_step_0077.pvti");
    }

    // ── 类别表 ───────────────────────────────────────────────────────────

    TEST(ExportSink, PolicyTableIsTotal)
    {
        const std::vector<ArtifactClass> all{
            ArtifactClass::SnapshotPiece, ArtifactClass::SnapshotManifest,
            ArtifactClass::RunManifest,   ArtifactClass::Checkpoint,
            ArtifactClass::AveragedField, ArtifactClass::SpectrumAppend,
        };

        for (ArtifactClass cls : all)
        {
            SCOPED_TRACE(opencal::io::artifact_class_name(cls));
            // 类名必须存在，否则日志与异常消息无法定位。
            EXPECT_STRNE(opencal::io::artifact_class_name(cls), "UnknownArtifact");
            // 策略只有两种取值，这里断言的是「查表不落空」：断点之外都是 Fatal。
            const FailurePolicy policy = opencal::io::policy_of(cls);
            EXPECT_TRUE(policy == FailurePolicy::Fatal || policy == FailurePolicy::NonFatal);
            EXPECT_EQ(policy == FailurePolicy::NonFatal, cls == ArtifactClass::Checkpoint);
        }

        // 通道：追加型与清单必须保序，其余写互不相同的路径。
        EXPECT_TRUE(opencal::io::ordered_of(ArtifactClass::SpectrumAppend));
        EXPECT_TRUE(opencal::io::ordered_of(ArtifactClass::SnapshotManifest));
        EXPECT_FALSE(opencal::io::ordered_of(ArtifactClass::SnapshotPiece));
        EXPECT_FALSE(opencal::io::ordered_of(ArtifactClass::Checkpoint));
    }

    // ── 原子替换 ─────────────────────────────────────────────────────────

    TEST(ExportSink, AtomicReplaceLeavesNoTemporaryFile)
    {
        const std::string dir = make_temp_dir("atomic");
        const std::string path = dir + "/field_step_0001.vti";

        for (int i = 0; i < 1000; ++i)
        {
            const std::string body = "<VTKFile n=\"" + std::to_string(i) + "\"/>";
            ASSERT_TRUE(opencal::io::write_text_file_atomic(path, body));
            // 任何时刻读到的都是完整内容：要么上一次的、要么这一次的，不会是半份。
            EXPECT_EQ(read_text(path), body);
            EXPECT_FALSE(std::filesystem::exists(path + ".tmp"));
        }
        std::filesystem::remove_all(dir);
    }

    TEST(ExportSink, AtomicReplaceKeepsContentWhenDirectoryIsMissing)
    {
        // 目录不存在时必须显式失败，且不留下临时文件。
        const std::string missing = "/nowhere/missing/out.vti";
        EXPECT_FALSE(opencal::io::write_text_file_atomic(missing, "x"));
        EXPECT_FALSE(std::filesystem::exists(missing));
        EXPECT_FALSE(std::filesystem::exists(missing + ".tmp"));
    }

} // namespace
