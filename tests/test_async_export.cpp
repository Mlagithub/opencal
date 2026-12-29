// ============================================================================
//  test_async_export.cpp — 后台写盘队列、VTI staging 与能谱计算
// ============================================================================
//
//  这些用例固定住三件事：
//    1. 队列只在负载超过阈值时才真的排队，失败必须被 drain() 报告；
//    2. 预先拷出的 VTI 快照与写入器直接写出的文件逐字节相同；
//    3. 能谱的数值只依赖拷出的速度分量，与直接在视图上算完全一致。

#include <OpenCAL/domain/any_field_view.hpp>
#include <OpenCAL/domain/macro_field_view.hpp>
#include <OpenCAL/io/artifact.hpp>
#include <OpenCAL/io/async_export.hpp>
#include <OpenCAL/io/vtk_xml.hpp>
#include <OpenCAL/observers/sampling.hpp>

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace
{

    using opencal::core::Index;
    using opencal::core::real_t;

    std::string make_temp_dir(const std::string &name)
    {
        auto dir = std::filesystem::temp_directory_path() / ("opencal_async_" + name);
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
        return dir.string();
    }

    std::string read_file(const std::string &path)
    {
        // 文本模式读：队列任务与观察器都用文本 ofstream 写文件，Windows 下换行
        // 落盘为 CRLF；比较的是文本内容，不是磁盘编码。
        std::ifstream in(path);
        std::ostringstream buffer;
        buffer << in.rdbuf();
        return buffer.str();
    }

    void write_file(const std::string &path, const std::string &text)
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out << text;
    }

    /// 执行器只接受「已分类的产物」：测试也按同一契约构造，避免复刻一套旁路。
    opencal::io::StagedArtifact artifact_of(opencal::io::ArtifactClass cls, Index step,
                                            std::size_t bytes, std::string path,
                                            std::function<bool()> commit)
    {
        opencal::io::StagedArtifact artifact;
        artifact.cls = cls;
        artifact.step = step;
        artifact.bytes = bytes;
        if (!path.empty())
            artifact.paths.push_back(std::move(path));
        artifact.commit = std::move(commit);
        return artifact;
    }

    TEST(AsyncExportQueue, QueuesLargePayloadsAndWritesEveryFile)
    {
        const std::string dir = make_temp_dir("queue");
        {
            opencal::io::AsyncExportQueue queue(1, /*threshold_bytes=*/64);
            for (int i = 0; i < 3; ++i)
            {
                const std::string path = dir + "/task_" + std::to_string(i) + ".txt";
                queue.submit(artifact_of(opencal::io::ArtifactClass::SnapshotPiece,
                                         static_cast<Index>(i),
                                         /*bytes=*/1024, path,
                                         [path, i]()
                                         {
                                             write_file(path, "task " + std::to_string(i));
                                             return true;
                                         }));
            }

            EXPECT_EQ(queue.drain(), true);
            EXPECT_EQ(queue.queued_tasks(), 3u);
            EXPECT_EQ(queue.executed_tasks(), 3u);
            EXPECT_EQ(queue.inline_tasks(), 0u);
        }

        for (int i = 0; i < 3; ++i)
        {
            EXPECT_EQ(read_file(dir + "/task_" + std::to_string(i) + ".txt"),
                      "task " + std::to_string(i));
        }
        std::filesystem::remove_all(dir);
    }

    TEST(AsyncExportQueue, SmallPayloadsStaySynchronous)
    {
        const std::string dir = make_temp_dir("small");
        opencal::io::AsyncExportQueue queue(1, /*threshold_bytes=*/1024);
        const std::string path = dir + "/small.csv";

        queue.submit(artifact_of(opencal::io::ArtifactClass::SnapshotPiece, 4,
                                 /*bytes=*/16, path,
                                 [path]()
                                 {
                                     write_file(path, "Step,V\n4,1\n");
                                     return true;
                                 }));

        // 提交即完成：不排队，也就没有后台任务；阈值以下只统计同步写的字节数。
        EXPECT_EQ(queue.queued_tasks(), 0u);
        EXPECT_EQ(queue.inline_tasks(), 1u);
        EXPECT_EQ(queue.inline_bytes(), 16u);
        EXPECT_EQ(queue.drain(), true);
        EXPECT_EQ(read_file(path), "Step,V\n4,1\n");
        std::filesystem::remove_all(dir);
    }

    TEST(AsyncExportQueue, QueuedKindsAreAccounted)
    {
        // 入队的产物必须按类别计数：否则「哪些整文件产物走了异步通道」在审计里
        // 会整类消失，只剩 synchronous kinds。
        const std::string dir = make_temp_dir("queued_kinds");
        std::filesystem::create_directories(dir);
        opencal::io::AsyncExportQueue queue(1, /*threshold_bytes=*/0);

        queue.submit(artifact_of(opencal::io::ArtifactClass::SnapshotPiece, 10,
                                 /*bytes=*/4096, dir + "/a.vti", []() { return true; }));
        queue.submit(artifact_of(opencal::io::ArtifactClass::Checkpoint, 20,
                                 /*bytes=*/4096, dir + "/b.ckpt", []() { return true; }));
        ASSERT_TRUE(queue.drain());

        const auto queued = queue.queued_kinds();
        EXPECT_EQ(queued.count(opencal::io::ArtifactClass::SnapshotPiece), 1u);
        EXPECT_EQ(queued.count(opencal::io::ArtifactClass::Checkpoint), 1u);
        EXPECT_EQ(queued.at(opencal::io::ArtifactClass::SnapshotPiece), 1u);
        EXPECT_EQ(queued.at(opencal::io::ArtifactClass::Checkpoint), 1u);
        // 阈值 0 表示全部入队：同步侧应当没有记账。
        EXPECT_TRUE(queue.inline_kinds().empty());
        EXPECT_EQ(queue.queued_tasks(), 2u);

        // 小负载留在调用线程，同样要按类别记账；两本账不能互相覆盖。
        // 取普通通道的类别：保序通道（能谱追加）不看阈值，一定入队。
        opencal::io::AsyncExportQueue small(1, /*threshold_bytes=*/64);
        small.submit(artifact_of(opencal::io::ArtifactClass::SnapshotPiece, 30,
                                 /*bytes=*/16, dir + "/c.vti", []() { return true; }));
        ASSERT_TRUE(small.drain());
        EXPECT_EQ(small.inline_kinds().at(opencal::io::ArtifactClass::SnapshotPiece), 1u);
        EXPECT_TRUE(small.queued_kinds().empty());

        std::filesystem::remove_all(dir);
    }

    TEST(AsyncExportQueue, FailureIsReportedWithItsStep)
    {
        opencal::io::AsyncExportQueue queue(1, /*threshold_bytes=*/64);
        queue.submit(artifact_of(opencal::io::ArtifactClass::SnapshotPiece, 320,
                                 /*bytes=*/4096, "/out/field_step_0320.vti",
                                 []() { return false; }));

        EXPECT_FALSE(queue.drain());
        EXPECT_TRUE(queue.failed());
        EXPECT_EQ(queue.failure_step(), static_cast<Index>(320));
        // 失败记录必须带类别与首个路径：只有步号无法定位是哪一份产物。
        EXPECT_EQ(queue.failure_class(), opencal::io::ArtifactClass::SnapshotPiece);
        EXPECT_EQ(queue.failure_path(), "/out/field_step_0320.vti");

        // 后续失败不覆盖首个根因。
        queue.submit(artifact_of(opencal::io::ArtifactClass::SnapshotPiece, 640,
                                 /*bytes=*/4096, "/out/second.vti", []() { return false; }));
        EXPECT_FALSE(queue.drain());
        EXPECT_EQ(queue.failure_step(), static_cast<Index>(320));
        EXPECT_EQ(queue.failure_path(), "/out/field_step_0320.vti");
    }

    TEST(AsyncExportQueue, ThrownTaskIsRecordedWithItsClass)
    {
        opencal::io::AsyncExportQueue queue(1, /*threshold_bytes=*/64);
        queue.submit(artifact_of(opencal::io::ArtifactClass::AveragedField, 90,
                                 /*bytes=*/4096, "/out/mean_velocity_r0.csv",
                                 []() -> bool { throw std::runtime_error("disk full"); }));

        // 抛异常与返回 false 是同一条失败路径：写入方用哪一种都不影响记账。
        EXPECT_FALSE(queue.drain());
        EXPECT_EQ(queue.failure_class(), opencal::io::ArtifactClass::AveragedField);
        EXPECT_EQ(queue.failure_detail(), "disk full");
    }

    TEST(AsyncExportQueue, UndrainedQueueLogsLostFailure)
    {
        auto &lost = opencal::io::AsyncExportQueue::lost_failure_reports();
        const auto before = lost.load();
        {
            opencal::io::AsyncExportQueue queue(1, /*threshold_bytes=*/64);
            queue.submit(artifact_of(opencal::io::ArtifactClass::SnapshotPiece, 5,
                                     /*bytes=*/4096, "/out/lost.vti", []() { return false; }));
            // 等任务真正执行完：失败已经记账，但没人 drain。
            // 有界自旋：任务没跑起来时用失败代替无限等待。
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
            while (queue.executed_tasks() == 0 && std::chrono::steady_clock::now() < deadline)
                std::this_thread::yield();
            ASSERT_TRUE(queue.executed_tasks() > 0);
        }
        // 析构时把「失败从未上报」留成可观测的事实，而不是静默丢弃。
        EXPECT_EQ(lost.load(), before + 1);
    }

    TEST(AsyncExportQueue, ZeroThreadsRunsEverythingInTheCaller)
    {
        const std::string dir = make_temp_dir("sync_mode");
        opencal::io::AsyncExportQueue queue(/*num_threads=*/0);
        EXPECT_FALSE(queue.asynchronous());

        const std::string path = dir + "/sync.txt";
        queue.submit(artifact_of(opencal::io::ArtifactClass::SnapshotPiece, 7,
                                 /*bytes=*/1u << 20, path,
                                 [path]()
                                 {
                                     write_file(path, "sync");
                                     return true;
                                 }));

        EXPECT_EQ(queue.queued_tasks(), 0u);
        EXPECT_EQ(queue.inline_tasks(), 1u);
        EXPECT_EQ(queue.inline_bytes(), 1u << 20);
        EXPECT_EQ(read_file(path), "sync");
        std::filesystem::remove_all(dir);
    }

    TEST(AsyncExportQueue, OrderedLaneKeepsSubmissionOrder)
    {
        const std::string dir = make_temp_dir("ordered");
        const std::string path = dir + "/spectrum.csv";
        {
            // 多线程队列里，保序通道仍必须按提交顺序写同一个文件。
            opencal::io::AsyncExportQueue queue(4, /*threshold_bytes=*/16);
            for (int step = 1; step <= 8; ++step)
            {
                queue.submit(artifact_of(opencal::io::ArtifactClass::SpectrumAppend,
                                         static_cast<Index>(step), /*bytes=*/4096, path,
                                         [path, step]()
                                         {
                                             std::ofstream out(path, std::ios::app);
                                             out << step << "\n";
                                             return static_cast<bool>(out);
                                         }));
            }
            EXPECT_EQ(queue.drain(), true);
        }

        std::string expected;
        for (int step = 1; step <= 8; ++step)
            expected += std::to_string(step) + "\n";
        EXPECT_EQ(read_file(path), expected);
        std::filesystem::remove_all(dir);
    }

    TEST(AsyncExportQueue, PendingByteBudgetFallsBackToTheCaller)
    {
        const std::string dir = make_temp_dir("budget");
        // 上限只容得下一份 staging：第二份提交时必须在调用线程执行，否则多份
        // staging 会同时驻留，快照间隔调小时内存就没有边界。
        opencal::io::AsyncExportQueue queue(1, /*threshold_bytes=*/1,
                                            /*max_pending_bytes=*/4096);

        // 第一份任务卡在后台，保证它占着的字节不会在后续提交前被归还。
        std::mutex gate_mutex;
        std::condition_variable gate;
        bool released = false;
        std::atomic<bool> started{false};
        const std::string first = dir + "/first.txt";
        queue.submit(artifact_of(opencal::io::ArtifactClass::SnapshotPiece, 1,
                                 /*bytes=*/4096, first,
                                 [&, first]()
                                 {
                                     {
                                         std::unique_lock<std::mutex> lock(gate_mutex);
                                         started = true;
                                         gate.notify_all();
                                         gate.wait(lock, [&] { return released; });
                                     }
                                     write_file(first, "first");
                                     return true;
                                 }));

        {
            std::unique_lock<std::mutex> lock(gate_mutex);
            // 有界等待：屏障真的死锁时 10s 内失败，而不是把 CI 挂死。
            ASSERT_TRUE(
                gate.wait_for(lock, std::chrono::seconds(10), [&] { return started.load(); }));
        }

        for (int i = 0; i < 3; ++i)
        {
            const std::string path = dir + "/overflow_" + std::to_string(i) + ".txt";
            queue.submit(artifact_of(opencal::io::ArtifactClass::SnapshotPiece,
                                     static_cast<Index>(10 + i), /*bytes=*/4096, path,
                                     [path, i]()
                                     {
                                         write_file(path, "overflow " + std::to_string(i));
                                         return true;
                                     }));
        }

        {
            std::lock_guard<std::mutex> lock(gate_mutex);
            released = true;
        }
        gate.notify_all();

        EXPECT_EQ(queue.drain(), true);
        EXPECT_EQ(queue.queued_tasks(), 1u);
        EXPECT_EQ(queue.inline_tasks(), 3u);
        EXPECT_EQ(queue.inline_bytes(), 3u * 4096u);
        EXPECT_EQ(queue.pending_bytes(), 0u);

        EXPECT_EQ(read_file(first), "first");
        for (int i = 0; i < 3; ++i)
        {
            EXPECT_EQ(read_file(dir + "/overflow_" + std::to_string(i) + ".txt"),
                      "overflow " + std::to_string(i));
        }
        std::filesystem::remove_all(dir);
    }

    TEST(AsyncExportQueue, OrderedLaneRespectsTheUnifiedByteBudget)
    {
        const std::string dir = make_temp_dir("ordered_budget");
        std::filesystem::create_directories(dir);
        const std::string path = dir + "/spectrum.csv";

        opencal::io::AsyncExportQueue queue(2, /*threshold_bytes=*/1,
                                            /*max_pending_bytes=*/4096);

        // The first ordered task holds the ordered worker and occupies the
        // whole budget.
        std::mutex gate_mutex;
        std::condition_variable gate;
        bool released = false;
        std::atomic<bool> started{false};
        queue.submit(artifact_of(opencal::io::ArtifactClass::SpectrumAppend, 1,
                                 /*bytes=*/4096, path,
                                 [&]()
                                 {
                                     {
                                         std::unique_lock<std::mutex> lock(gate_mutex);
                                         started = true;
                                         gate.notify_all();
                                         gate.wait(lock, [&] { return released; });
                                     }
                                     std::ofstream out(path, std::ios::app);
                                     out << "1\n";
                                     return static_cast<bool>(out);
                                 }));
        {
            std::unique_lock<std::mutex> lock(gate_mutex);
            ASSERT_TRUE(
                gate.wait_for(lock, std::chrono::seconds(10), [&] { return started.load(); }));
        }

        // The second ordered task cannot run inline (that would reorder the
        // file), so it must wait for budget headroom instead of growing the
        // staging memory past the limit.
        std::atomic<bool> second_submitted{false};
        std::thread submitter(
            [&]()
            {
                queue.submit(artifact_of(opencal::io::ArtifactClass::SpectrumAppend, 2,
                                         /*bytes=*/4096, path,
                                         [path]()
                                         {
                                             std::ofstream out(path, std::ios::app);
                                             out << "2\n";
                                             return static_cast<bool>(out);
                                         }));
                second_submitted = true;
            });

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(200);
        while (!second_submitted.load() && std::chrono::steady_clock::now() < deadline)
            std::this_thread::yield();
        EXPECT_FALSE(second_submitted.load());
        EXPECT_LE(queue.pending_bytes(), 4096u);

        {
            std::lock_guard<std::mutex> lock(gate_mutex);
            released = true;
        }
        gate.notify_all();
        submitter.join();

        EXPECT_EQ(queue.drain(), true);
        EXPECT_EQ(queue.inline_tasks(), 0u);
        EXPECT_EQ(queue.queued_tasks(), 2u);
        EXPECT_EQ(queue.pending_bytes(), 0u);
        EXPECT_EQ(read_file(path), "1\n2\n");
        EXPECT_EQ(queue.dropped_tasks(), 0u);
        std::filesystem::remove_all(dir);
    }

    TEST(AsyncExportQueue, SingleThreadOrderedLaneHonoursBudgetWithoutDeadlock)
    {
        const std::string dir = make_temp_dir("ordered_budget_single");
        std::filesystem::create_directories(dir);
        const std::string path = dir + "/spectrum.csv";

        // One worker serves the ordered lane; ordinary tasks fall back to the
        // same FIFO.  A blocked first task must still let the queue finish
        // once the gate opens, and the budget wait must not deadlock the
        // submitting thread.
        opencal::io::AsyncExportQueue queue(1, /*threshold_bytes=*/1,
                                            /*max_pending_bytes=*/2048);

        std::mutex gate_mutex;
        std::condition_variable gate;
        bool released = false;
        std::atomic<bool> started{false};
        queue.submit(artifact_of(opencal::io::ArtifactClass::SpectrumAppend, 1,
                                 /*bytes=*/2048, path,
                                 [&]()
                                 {
                                     {
                                         std::unique_lock<std::mutex> lock(gate_mutex);
                                         started = true;
                                         gate.notify_all();
                                         gate.wait(lock, [&] { return released; });
                                     }
                                     std::ofstream out(path, std::ios::app);
                                     out << "1\n";
                                     return static_cast<bool>(out);
                                 }));
        {
            std::unique_lock<std::mutex> lock(gate_mutex);
            ASSERT_TRUE(
                gate.wait_for(lock, std::chrono::seconds(10), [&] { return started.load(); }));
        }

        // A second ordered task waits for budget; a third (ordinary) task is
        // small enough to stay in the caller.
        std::atomic<bool> second_submitted{false};
        std::thread submitter(
            [&]()
            {
                queue.submit(artifact_of(opencal::io::ArtifactClass::SpectrumAppend, 2,
                                         /*bytes=*/2048, path,
                                         [path]()
                                         {
                                             std::ofstream out(path, std::ios::app);
                                             out << "2\n";
                                             return static_cast<bool>(out);
                                         }));
                second_submitted = true;
            });
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(200);
        while (!second_submitted.load() && std::chrono::steady_clock::now() < deadline)
            std::this_thread::yield();
        EXPECT_FALSE(second_submitted.load());
        {
            std::lock_guard<std::mutex> lock(gate_mutex);
            released = true;
        }
        gate.notify_all();
        submitter.join();

        EXPECT_TRUE(queue.drain());
        EXPECT_EQ(queue.queued_tasks(), 2u);
        EXPECT_EQ(queue.inline_tasks(), 0u);
        EXPECT_EQ(queue.pending_bytes(), 0u);
        EXPECT_EQ(queue.dropped_tasks(), 0u);
        EXPECT_EQ(read_file(path), "1\n2\n");
        std::filesystem::remove_all(dir);
    }

    TEST(AsyncExportQueue, NonFatalFailureKeepsTheRunGoing)
    {
        opencal::io::AsyncExportQueue queue(1, /*threshold_bytes=*/64);
        // 断点类产物在表里固定为 NonFatal：失败只作废那一份，运行继续。
        queue.submit(artifact_of(opencal::io::ArtifactClass::Checkpoint, 120,
                                 /*bytes=*/4096, "/out/000000000120_r0.ckpt",
                                 []() { return false; }));

        // 非致命失败只作废那一份输出：drain 仍然返回 true，但失败被记录。
        EXPECT_EQ(queue.drain(), true);
        EXPECT_TRUE(queue.failed());
        EXPECT_EQ(queue.failure_step(), static_cast<Index>(120));
        EXPECT_EQ(queue.failure_class(), opencal::io::ArtifactClass::Checkpoint);
    }

    // ── 组：成员先写，清单最后 ────────────────────────────────────────────

    TEST(AsyncExportQueue, GroupRecordWaitsForMembers)
    {
        const std::string dir = make_temp_dir("group_barrier");
        std::filesystem::create_directories(dir);
        const std::string record_path = dir + "/field_step_0010.pvti";

        opencal::io::AsyncExportQueue queue(2, /*threshold_bytes=*/0);
        const auto gid = queue.open_group(10, "field");

        std::mutex gate_mutex;
        std::condition_variable gate;
        bool released = false;
        std::atomic<bool> member_started{false};
        std::atomic<bool> record_written{false};

        queue.submit_group_member(
            gid, artifact_of(opencal::io::ArtifactClass::SnapshotPiece, 10, /*bytes=*/4096,
                             dir + "/field_step_0010_r0_b0.vti",
                             [&]()
                             {
                                 {
                                     std::unique_lock<std::mutex> lock(gate_mutex);
                                     member_started = true;
                                     gate.notify_all();
                                     gate.wait(lock, [&] { return released; });
                                 }
                                 write_file(dir + "/field_step_0010_r0_b0.vti", "piece");
                                 return true;
                             }));

        queue.submit_group_record(gid, artifact_of(opencal::io::ArtifactClass::SnapshotManifest, 10,
                                                   /*bytes=*/128, record_path,
                                                   [&]()
                                                   {
                                                       record_written = true;
                                                       write_file(record_path, "<pvti/>");
                                                       return true;
                                                   }));
        queue.close_group(gid);

        {
            std::unique_lock<std::mutex> lock(gate_mutex);
            ASSERT_TRUE(gate.wait_for(lock, std::chrono::seconds(10),
                                      [&] { return member_started.load(); }));
        }
        // 成员还卡着时，清单不能已经出现：读方因此不会拿到「清单先于数据」。
        EXPECT_FALSE(std::filesystem::exists(record_path));
        EXPECT_FALSE(record_written.load());

        {
            std::lock_guard<std::mutex> lock(gate_mutex);
            released = true;
        }
        gate.notify_all();

        EXPECT_TRUE(queue.drain());
        EXPECT_TRUE(record_written.load());
        EXPECT_TRUE(std::filesystem::exists(record_path));
        // 组状态在成员与清单都结束后回收，长跑不会按步累积。
        EXPECT_EQ(queue.open_group_count(), 0u);
        std::filesystem::remove_all(dir);
    }

    TEST(AsyncExportQueue, GroupRecordSkippedWhenMemberFails)
    {
        const std::string dir = make_temp_dir("group_fail");
        std::filesystem::create_directories(dir);
        const std::string record_path = dir + "/field_step_0010.pvti";

        opencal::io::AsyncExportQueue queue(2, /*threshold_bytes=*/0);
        const auto gid = queue.open_group(10, "field");
        queue.submit_group_member(
            gid, artifact_of(opencal::io::ArtifactClass::SnapshotPiece, 10, /*bytes=*/4096,
                             dir + "/field_step_0010_r0_b0.vti", []() { return false; }));
        queue.submit_group_record(gid, artifact_of(opencal::io::ArtifactClass::SnapshotManifest, 10,
                                                   /*bytes=*/128, record_path,
                                                   [&]()
                                                   {
                                                       write_file(record_path, "<pvti/>");
                                                       return true;
                                                   }));
        queue.close_group(gid);

        // 成员失败让运行失败；引用缺失分片的清单比没有清单更糟，因此不写。
        EXPECT_FALSE(queue.drain());
        EXPECT_FALSE(std::filesystem::exists(record_path));
        EXPECT_EQ(queue.open_group_count(), 0u);
        std::filesystem::remove_all(dir);
    }

    TEST(AsyncExportQueue, GroupBarrierDoesNotDeadlockWithOneOrFourThreads)
    {
        for (int threads : {1, 4})
        {
            const std::string dir = make_temp_dir("group_deadlock_" + std::to_string(threads));
            std::filesystem::create_directories(dir);
            opencal::io::AsyncExportQueue queue(threads, /*threshold_bytes=*/0);
            const auto gid = queue.open_group(1, "field");
            for (int i = 0; i < 4; ++i)
            {
                const std::string path = dir + "/p" + std::to_string(i) + ".vti";
                queue.submit_group_member(gid,
                                          artifact_of(opencal::io::ArtifactClass::SnapshotPiece, 1,
                                                      /*bytes=*/1024, path,
                                                      [path]()
                                                      {
                                                          write_file(path, "piece");
                                                          return true;
                                                      }));
            }
            queue.submit_group_record(gid, artifact_of(opencal::io::ArtifactClass::SnapshotManifest,
                                                       1, /*bytes=*/64, dir + "/m.pvti",
                                                       [dir]()
                                                       {
                                                           write_file(dir + "/m.pvti", "<pvti/>");
                                                           return true;
                                                       }));
            queue.close_group(gid);

            // 1 线程时成员与清单同通道 FIFO，等待必须立即满足；多线程时成员
            // 在池里并行，保序线程阻塞不影响它们推进。
            EXPECT_TRUE(queue.drain()) << "threads=" << threads;
            EXPECT_TRUE(std::filesystem::exists(dir + "/m.pvti"));
            std::filesystem::remove_all(dir);
        }
    }

    // ── VTI staging ──────────────────────────────────────────────────────

    struct TestField
    {
        std::vector<real_t> rho, ux, uy, uz;

        TestField(Index nodes) : rho(nodes, 1.0), ux(nodes, 0.0), uy(nodes, 0.0), uz(nodes, 0.0)
        {
        }

        Index num_nodes() const
        {
            return rho.size();
        }
        static int num_components()
        {
            return 4;
        }
        const real_t *component_data(int c) const
        {
            switch (c)
            {
            case 0:
                return rho.data();
            case 1:
                return ux.data();
            case 2:
                return uy.data();
            default:
                return uz.data();
            }
        }
        static const char *component_name(int c)
        {
            static const char *names[] = {"rho", "ux", "uy", "uz"};
            return names[c];
        }
        static int num_vec_groups()
        {
            return 1;
        }
        opencal::domain::VecGroupInfo vec_group(int) const
        {
            return opencal::domain::VecGroupInfo{"Velocity", 1, 2, 3};
        }
    };

    // ── VTI 解码：独立还原 base64 与大端 payload，用来验证文件内容本身 ──

    int base64_digit(char c)
    {
        if (c >= 'A' && c <= 'Z')
            return c - 'A';
        if (c >= 'a' && c <= 'z')
            return c - 'a' + 26;
        if (c >= '0' && c <= '9')
            return c - '0' + 52;
        if (c == '+')
            return 62;
        if (c == '/')
            return 63;
        return -1; // '=' 与空白
    }

    std::vector<unsigned char> base64_decode(const std::string &in)
    {
        std::vector<unsigned char> out;
        int buffer = 0;
        int bits = 0;
        for (char c : in)
        {
            const int v = base64_digit(c);
            if (v < 0)
                continue;
            buffer = (buffer << 6) | v;
            bits += 6;
            if (bits >= 8)
            {
                bits -= 8;
                out.push_back(static_cast<unsigned char>((buffer >> bits) & 0xFF));
            }
        }
        return out;
    }

    std::string array_payload(const std::string &text, const std::string &name)
    {
        const std::string key = "Name=\"" + name + "\"";
        const auto at = text.find(key);
        if (at == std::string::npos)
            return {};
        const auto open = text.find('>', at);
        if (open == std::string::npos)
            return {};
        auto close = text.find("</DataArray>", open);
        if (close == std::string::npos)
            return {};
        std::string payload = text.substr(open + 1, close - open - 1);
        while (!payload.empty() &&
               (payload.back() == '\n' || payload.back() == '\r' || payload.back() == ' '))
            payload.pop_back();
        return payload;
    }

    std::vector<real_t> decode_array(const std::string &text, const std::string &name,
                                     std::size_t expected_values)
    {
        const auto bytes = base64_decode(array_payload(text, name));
        EXPECT_GE(bytes.size(), 4u) << name;
        if (bytes.size() < 4)
            return {};

        const std::uint32_t nbytes = (static_cast<std::uint32_t>(bytes[0]) << 24) |
                                     (static_cast<std::uint32_t>(bytes[1]) << 16) |
                                     (static_cast<std::uint32_t>(bytes[2]) << 8) |
                                     static_cast<std::uint32_t>(bytes[3]);
        EXPECT_EQ(nbytes, expected_values * sizeof(real_t)) << name;

        std::vector<real_t> values(expected_values, real_t{0});
        const std::size_t width = sizeof(real_t);
        for (std::size_t i = 0; i < expected_values; ++i)
        {
            const unsigned char *p = bytes.data() + 4 + i * width;
            if (width == 4)
            {
                const std::uint32_t raw = (static_cast<std::uint32_t>(p[0]) << 24) |
                                          (static_cast<std::uint32_t>(p[1]) << 16) |
                                          (static_cast<std::uint32_t>(p[2]) << 8) |
                                          static_cast<std::uint32_t>(p[3]);
                std::memcpy(&values[i], &raw, 4);
            }
            else
            {
                std::uint64_t raw = 0;
                for (std::size_t b = 0; b < 8; ++b)
                    raw = (raw << 8) | p[b];
                std::memcpy(&values[i], &raw, 8);
            }
        }
        return values;
    }

    TEST(VtiSnapshot, PreStagedSnapshotMatchesDirectWrite)
    {
        constexpr Index NX = 3, NY = 2, NZ = 1;
        TestField field(NX * NY * NZ);
        for (Index i = 0; i < field.num_nodes(); ++i)
        {
            field.rho[i] = 1.0 + 0.25 * static_cast<real_t>(i);
            field.ux[i] = 0.01 * static_cast<real_t>(i);
            field.uy[i] = -0.02 * static_cast<real_t>(i);
            field.uz[i] = 0.03 * static_cast<real_t>(i);
        }

        const std::string dir = make_temp_dir("vti");
        const std::string direct = dir + "/direct.vti";
        const std::string staged = dir + "/staged.vti";

        opencal::io::VtkXmlWriter writer(direct, opencal::domain::AnyFieldView(field), NX, NY, NZ,
                                         1.0, 1.0, 1.0);
        writer.add_field(opencal::domain::AnyFieldView(field));
        writer.set_field_data("Step", 3);

        // 后台路径只走 VtkImageSnapshot 这一种构造入口：几何由 piece 工厂给出，
        // 字段拷进自有数组后再编码。写入器直接写与预构造快照必须逐字节相同。
        opencal::io::VtkImageSnapshot snapshot =
            opencal::io::VtkImageSnapshot::piece(staged, NX, NY, NZ);
        opencal::io::append_field_arrays(snapshot, opencal::domain::AnyFieldView(field));
        opencal::io::set_step_field_data(snapshot, 3);
        EXPECT_FALSE(snapshot.arrays.empty());
        EXPECT_GT(snapshot.staged_bytes(), 0u);

        ASSERT_TRUE(writer.write());
        ASSERT_TRUE(snapshot.write());

        // 数组顺序固定为「标量在前、向量在后」，直接按出现位置断言，不排序后比：
        // 文件头的 Scalars/Vectors 取第一个标量/向量，顺序变化会改变头信息。
        const std::string direct_text = read_file(direct);
        const std::size_t rho_pos = direct_text.find("Name=\"rho\"");
        const std::size_t vel_pos = direct_text.find("Name=\"Velocity\"");
        ASSERT_TRUE(rho_pos != std::string::npos);
        ASSERT_TRUE(vel_pos != std::string::npos);
        EXPECT_TRUE(rho_pos < vel_pos);

        // 直接写与「拷成快照再写」必须逐字节相同：快照承载的是同一份数据，
        // 消除第二次拷贝不能改变任何字节。
        EXPECT_EQ(read_file(direct), read_file(staged));

        // 内容是否正确必须独立解码验证：直接路径编码写入器借用的现场字段，快照
        // 路径编码显式拷出的数组，两者共用 VtkImageSnapshot 的编码实现。相互比对
        // 只能说明两条路径一致，说明不了文件写对了；这里对两份文件各自解码，
        // 后台路径产出的文件必须自己站得住。
        for (const std::string &path : {direct, staged})
        {
            SCOPED_TRACE(path);
            const std::string text = read_file(path);
            EXPECT_NE(text.find("WholeExtent=\"0 2 0 1 0 0\""), std::string::npos);
            EXPECT_NE(text.find("Spacing=\"1 1 1\""), std::string::npos);
            EXPECT_NE(text.find("Scalars=\"rho\""), std::string::npos);
            EXPECT_NE(text.find("Vectors=\"Velocity\""), std::string::npos);
            EXPECT_NE(text.find("Name=\"Step\""), std::string::npos);

            const auto rho = decode_array(text, "rho", field.num_nodes());
            ASSERT_TRUE(rho.size() == static_cast<std::size_t>(field.num_nodes()));
            for (Index i = 0; i < field.num_nodes(); ++i)
                EXPECT_EQ(rho[static_cast<std::size_t>(i)], field.rho[i]) << "rho " << i;

            const auto velocity = decode_array(text, "Velocity", field.num_nodes() * 3);
            ASSERT_TRUE(velocity.size() == static_cast<std::size_t>(field.num_nodes()) * 3);
            for (Index i = 0; i < field.num_nodes(); ++i)
            {
                const auto base = static_cast<std::size_t>(i) * 3;
                EXPECT_EQ(velocity[base + 0], field.ux[i]) << "ux " << i;
                EXPECT_EQ(velocity[base + 1], field.uy[i]) << "uy " << i;
                EXPECT_EQ(velocity[base + 2], field.uz[i]) << "uz " << i;
            }
        }

        std::filesystem::remove_all(dir);
    }

    /// crash dump 走同步写出：标量与速度直接借用现场字段，不先合成中间数组。
    /// 编码结果必须与「先拷成自有数组再写」逐字节相同，否则省掉的拷贝就改变了
    /// 产物。
    TEST(VtiSnapshot, BorrowedArraysEncodeLikeCopiedArrays)
    {
        constexpr Index NX = 3, NY = 2, NZ = 1;
        TestField field(NX * NY * NZ);
        for (Index i = 0; i < field.num_nodes(); ++i)
        {
            field.rho[i] = 1.0 - 0.125 * static_cast<real_t>(i);
            field.ux[i] = 0.04 * static_cast<real_t>(i);
            field.uy[i] = -0.03 * static_cast<real_t>(i);
            field.uz[i] = 0.02 * static_cast<real_t>(i);
        }

        const std::string dir = make_temp_dir("vti_borrowed");
        const std::string borrowed = dir + "/borrowed.vti";
        const std::string copied = dir + "/copied.vti";

        opencal::io::VtkXmlWriter writer(borrowed, opencal::domain::AnyFieldView(field), NX, NY,
                                         NZ);
        writer.add_scalar("density", field.rho.data());
        writer.add_vector("velocity", field.ux.data(), field.uy.data(), field.uz.data());
        writer.set_field_data("Step", 7);
        ASSERT_TRUE(writer.write());

        // 写入器不拷贝；只读访问后经 materialized() 落成自有数组，两条路径编码
        // 同一份数值。
        opencal::io::VtkImageSnapshot snapshot = writer.snapshot().materialized();
        snapshot.filepath = copied;
        ASSERT_TRUE(snapshot.write());

        EXPECT_EQ(read_file(borrowed), read_file(copied));

        // 借用编码本身也要独立解码验证：内容不能因为省拷贝而错位。
        const auto rho = decode_array(read_file(borrowed), "density",
                                      static_cast<std::size_t>(field.num_nodes()));
        ASSERT_TRUE(rho.size() == static_cast<std::size_t>(field.num_nodes()));
        for (Index i = 0; i < field.num_nodes(); ++i)
            EXPECT_EQ(rho[static_cast<std::size_t>(i)], field.rho[i]) << "rho " << i;

        const auto velocity = decode_array(read_file(borrowed), "velocity",
                                           static_cast<std::size_t>(field.num_nodes()) * 3);
        ASSERT_TRUE(velocity.size() == static_cast<std::size_t>(field.num_nodes()) * 3);
        for (Index i = 0; i < field.num_nodes(); ++i)
        {
            const auto base = static_cast<std::size_t>(i) * 3;
            EXPECT_EQ(velocity[base + 0], field.ux[i]) << "ux " << i;
            EXPECT_EQ(velocity[base + 1], field.uy[i]) << "uy " << i;
            EXPECT_EQ(velocity[base + 2], field.uz[i]) << "uz " << i;
        }

        std::filesystem::remove_all(dir);
    }

    // ── 能谱 ─────────────────────────────────────────────────────────────

    struct VelocityView
    {
        std::vector<real_t> data;
        real_t u(Index i, int d) const
        {
            return data[static_cast<std::size_t>(i) * 3 + static_cast<std::size_t>(d)];
        }
    };

    TEST(KineticSpectrum, StagedBufferMatchesLiveView)
    {
        constexpr Index NX = 2, NY = 2, NZ = 2;
        constexpr int DIM = 3;
        const Index nodes = NX * NY * NZ;

        VelocityView view;
        view.data.assign(static_cast<std::size_t>(nodes) * DIM, 0.0);
        for (Index i = 0; i < nodes; ++i)
        {
            view.data[static_cast<std::size_t>(i) * DIM + 0] = 1.0;
            view.data[static_cast<std::size_t>(i) * DIM + 1] = 0.5;
            view.data[static_cast<std::size_t>(i) * DIM + 2] = -0.25;
        }

        std::ostringstream from_view;
        opencal::observers::moment::write_spectrum(view, NX, NY, NZ, DIM, 12, from_view);

        std::ostringstream from_stage;
        opencal::observers::moment::write_spectrum(view.data, NX, NY, NZ, DIM, 12, from_stage);

        EXPECT_EQ(from_view.str(), from_stage.str());

        // 常数速度场只有 k=0 分量：常数 a 的贡献是 0.5·a²，三个分量分别为
        // 1.0、0.5、-0.25，合计 0.5·(1 + 0.25 + 0.0625) = 0.65625。
        std::istringstream rows(from_stage.str());
        std::string line;
        int shell = 0;
        while (std::getline(rows, line))
        {
            const auto first = line.find(',');
            const auto second = line.find(',', first + 1);
            const double energy = std::stod(line.substr(second + 1));
            if (shell == 0)
                EXPECT_NEAR(energy, 0.65625, 1e-12);
            else
                EXPECT_NEAR(energy, 0.0, 1e-12);
            ++shell;
        }
        EXPECT_GT(shell, 1);
    }

} // namespace
