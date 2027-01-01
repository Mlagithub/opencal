#include "checkpoint_test_helpers.hpp"

namespace opencal
{
    namespace
    {
        TEST(AssemblyCheckpoint, Crc64KnownAnswerLocksParameters)
        {
            // CRC-64/XZ 的标准校验值：多项式、初值与异或值任一改动都会失败。
            const std::vector<char> input{'1', '2', '3', '4', '5', '6', '7', '8', '9'};
            EXPECT_EQ(crc64_of(input), 0x995DC9BBDF1939FAULL);
        }

        TEST(AssemblyCheckpoint, StagedBodyMatchesStreamedPrefix)
        {
            auto sim = make_assembly();
            pipeline::AssemblyCheckpointCodec codec(sim, 42, 1);

            std::ostringstream streamed;
            codec.write(streamed);

            std::vector<char> body;
            codec.encode(body);

            const std::string bytes = streamed.str();
            // ASSERT_GT 在本测试里不可用：assertor 以同名宏提供三参数比较断言，
            // 它覆盖 gtest 的两参数版本；这里用显式比较避免宏名歧义。
            ASSERT_TRUE(bytes.size() > body.size());
            // 流式写入 = staging + 尾部校验和，前缀必须完全一致。
            EXPECT_EQ(bytes.compare(0, body.size(), body.data(), body.size()), 0);
            EXPECT_EQ(bytes.size(), body.size() + sizeof(std::uint64_t));

            // 尾部必须是独立参考算出的 CRC-64/XZ：整块哈希不能只与自己自洽。
            std::uint64_t stored = 0;
            std::memcpy(&stored, bytes.data() + body.size(), sizeof(stored));
            EXPECT_EQ(stored, crc64_of(body));
        }

        TEST(AssemblyCheckpoint, BackgroundWriteIsRestorable)
        {
            const std::string dir = make_temp_dir("ckpt_assembly_async");
            auto source = make_assembly();

            pipeline::AssemblyCheckpointCodec codec(source, 10, 0);
            std::vector<char> body;
            codec.encode(body);

            io::CheckpointManager manager(dir, 0);
            const std::string path = manager.path_for(10);

            auto payload = std::make_shared<std::vector<char>>(std::move(body));
            bool published = false;
            io::AsyncExportQueue queue(1, /*threshold_bytes=*/16);
            // 走生产用的发布函数，而不是测试里复刻一份落盘逻辑。
            io::StagedArtifact artifact;
            artifact.cls = io::ArtifactClass::Checkpoint;
            artifact.step = 10;
            artifact.paths = {path};
            artifact.bytes = payload->size();
            artifact.commit = [payload, path, &published]()
            {
                published = pipeline::publish_staged_snapshot(path, *payload);
                return published;
            };
            queue.submit(artifact);
            ASSERT_TRUE(queue.drain());
            ASSERT_TRUE(published);

            auto target = make_assembly();
            pipeline::AssemblyCheckpointCodec reader(target, 0, 0);
            ASSERT_TRUE(manager.restore(reader));
            EXPECT_EQ(reader.summary().step, static_cast<Index>(10));

            std::filesystem::remove_all(dir);
        }

        TEST(AssemblyCheckpoint, PublishLeavesNoTemporaryFile)
        {
            const std::string dir = make_temp_dir("ckpt_publish");
            // make_temp_dir 只负责清空，不建目录；发布函数本身不创建目录。
            std::filesystem::create_directories(dir);
            const std::vector<char> body{'a', 'b', 'c'};

            // 目录不存在：必须显式失败，且不留下临时文件。
            const std::string missing = dir + "/nope/000000000001.ckpt";
            EXPECT_FALSE(pipeline::publish_staged_snapshot(missing, body));
            EXPECT_FALSE(std::filesystem::exists(missing));
            EXPECT_FALSE(std::filesystem::exists(missing + ".tmp"));

            // 正常发布：目标存在、临时文件被 rename 掉。
            const std::string path = dir + "/000000000002.ckpt";
            EXPECT_TRUE(pipeline::publish_staged_snapshot(path, body));
            EXPECT_TRUE(std::filesystem::exists(path));
            EXPECT_FALSE(std::filesystem::exists(path + ".tmp"));
            std::filesystem::remove_all(dir);
        }

    } // namespace

    namespace
    {
        TEST(AssemblyCheckpoint, RetentionIsDeterministicWithTwoIoThreads)
        {
            const std::string dir = make_temp_dir("ckpt_assembly_retention_io2");
            std::filesystem::create_directories(dir);

            auto sim = make_assembly();
            // 阈值设为 0，保证每一份快照都真正进入后台队列，由两个线程并发写盘。
            sim.io_queue = std::make_shared<io::AsyncExportQueue>(
                /*num_threads=*/2, /*threshold_bytes=*/0);

            CheckpointSpec spec;
            spec.directory = dir;
            spec.keep = 3;
            pipeline::CheckpointObserver observer(sim, spec, dir);

            constexpr int kSnapshots = 9;
            for (int n = 1; n <= kSnapshots; ++n)
                observer.process(static_cast<Index>(n * 10), n % 2);

            ASSERT_TRUE(sim.io_queue->drain());
            // 与运行收尾顺序一致：排空全部写任务后再按 keep 裁剪。
            pipeline::cleanup_checkpoints(spec, dir);

            io::CheckpointManager manager(dir, spec.keep);
            const auto steps = manager.list();
            ASSERT_TRUE(steps.size() == 3u);
            EXPECT_EQ(steps[0], static_cast<Index>(70));
            EXPECT_EQ(steps[1], static_cast<Index>(80));
            EXPECT_EQ(steps[2], static_cast<Index>(90));

            std::filesystem::remove_all(dir);
        }

        TEST(AssemblyCheckpoint, ZeroKeepRetainsEverySnapshot)
        {
            const std::string dir = make_temp_dir("ckpt_assembly_keep_all");
            std::filesystem::create_directories(dir);

            auto sim = make_assembly();
            sim.io_queue = std::make_shared<io::AsyncExportQueue>(
                /*num_threads=*/2, /*threshold_bytes=*/0);

            CheckpointSpec spec;
            spec.directory = dir;
            spec.keep = 0;
            pipeline::CheckpointObserver observer(sim, spec, dir);

            for (int n = 1; n <= 4; ++n)
                observer.process(static_cast<Index>(n * 10), 0);
            ASSERT_TRUE(sim.io_queue->drain());

            io::CheckpointManager manager(dir, spec.keep);
            const auto steps = manager.list();
            ASSERT_TRUE(steps.size() == 4u);
            EXPECT_EQ(steps[0], static_cast<Index>(10));
            EXPECT_EQ(steps[1], static_cast<Index>(20));
            EXPECT_EQ(steps[2], static_cast<Index>(30));
            EXPECT_EQ(steps[3], static_cast<Index>(40));

            std::filesystem::remove_all(dir);
        }

        TEST(AssemblyCheckpoint, RetentionIsDeterministicAcrossIoThreads)
        {
            // 保留集合只由「步首 + 运行尾」两个主线程边界决定，与后台线程数无关。
            for (int threads : {1, 2, 4})
            {
                SCOPED_TRACE(threads);
                const std::string dir =
                    make_temp_dir("ckpt_retention_threads_" + std::to_string(threads));
                std::filesystem::create_directories(dir);

                auto sim = make_assembly();
                sim.io_queue = std::make_shared<io::AsyncExportQueue>(
                    /*num_threads=*/threads, /*threshold_bytes=*/0);

                CheckpointSpec spec;
                spec.directory = dir;
                spec.keep = 3;
                pipeline::CheckpointObserver observer(sim, spec, dir);

                for (int n = 1; n <= 9; ++n)
                    observer.process(static_cast<Index>(n * 10), n % 2);

                ASSERT_TRUE(sim.io_queue->drain());
                pipeline::cleanup_checkpoints(spec, dir);

                io::CheckpointManager manager(dir, spec.keep);
                const auto steps = manager.list();
                ASSERT_TRUE(steps.size() == 3u);
                EXPECT_EQ(steps[0], static_cast<Index>(70));
                EXPECT_EQ(steps[1], static_cast<Index>(80));
                EXPECT_EQ(steps[2], static_cast<Index>(90));

                std::filesystem::remove_all(dir);
            }
        }

        TEST(AssemblyCheckpoint, TailCheckpointPrunedAfterDrain)
        {
            const std::string dir = make_temp_dir("ckpt_tail_prune");
            std::filesystem::create_directories(dir);

            auto sim = make_assembly();
            sim.io_queue = std::make_shared<io::AsyncExportQueue>(
                /*num_threads=*/2, /*threshold_bytes=*/0);

            CheckpointSpec spec;
            spec.directory = dir;
            spec.keep = 2;
            pipeline::CheckpointObserver observer(sim, spec, dir);

            for (int n = 1; n <= 5; ++n)
                observer.process(static_cast<Index>(n * 10), 0);

            // 运行尾的裁剪在 drain 之后：在途检查点对裁剪不可见，收敛由这一步保证。
            ASSERT_TRUE(sim.io_queue->drain());
            pipeline::cleanup_checkpoints(spec, dir);

            io::CheckpointManager manager(dir, spec.keep);
            const auto steps = manager.list();
            ASSERT_TRUE(steps.size() == 2u);
            EXPECT_EQ(steps[0], static_cast<Index>(40));
            EXPECT_EQ(steps[1], static_cast<Index>(50));

            std::filesystem::remove_all(dir);
        }

        TEST(AssemblyCheckpoint, InFlightCheckpointIsNotPruned)
        {
            const std::string dir = make_temp_dir("ckpt_in_flight");
            std::filesystem::create_directories(dir);

            io::CheckpointManager manager(dir, /*keep=*/1);
            const std::vector<char> body{'a', 'b', 'c'};
            for (int n = 1; n <= 3; ++n)
                ASSERT_TRUE(pipeline::publish_staged_snapshot(
                    manager.path_for(static_cast<Index>(n * 10)), body));

            // 第 4 份卡在 rename 之前：它的最终路径此刻还不存在。
            std::mutex gate_mutex;
            std::condition_variable gate;
            bool go = false;
            std::atomic<bool> started{false};
            const std::string in_flight = manager.path_for(40);
            std::thread writer(
                [&]
                {
                    {
                        std::unique_lock<std::mutex> lock(gate_mutex);
                        started = true;
                        gate.notify_all();
                        gate.wait(lock, [&] { return go; });
                    }
                    pipeline::publish_staged_snapshot(in_flight, body);
                });
            {
                std::unique_lock<std::mutex> lock(gate_mutex);
                ASSERT_TRUE(
                    gate.wait_for(lock, std::chrono::seconds(10), [&] { return started.load(); }));
            }

            // 主线程照常按 keep 裁剪：只处理磁盘上以最终名可见的文件，在途的那一份
            // 不在列举结果里，因此永远不会被删掉。
            manager.cleanup();
            EXPECT_FALSE(std::filesystem::exists(in_flight));
            EXPECT_TRUE(std::filesystem::exists(manager.path_for(30)));

            {
                std::lock_guard<std::mutex> lock(gate_mutex);
                go = true;
            }
            gate.notify_all();
            writer.join();

            EXPECT_TRUE(std::filesystem::exists(in_flight));
            manager.cleanup();
            const auto steps = manager.list();
            ASSERT_TRUE(steps.size() == 1u);
            EXPECT_EQ(steps[0], static_cast<Index>(40));

            std::filesystem::remove_all(dir);
        }

    } // namespace
} // namespace opencal
