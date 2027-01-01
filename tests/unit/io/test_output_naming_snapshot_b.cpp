#include "output_naming_test_helpers.hpp"

namespace
{
    /// 清单必须晚于本组片可见：同一步的片走同一条 FIFO，清单排在它们之后，
    /// 因此「清单存在」意味着该步的片已经全部落盘。
    TEST(OutputNaming, SnapshotManifestAppearsAfterPieces)
    {
        const auto dir = fresh_dir("opencal_output_naming_group_order");
        opencal::io::AsyncExportQueue queue(/*num_threads=*/1,
                                            /*threshold_bytes=*/0);
        ObserverOutput out(dir.string(), opencal::io::ExportSink(&queue));

        TestField f1(2, 2, 1);
        TestField f2(2, 2, 1);
        std::vector<opencal::observers::PieceSpec> pieces{
            {view_of(f1, 2, 2, 1), PieceKey{0, 3, true, true}},
            {view_of(f2, 2, 2, 1), PieceKey{0, 4, true, true}}};
        std::vector<std::vector<opencal::observers::SnapshotField>> extras(2);

        opencal::observers::SnapshotLayout layout;
        layout.global = {{0, 0, 0}, {4, 2, 1}};
        layout.halo = {1, 1, 0};
        layout.pieces = {{PieceKey{0, 3, true, true}, {{0, 0, 0}, {2, 2, 1}}},
                         {PieceKey{0, 4, true, true}, {{2, 0, 0}, {4, 2, 1}}}};

        // 先占住唯一的写入线程：这一刻队列里什么都没有落盘。
        std::mutex gate_mutex;
        std::condition_variable gate;
        bool released = false;
        std::atomic<bool> blocker_started{false};
        opencal::io::StagedArtifact blocker;
        blocker.cls = opencal::io::ArtifactClass::SpectrumAppend;
        blocker.step = 1;
        blocker.bytes = 4096;
        blocker.commit = [&]()
        {
            {
                std::unique_lock<std::mutex> lock(gate_mutex);
                blocker_started = true;
                gate.notify_all();
                gate.wait(lock, [&] { return released; });
            }
            return true;
        };
        queue.submit(blocker);

        ASSERT_TRUE(out.write_vti_snapshot("field", pieces, 7, 1.0, 1.0, 1.0, extras, layout, 4));

        {
            std::unique_lock<std::mutex> lock(gate_mutex);
            ASSERT_TRUE(gate.wait_for(lock, std::chrono::seconds(10),
                                      [&] { return blocker_started.load(); }));
        }
        // 写入线程被占住期间，片与清单都还没出现：不存在「清单先于数据」。
        EXPECT_FALSE(std::filesystem::exists(dir / "field_step_0007_r0_b3.vti"));
        EXPECT_FALSE(std::filesystem::exists(dir / "field_step_0007.pvti"));

        {
            std::lock_guard<std::mutex> lock(gate_mutex);
            released = true;
        }
        gate.notify_all();
        ASSERT_TRUE(queue.drain());

        EXPECT_TRUE(std::filesystem::exists(dir / "field_step_0007_r0_b3.vti"));
        EXPECT_TRUE(std::filesystem::exists(dir / "field_step_0007_r0_b4.vti"));
        EXPECT_TRUE(std::filesystem::exists(dir / "field_step_0007.pvti"));
        std::filesystem::remove_all(dir);
    }

    /// 成员失败时清单不写：引用缺失分片的清单比没有清单更糟。
    TEST(OutputNaming, SnapshotManifestOmittedWhenPieceFails)
    {
        const auto dir = fresh_dir("opencal_output_naming_group_fail");
        opencal::io::AsyncExportQueue queue(/*num_threads=*/1,
                                            /*threshold_bytes=*/0);
        ObserverOutput out(dir.string(), opencal::io::ExportSink(&queue));

        TestField f1(2, 2, 1);
        TestField f2(2, 2, 1);
        std::vector<opencal::observers::PieceSpec> pieces{
            {view_of(f1, 2, 2, 1), PieceKey{0, 3, true, true}},
            {view_of(f2, 2, 2, 1), PieceKey{0, 4, true, true}}};
        std::vector<std::vector<opencal::observers::SnapshotField>> extras(2);

        opencal::observers::SnapshotLayout layout;
        layout.global = {{0, 0, 0}, {4, 2, 1}};
        layout.halo = {1, 1, 0};
        layout.pieces = {{PieceKey{0, 3, true, true}, {{0, 0, 0}, {2, 2, 1}}},
                         {PieceKey{0, 4, true, true}, {{2, 0, 0}, {4, 2, 1}}}};

        // 用同名目录占位制造可移植的写失败：临时名能写，替换到目录上必然失败。
        std::filesystem::create_directories(dir / "field_step_0007_r0_b3.vti");

        ASSERT_TRUE(out.write_vti_snapshot("field", pieces, 7, 1.0, 1.0, 1.0, extras, layout, 4));
        EXPECT_FALSE(queue.drain());
        EXPECT_FALSE(std::filesystem::exists(dir / "field_step_0007.pvti"));
        // 另一片照常落盘：失败不取消已入队的任务，便于判断故障范围。
        EXPECT_TRUE(std::filesystem::exists(dir / "field_step_0007_r0_b4.vti"));
        std::filesystem::remove_all(dir);
    }

    /// 元数据写失败必须让运行失败：缺 metadata.yaml 时后处理无法解析命名与网格。
    TEST(OutputNaming, MetadataWriteFailureFailsTheRun)
    {
        // sink 模式：失败留在 drain 上报。
        const auto dir = fresh_dir("opencal_output_naming_meta_queued");
        opencal::io::AsyncExportQueue queue(/*num_threads=*/1, /*threshold_bytes=*/0);
        ObserverOutput out(dir.string(), opencal::io::ExportSink(&queue));
        out.register_vti("field");
        // 同名目录占位：临时名能写，替换到目录上必然失败。
        std::filesystem::create_directories(dir / "metadata.yaml");
        EXPECT_TRUE(out.write_manifest(4, 4, 1));
        EXPECT_FALSE(queue.drain());

        // 立即模式：当场抛出。
        const auto dir2 = fresh_dir("opencal_output_naming_meta_immediate");
        ObserverOutput plain(dir2.string());
        plain.register_vti("field");
        std::filesystem::create_directories(dir2 / "metadata.yaml");
        EXPECT_THROW(plain.write_manifest(4, 4, 1), std::runtime_error);

        std::filesystem::remove_all(dir);
        std::filesystem::remove_all(dir2);
    }

    /// 两线程时片在池里并行、清单在保序线程等组：不变量必须同样成立。
    ///
    /// 采样断言只朝一个方向看——「清单存在 ⟹ 两片存在」。违反时立刻失败，而清单
    /// 还没写出来的中间态不算违反。
    TEST(OutputNaming, SnapshotManifestOrderHoldsWithTwoThreads)
    {
        const auto dir = fresh_dir("opencal_output_naming_group_two_threads");
        opencal::io::AsyncExportQueue queue(/*num_threads=*/2,
                                            /*threshold_bytes=*/0);
        ObserverOutput out(dir.string(), opencal::io::ExportSink(&queue));

        auto step_tag = [](int step)
        {
            std::ostringstream ss;
            ss << std::setw(4) << std::setfill('0') << step;
            return ss.str();
        };

        for (int step = 1; step <= 20; ++step)
        {
            TestField f1(2, 2, 1);
            TestField f2(2, 2, 1);
            std::vector<opencal::observers::PieceSpec> pieces{
                {view_of(f1, 2, 2, 1), PieceKey{0, 3, true, true}},
                {view_of(f2, 2, 2, 1), PieceKey{0, 4, true, true}}};
            std::vector<std::vector<opencal::observers::SnapshotField>> extras(2);

            opencal::observers::SnapshotLayout layout;
            layout.global = {{0, 0, 0}, {4, 2, 1}};
            layout.halo = {1, 1, 0};
            layout.pieces = {{PieceKey{0, 3, true, true}, {{0, 0, 0}, {2, 2, 1}}},
                             {PieceKey{0, 4, true, true}, {{2, 0, 0}, {4, 2, 1}}}};

            ASSERT_TRUE(
                out.write_vti_snapshot("field", pieces, step, 1.0, 1.0, 1.0, extras, layout, 4));

            const auto tag = step_tag(step);
            const auto pvti = dir / ("field_step_" + tag + ".pvti");
            // 采样：只要清单已经可见，本组两片就必须都已在磁盘上。
            if (std::filesystem::exists(pvti))
            {
                EXPECT_TRUE(std::filesystem::exists(dir / ("field_step_" + tag + "_r0_b3.vti")))
                    << "manifest visible before piece b3 at step " << step;
                EXPECT_TRUE(std::filesystem::exists(dir / ("field_step_" + tag + "_r0_b4.vti")))
                    << "manifest visible before piece b4 at step " << step;
            }
        }

        ASSERT_TRUE(queue.drain());
        for (int step = 1; step <= 20; ++step)
        {
            const auto tag = step_tag(step);
            EXPECT_TRUE(std::filesystem::exists(dir / ("field_step_" + tag + ".pvti")));
            EXPECT_TRUE(std::filesystem::exists(dir / ("field_step_" + tag + "_r0_b3.vti")));
            EXPECT_TRUE(std::filesystem::exists(dir / ("field_step_" + tag + "_r0_b4.vti")));
        }
        std::filesystem::remove_all(dir);
    }

    /// 单块快照的落盘名保持原样，后处理无需改动。
    TEST(OutputNaming, SingleBlockPieceKeepsLegacyFileName)
    {
        const auto dir = fresh_dir("opencal_output_naming_single");
        ObserverOutput out(dir.string());

        TestField f(2, 2, 1);
        auto m = view_of(f, 2, 2, 1);
        std::vector<AnyFieldView> fields{m.field()};
        out.write_vti_snapshot("field", m, 3, 1.0, 1.0, 1.0, fields, 4);

        ASSERT_TRUE(std::filesystem::exists(dir / "field_step_0003.vti"));
        std::filesystem::remove_all(dir);
    }

} // namespace
