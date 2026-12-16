// ============================================================================
//  test_async_export.cpp — 后台写盘队列、VTI staging 与能谱计算
// ============================================================================
//
//  这些用例固定住三件事：
//    1. 队列只在负载超过阈值时才真的排队，失败必须被 drain() 报告；
//    2. 预先拷出的 VTI 快照与写入器直接写出的文件逐字节相同；
//    3. 能谱的数值只依赖拷出的速度分量，与直接在视图上算完全一致。

#include <gtest/gtest.h>

#include <OpenCAL/domain/any_field_view.hpp>
#include <OpenCAL/domain/macro_field_view.hpp>
#include <OpenCAL/io/async_export.hpp>
#include <OpenCAL/io/vtk_xml.hpp>
#include <OpenCAL/observers/sampling.hpp>

#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using opencal::core::Index;
using opencal::core::real_t;

std::string make_temp_dir(const std::string& name)
{
    auto dir = std::filesystem::temp_directory_path() / ("opencal_async_" + name);
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    return dir.string();
}

std::string read_file(const std::string& path)
{
    std::ifstream in(path, std::ios::binary);
    std::ostringstream buffer;
    buffer << in.rdbuf();
    return buffer.str();
}

void write_file(const std::string& path, const std::string& text)
{
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << text;
}

TEST(AsyncExportQueue, QueuesLargePayloadsAndWritesEveryFile) {
    const std::string dir = make_temp_dir("queue");
    {
        opencal::io::AsyncExportQueue queue(1, /*threshold_bytes=*/64);
        for (int i = 0; i < 3; ++i) {
            const std::string path = dir + "/task_" + std::to_string(i) + ".txt";
            queue.submit(static_cast<Index>(i),
                         /*payload_bytes=*/1024,
                         [path, i]() { write_file(path, "task " + std::to_string(i)); });
        }

        EXPECT_EQ(queue.drain(), true);
        EXPECT_EQ(queue.queued_tasks(), 3u);
        EXPECT_EQ(queue.executed_tasks(), 3u);
        EXPECT_EQ(queue.inline_tasks(), 0u);
    }

    for (int i = 0; i < 3; ++i) {
        EXPECT_EQ(read_file(dir + "/task_" + std::to_string(i) + ".txt"),
                  "task " + std::to_string(i));
    }
    std::filesystem::remove_all(dir);
}

TEST(AsyncExportQueue, SmallPayloadsStaySynchronous) {
    const std::string dir = make_temp_dir("small");
    opencal::io::AsyncExportQueue queue(1, /*threshold_bytes=*/1024);
    const std::string path = dir + "/small.csv";

    queue.submit(4, /*payload_bytes=*/16, [path]() { write_file(path, "Step,V\n4,1\n"); });

    // 提交即完成：不排队，也就没有后台任务；阈值以下只统计同步写的字节数。
    EXPECT_EQ(queue.queued_tasks(), 0u);
    EXPECT_EQ(queue.inline_tasks(), 1u);
    EXPECT_EQ(queue.inline_bytes(), 16u);
    EXPECT_EQ(queue.drain(), true);
    EXPECT_EQ(read_file(path), "Step,V\n4,1\n");
    std::filesystem::remove_all(dir);
}

TEST(AsyncExportQueue, FailureIsReportedWithItsStep) {
    opencal::io::AsyncExportQueue queue(1, /*threshold_bytes=*/64);
    queue.submit(320, /*payload_bytes=*/4096, []() {
        throw std::runtime_error("disk full");
    });

    EXPECT_FALSE(queue.drain());
    EXPECT_TRUE(queue.failed());
    EXPECT_EQ(queue.failure_step(), static_cast<Index>(320));

    // 后续失败不覆盖首个根因。
    queue.submit(640, 4096, []() { throw std::runtime_error("second"); });
    EXPECT_FALSE(queue.drain());
    EXPECT_EQ(queue.failure_step(), static_cast<Index>(320));
}

TEST(AsyncExportQueue, ZeroThreadsRunsEverythingInTheCaller) {
    const std::string dir = make_temp_dir("sync_mode");
    opencal::io::AsyncExportQueue queue(/*num_threads=*/0);
    EXPECT_FALSE(queue.asynchronous());

    const std::string path = dir + "/sync.txt";
    queue.submit(7, /*payload_bytes=*/1u << 20, [path]() { write_file(path, "sync"); });

    EXPECT_EQ(queue.queued_tasks(), 0u);
    EXPECT_EQ(queue.inline_tasks(), 1u);
    EXPECT_EQ(queue.inline_bytes(), 1u << 20);
    EXPECT_EQ(read_file(path), "sync");
    std::filesystem::remove_all(dir);
}

TEST(AsyncExportQueue, OrderedLaneKeepsSubmissionOrder) {
    const std::string dir = make_temp_dir("ordered");
    const std::string path = dir + "/spectrum.csv";
    {
        // 多线程队列里，保序通道仍必须按提交顺序写同一个文件。
        opencal::io::AsyncExportQueue queue(4, /*threshold_bytes=*/16);
        for (int step = 1; step <= 8; ++step) {
            queue.submit_ordered(static_cast<Index>(step), /*payload_bytes=*/4096,
                                 [path, step]() {
                                     std::ofstream out(path, std::ios::app);
                                     out << step << "\n";
                                 });
        }
        EXPECT_EQ(queue.drain(), true);
    }

    std::string expected;
    for (int step = 1; step <= 8; ++step)
        expected += std::to_string(step) + "\n";
    EXPECT_EQ(read_file(path), expected);
    std::filesystem::remove_all(dir);
}

// ── VTI staging ──────────────────────────────────────────────────────

struct TestField {
    std::vector<real_t> rho, ux, uy, uz;

    TestField(Index nodes)
        : rho(nodes, 1.0), ux(nodes, 0.0), uy(nodes, 0.0), uz(nodes, 0.0)
    {
    }

    Index num_nodes() const { return rho.size(); }
    static int num_components() { return 4; }
    const real_t* component_data(int c) const
    {
        switch (c) {
        case 0: return rho.data();
        case 1: return ux.data();
        case 2: return uy.data();
        default: return uz.data();
        }
    }
    static const char* component_name(int c)
    {
        static const char* names[] = {"rho", "ux", "uy", "uz"};
        return names[c];
    }
    static int num_vec_groups() { return 1; }
    opencal::domain::VecGroupInfo vec_group(int) const
    {
        return opencal::domain::VecGroupInfo{"Velocity", 1, 2, 3};
    }
};

TEST(VtiSnapshot, PreStagedSnapshotMatchesDirectWrite) {
    constexpr Index NX = 3, NY = 2, NZ = 1;
    TestField field(NX * NY * NZ);
    for (Index i = 0; i < field.num_nodes(); ++i) {
        field.rho[i] = 1.0 + 0.25 * static_cast<real_t>(i);
        field.ux[i] = 0.01 * static_cast<real_t>(i);
        field.uy[i] = -0.02 * static_cast<real_t>(i);
        field.uz[i] = 0.03 * static_cast<real_t>(i);
    }

    const std::string dir = make_temp_dir("vti");
    const std::string direct = dir + "/direct.vti";
    const std::string staged = dir + "/staged.vti";

    opencal::io::VtkXmlWriter writer(direct, opencal::domain::AnyFieldView(field),
                                     NX, NY, NZ, 1.0, 1.0, 1.0);
    writer.add_field(opencal::domain::AnyFieldView(field));
    writer.set_field_data("Step", 3);
    ASSERT_TRUE(writer.write());

    // 与后台任务走同一条路径：先拷成快照，再只凭快照写文件。
    opencal::io::VtkImageSnapshot snapshot = writer.snapshot();
    snapshot.filepath = staged;
    ASSERT_TRUE(snapshot.write());

    EXPECT_GT(snapshot.staged_bytes(), 0u);
    EXPECT_EQ(read_file(direct), read_file(staged));
    std::filesystem::remove_all(dir);
}

// ── 能谱 ─────────────────────────────────────────────────────────────

struct VelocityView {
    std::vector<real_t> data;
    real_t u(Index i, int d) const
    {
        return data[static_cast<std::size_t>(i) * 3 +
                    static_cast<std::size_t>(d)];
    }
};

TEST(KineticSpectrum, StagedBufferMatchesLiveView) {
    constexpr Index NX = 2, NY = 2, NZ = 2;
    constexpr int DIM = 3;
    const Index nodes = NX * NY * NZ;

    VelocityView view;
    view.data.assign(static_cast<std::size_t>(nodes) * DIM, 0.0);
    for (Index i = 0; i < nodes; ++i) {
        view.data[static_cast<std::size_t>(i) * DIM + 0] = 1.0;
        view.data[static_cast<std::size_t>(i) * DIM + 1] = 0.5;
        view.data[static_cast<std::size_t>(i) * DIM + 2] = -0.25;
    }

    std::ostringstream from_view;
    opencal::observers::moment::write_spectrum(view, NX, NY, NZ, DIM, 12,
                                               from_view);

    std::ostringstream from_stage;
    opencal::observers::moment::write_spectrum(view.data, NX, NY, NZ, DIM, 12,
                                               from_stage);

    EXPECT_EQ(from_view.str(), from_stage.str());

    // 常数速度场只有 k=0 分量：常数 a 的贡献是 0.5·a²，三个分量分别为
    // 1.0、0.5、-0.25，合计 0.5·(1 + 0.25 + 0.0625) = 0.65625。
    std::istringstream rows(from_stage.str());
    std::string line;
    int shell = 0;
    while (std::getline(rows, line)) {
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
