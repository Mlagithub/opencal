// 输出文件命名的回归测试。
//
// 命名由一份实现统一给出：快照 piece、时间平均字段与性能日志共用同一套
// rank / 块号后缀。这里锁定三条约束：同一 rank 的多块不重名、块是否为空
// 不改变名字、性能日志每 rank 只有一个写者。

#include <gtest/gtest.h>

#include <OpenCAL/core/config.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/domain/any_field_view.hpp>
#include <OpenCAL/domain/macro_field_view.hpp>
#include <OpenCAL/observers/block_sampling.hpp>
#include <OpenCAL/observers/observer_output.hpp>
#include <OpenCAL/observers/output_naming.hpp>
#include <OpenCAL/observers/performance_observer.hpp>
#include <OpenCAL/pipeline/observation.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>

#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace opencal::communication {

/// 单测改写本进程的 rank 观测量：多 rank 才有的输出布局否则无法在测试进程
/// 里观察到。只改观测值，不触碰 MPI 生命周期。
struct MpiGuardTestAccess {
    static void set(int rank, int size, bool enabled) {
        MpiGuard::instance().set(rank, size, enabled);
    }
};

} // namespace opencal::communication

namespace {

using opencal::communication::MpiBlockInfo;
using opencal::core::Index;
using opencal::core::real_t;
using opencal::domain::AnyFieldView;
using opencal::domain::BlockDomain;
using opencal::domain::MacroFieldView;
using opencal::observers::ObserverOutput;
using opencal::observers::naming::PieceKey;

/// 仅提供快照需要的 rho/u 分量，数值不参与命名断言。
struct TestField {
    std::vector<real_t> rho, ux, uy, uz;

    explicit TestField(Index nx, Index ny, Index nz)
        : rho(nx * ny * nz, 1.0), ux(nx * ny * nz, 0.0),
          uy(nx * ny * nz, 0.0), uz(nx * ny * nz, 0.0) {}

    Index num_nodes() const { return rho.size(); }
    static int num_components() { return 4; }

    const real_t* component_data(int c) const {
        switch (c) {
        case 0: return rho.data();
        case 1: return ux.data();
        case 2: return uy.data();
        default: return uz.data();
        }
    }

    static const char* component_name(int c) {
        static const char* names[] = {"rho", "ux", "uy", "uz"};
        return names[c];
    }

    static int num_vec_groups() { return 1; }

    opencal::domain::VecGroupInfo vec_group(int) const {
        return opencal::domain::VecGroupInfo{"Velocity", 1, 2, 3};
    }
};

MacroFieldView view_of(TestField& field, Index nx, Index ny, Index nz) {
    return MacroFieldView(AnyFieldView(field), nx, ny, nz);
}

std::filesystem::path fresh_dir(const char* name) {
    auto dir = std::filesystem::temp_directory_path() / name;
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    return dir;
}

/// 测试期间把进程装扮成某个 rank，离开作用域后恢复「无 MPI」。
struct MpiGuardScope {
    MpiGuardScope(int rank, int size) {
        opencal::communication::MpiGuardTestAccess::set(rank, size, size > 1);
    }
    ~MpiGuardScope() {
        opencal::communication::MpiGuardTestAccess::set(0, 1, false);
    }
    MpiGuardScope(const MpiGuardScope&) = delete;
    MpiGuardScope& operator=(const MpiGuardScope&) = delete;
};

std::size_t written_bytes(const std::filesystem::path& path) {
    std::error_code ec;
    const auto size = std::filesystem::file_size(path, ec);
    return ec ? 0u : static_cast<std::size_t>(size);
}

/// 串行单块：文件名必须与未分解时的既有布局一致。
TEST(OutputNaming, SingleBlockSerialKeepsExistingNames) {
    const PieceKey key{}; // rank 0、块 0、既不分解也只有一块
    EXPECT_EQ(opencal::observers::naming::piece_stem("field", 5, 4, key),
              "field_step_0005");
    EXPECT_EQ(opencal::observers::naming::tagged_path("t_mean_velocity.csv", key),
              "t_mean_velocity.csv");
    EXPECT_EQ(opencal::observers::naming::tagged_path("perf.csv", key),
              "perf.csv");
}

/// 分解运行的单块：只多出 rank，块号不进入名字。
TEST(OutputNaming, DistributedSingleBlockAddsRankOnly) {
    const PieceKey key{2, 0, /*distributed=*/true, /*multi_block=*/false};
    EXPECT_EQ(opencal::observers::naming::piece_stem("field", 5, 4, key),
              "field_step_0005_r2");
    EXPECT_EQ(opencal::observers::naming::tagged_path("perf.csv", key),
              "perf_r2.csv");
}

/// 同一 rank 的多个块必须得到不同名字；rank 与块号都不冲突时才允许重名。
TEST(OutputNaming, SameRankMultipleBlocksGetDistinctNames) {
    const PieceKey block3{0, 3, /*distributed=*/true, /*multi_block=*/true};
    const PieceKey block4{0, 4, /*distributed=*/true, /*multi_block=*/true};
    EXPECT_EQ(opencal::observers::naming::piece_stem("field", 12, 5, block3),
              "field_step_00012_r0_b3");
    EXPECT_EQ(opencal::observers::naming::piece_stem("field", 12, 5, block4),
              "field_step_00012_r0_b4");
    EXPECT_NE(opencal::observers::naming::tagged_path("t_mean_velocity.csv", block3),
              opencal::observers::naming::tagged_path("t_mean_velocity.csv", block4));
}

/// 空块与有节点的块只差拓扑尺寸，命名结论必须一样。
TEST(OutputNaming, EmptyBlockDoesNotChangeNames) {
    opencal::SimulationAssembly sim;
    sim.blocks.resize(1);
    sim.mpi_blocks.push_back(MpiBlockInfo{BlockDomain(2, 4, 4, 1, 0, 0, 0), 0});
    sim.mpi_blocks.push_back(MpiBlockInfo{BlockDomain(5, 4, 4, 1, 0, 0, 0), 0});
    ASSERT_TRUE(opencal::observers::naming::multi_block_output(sim));

    const std::string with_nodes = opencal::observers::naming::piece_stem(
        "field", 1, 3, PieceKey{0, 5, true, true});

    // 把第二个块换成没有节点的空块：块列表与归属未变，名字不能变。
    sim.mpi_blocks[1].block = BlockDomain(5, 0, 0, 1, 0, 0, 0);
    EXPECT_TRUE(opencal::observers::naming::multi_block_output(sim));
    EXPECT_EQ(opencal::observers::naming::piece_stem(
                  "field", 1, 3, PieceKey{0, 5, true, true}),
              with_nodes);
}

/// 单块运行不因分解结束而丢掉 rank：同一进程里多块时块号必须出现。
TEST(OutputNaming, LocalBlocksAloneForceBlockSuffix) {
    opencal::SimulationAssembly sim;
    sim.blocks.resize(2);
    EXPECT_TRUE(opencal::observers::naming::multi_block_output(sim));
}

/// 目录名里的点不是扩展名：后缀必须插在文件名上。
TEST(OutputNaming, RankSuffixIgnoresDotsInDirectoryNames) {
    const PieceKey key{1, 0, true, false};
    EXPECT_EQ(opencal::observers::naming::tagged_path("res.v2/perf.csv", key),
              "res.v2/perf_r1.csv");
    EXPECT_EQ(opencal::observers::naming::tagged_path("perf", key), "perf_r1");
}

/// 性能日志每 rank 一份：两个 rank 的文件名必须不同，串行运行保持原名。
TEST(OutputNaming, PerformanceFileIsUniquePerRank) {
    const auto name0 = opencal::observers::naming::tagged_path(
        "perf.csv", PieceKey{0, 0, true, false});
    const auto name1 = opencal::observers::naming::tagged_path(
        "perf.csv", PieceKey{1, 0, true, false});
    EXPECT_EQ(name0, "perf_r0.csv");
    EXPECT_EQ(name1, "perf_r1.csv");
    EXPECT_NE(name0, name1);
}

/// 同 rank 多块的真实落盘：两份 piece 都写成且互不覆盖。
TEST(OutputNaming, MultiBlockPiecesAreWrittenSeparately) {
    const auto dir = fresh_dir("opencal_output_naming_pieces");
    ObserverOutput out(dir.string());

    TestField f1(2, 2, 1);
    TestField f2(2, 2, 1);
    auto m1 = view_of(f1, 2, 2, 1);
    auto m2 = view_of(f2, 2, 2, 1);

    std::vector<AnyFieldView> fields1{m1.field()};
    std::vector<AnyFieldView> fields2{m2.field()};
    out.write_vti_snapshot("field", m1, 7, 1.0, 1.0, 1.0, fields1, 4,
                           PieceKey{0, 3, true, true});
    out.write_vti_snapshot("field", m2, 7, 1.0, 1.0, 1.0, fields2, 4,
                           PieceKey{0, 4, true, true});

    const auto piece3 = dir / "field_step_0007_r0_b3.vti";
    const auto piece4 = dir / "field_step_0007_r0_b4.vti";
    ASSERT_TRUE(std::filesystem::exists(piece3));
    ASSERT_TRUE(std::filesystem::exists(piece4));
    EXPECT_GT(written_bytes(piece3), 0u);
    EXPECT_GT(written_bytes(piece4), 0u);

    // 清单引用的名字与落盘文件同名：命名只有一个来源。
    EXPECT_EQ(piece3.filename().string(),
              opencal::observers::naming::piece_stem(
                  "field", 7, 4, PieceKey{0, 3, true, true}) + ".vti");

    std::filesystem::remove_all(dir);
}

/// 单块快照的落盘名保持原样，后处理无需改动。
TEST(OutputNaming, SingleBlockPieceKeepsLegacyFileName) {
    const auto dir = fresh_dir("opencal_output_naming_single");
    ObserverOutput out(dir.string());

    TestField f(2, 2, 1);
    auto m = view_of(f, 2, 2, 1);
    std::vector<AnyFieldView> fields{m.field()};
    out.write_vti_snapshot("field", m, 3, 1.0, 1.0, 1.0, fields, 4);

    ASSERT_TRUE(std::filesystem::exists(dir / "field_step_0003.vti"));
    std::filesystem::remove_all(dir);
}

/// 性能日志的每 rank 路径必须来自 configure_impl 本身：这是唯一决定写哪个
/// 文件的地方，只测 naming::tagged_path 不能发现观察器忘了调用它。
TEST(OutputNaming, PerformanceObserverWritesPerRankPath) {
    MpiGuardScope mpi(1, 2);

    opencal::SimulationAssembly sim;
    sim.blocks.resize(1);
    sim.blocks[0].nx = 4;
    sim.blocks[0].ny = 4;
    sim.blocks[0].nz = 1;

    opencal::Config run_config;
    opencal::preprocessing::PreprocessingResult prep;
    opencal::pipeline::Driver driver;
    opencal::observers::EmptyObservationServices services;
    opencal::pipeline::ObserverFactoryArgs args{
        cfg::View{nullptr}, 10, std::string("perf.csv"), std::string("out"),
        sim, run_config, prep, driver, services};

    opencal::observers::PerformanceObserver observer;
    observer.configure_impl(args);

    EXPECT_EQ(observer.output_path(), "perf_r1.csv");
    // 吞吐分母是本 rank 的自有区节点，不是全局格点数。
    EXPECT_EQ(observer.counted_nodes(), 16u);
}

/// 串行运行保持原名：同一条 configure_impl 路径在无 MPI 时不加后缀。
TEST(OutputNaming, PerformanceObserverKeepsPlainNameWhenSerial) {
    opencal::SimulationAssembly sim;
    sim.blocks.resize(1);
    sim.blocks[0].nx = 2;
    sim.blocks[0].ny = 2;
    sim.blocks[0].nz = 1;

    opencal::Config run_config;
    opencal::preprocessing::PreprocessingResult prep;
    opencal::pipeline::Driver driver;
    opencal::observers::EmptyObservationServices services;
    opencal::pipeline::ObserverFactoryArgs args{
        cfg::View{nullptr}, 10, std::string("perf.csv"), std::string("out"),
        sim, run_config, prep, driver, services};

    opencal::observers::PerformanceObserver observer;
    observer.configure_impl(args);

    EXPECT_EQ(observer.output_path(), "perf.csv");
    EXPECT_EQ(observer.counted_nodes(), 4u);
}

/// 吞吐分母只统计自有区：halo 是相邻块的副本，计入会把其他 rank 的格子算到
/// 本进程头上，也会让 MLUPS 随分解方式漂移。
TEST(OutputNaming, ThroughputDenominatorCountsOwnedNodesOnly) {
    opencal::SimulationAssembly sim;
    sim.blocks.resize(2);
    for (std::size_t i = 0; i < sim.blocks.size(); ++i) {
        sim.blocks[i].distributed = true;
        // nx=6 且 x 向 halo=1：自有区 4 个，y 向 4 个。块尺寸与 domain() 保持
        // 一致，避免 num_nodes() 与自有区节点数讲两个故事。
        sim.blocks[i].info.block = BlockDomain(
            static_cast<Index>(i), 6, 4, 1, 1, 0, 0);
        sim.blocks[i].nx = 6;
        sim.blocks[i].ny = 4;
        sim.blocks[i].nz = 1;
        EXPECT_EQ(sim.blocks[i].num_nodes(), 24u);
        EXPECT_EQ(sim.blocks[i].domain().num_inner_nodes(), 16u);
    }
    EXPECT_EQ(opencal::observers::owning_node_count(sim), 32u);
}

/// 元数据只有 rank 0 写；力矩表示没有常驻宏观视图，也必须产出 naming 段。
TEST(OutputNaming, RunManifestIsRankZeroOnlyAndListsNaming) {
    const auto dir = fresh_dir("opencal_output_naming_manifest");

    opencal::SimulationAssembly sim;
    sim.blocks.resize(1);
    sim.blocks[0].nx = 4;
    sim.blocks[0].ny = 4;
    sim.blocks[0].nz = 1;

    const auto manifest = dir / "metadata.yaml";
    {
        MpiGuardScope mpi(1, 2);
        opencal::observers::write_run_manifest(sim, dir.string());
        EXPECT_FALSE(std::filesystem::exists(manifest));
    }
    {
        MpiGuardScope mpi(0, 2);
        opencal::observers::write_run_manifest(sim, dir.string());
    }
    ASSERT_TRUE(std::filesystem::exists(manifest));

    std::ifstream in(manifest);
    const std::string text{std::istreambuf_iterator<char>(in),
                           std::istreambuf_iterator<char>()};
    EXPECT_NE(text.find("naming:"), std::string::npos);
    EXPECT_NE(text.find("performance:"), std::string::npos);

    std::filesystem::remove_all(dir);
}

} // namespace
