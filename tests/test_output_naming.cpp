// 输出文件命名的回归测试。
//
// 命名由一份实现统一给出：快照 piece、时间平均字段与性能日志共用同一套
// rank / 块号后缀。这里锁定三条约束：同一 rank 的多块不重名、块是否为空
// 不改变名字、性能日志每 rank 只有一个写者。

#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/core/config.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/any_field_view.hpp>
#include <OpenCAL/domain/macro_field_view.hpp>
#include <OpenCAL/io/vtk_xml.hpp>
#include <OpenCAL/observers/block_sampling.hpp>
#include <OpenCAL/observers/field_snapshot_observer.hpp>
#include <OpenCAL/observers/kinetic_energy_spectrum.hpp>
#include <OpenCAL/observers/observer_output.hpp>
#include <OpenCAL/observers/output_naming.hpp>
#include <OpenCAL/observers/performance_observer.hpp>
#include <OpenCAL/pipeline/observation.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

namespace opencal::communication
{

    /// 单测改写本进程的 rank 观测量：多 rank 才有的输出布局否则无法在测试进程
    /// 里观察到。只改观测值，不触碰 MPI 生命周期。
    struct MpiGuardTestAccess
    {
        static void set(int rank, int size, bool enabled)
        {
            MpiGuard::instance().set(rank, size, enabled);
        }
    };

} // namespace opencal::communication

namespace
{

    using opencal::communication::MpiBlockInfo;
    using opencal::core::Index;
    using opencal::core::real_t;
    using opencal::domain::AnyFieldView;
    using opencal::domain::BlockDomain;
    using opencal::domain::MacroFieldView;
    using opencal::observers::ObserverOutput;
    using opencal::observers::naming::PieceKey;

    /// 仅提供快照需要的 rho/u 分量，数值不参与命名断言。
    struct TestField
    {
        std::vector<real_t> rho, ux, uy, uz;

        explicit TestField(Index nx, Index ny, Index nz)
            : rho(nx * ny * nz, 1.0), ux(nx * ny * nz, 0.0), uy(nx * ny * nz, 0.0),
              uz(nx * ny * nz, 0.0)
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

    MacroFieldView view_of(TestField &field, Index nx, Index ny, Index nz)
    {
        return MacroFieldView(AnyFieldView(field), nx, ny, nz);
    }

    /// 只提供一个标量分量：用来验证快照的 extras 会作为附加 DataArray 落盘。
    struct ScalarField
    {
        std::vector<real_t> values;

        explicit ScalarField(Index n) : values(n, 0.0)
        {
        }
        Index num_nodes() const
        {
            return values.size();
        }
        static int num_components()
        {
            return 1;
        }
        const real_t *component_data(int) const
        {
            return values.data();
        }
        static const char *component_name(int)
        {
            return "pressure";
        }
        static int num_vec_groups()
        {
            return 0;
        }
        opencal::domain::VecGroupInfo vec_group(int) const
        {
            return {};
        }
    };

    std::string read_text(const std::filesystem::path &path)
    {
        std::ifstream in(path);
        return std::string{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    }

    /// XML 里所有 Name="..." 的出现顺序，用来比较 DataArray 集合。
    std::vector<std::string> array_names(const std::string &text)
    {
        std::vector<std::string> names;
        const std::string key = "Name=\"";
        for (auto p = text.find(key); p != std::string::npos; p = text.find(key, p + key.size()))
        {
            p += key.size();
            const auto end = text.find('"', p);
            if (end == std::string::npos)
                break;
            names.push_back(text.substr(p, end - p));
        }
        std::sort(names.begin(), names.end());
        return names;
    }

    std::filesystem::path fresh_dir(const char *name)
    {
        auto dir = std::filesystem::temp_directory_path() / name;
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
        return dir;
    }

    /// 测试期间把进程装扮成某个 rank，离开作用域后恢复「无 MPI」。
    struct MpiGuardScope
    {
        MpiGuardScope(int rank, int size)
        {
            opencal::communication::MpiGuardTestAccess::set(rank, size, size > 1);
        }
        ~MpiGuardScope()
        {
            opencal::communication::MpiGuardTestAccess::set(0, 1, false);
        }
        MpiGuardScope(const MpiGuardScope &) = delete;
        MpiGuardScope &operator=(const MpiGuardScope &) = delete;
    };

    std::size_t written_bytes(const std::filesystem::path &path)
    {
        std::error_code ec;
        const auto size = std::filesystem::file_size(path, ec);
        return ec ? 0u : static_cast<std::size_t>(size);
    }

    /// 串行单块：文件名必须与未分解时的既有布局一致。
    TEST(OutputNaming, SingleBlockSerialKeepsExistingNames)
    {
        const PieceKey key{}; // rank 0、块 0、既不分解也只有一块
        EXPECT_EQ(opencal::observers::naming::piece_stem("field", 5, 4, key), "field_step_0005");
        EXPECT_EQ(opencal::observers::naming::tagged_path("t_mean_velocity.csv", key),
                  "t_mean_velocity.csv");
        EXPECT_EQ(opencal::observers::naming::tagged_path("perf.csv", key), "perf.csv");
    }

    /// 分解运行的单块：只多出 rank，块号不进入名字。
    TEST(OutputNaming, DistributedSingleBlockAddsRankOnly)
    {
        const PieceKey key{2, 0, /*distributed=*/true, /*multi_block=*/false};
        EXPECT_EQ(opencal::observers::naming::piece_stem("field", 5, 4, key), "field_step_0005_r2");
        EXPECT_EQ(opencal::observers::naming::tagged_path("perf.csv", key), "perf_r2.csv");
    }

    /// 同一 rank 的多个块必须得到不同名字；rank 与块号都不冲突时才允许重名。
    TEST(OutputNaming, SameRankMultipleBlocksGetDistinctNames)
    {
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
    TEST(OutputNaming, EmptyBlockDoesNotChangeNames)
    {
        opencal::SimulationAssembly sim;
        sim.blocks.resize(1);
        sim.mpi_blocks.push_back(MpiBlockInfo{BlockDomain(2, 4, 4, 1, 0, 0, 0), 0});
        sim.mpi_blocks.push_back(MpiBlockInfo{BlockDomain(5, 4, 4, 1, 0, 0, 0), 0});
        ASSERT_TRUE(opencal::observers::naming::multi_block_output(sim));

        const std::string with_nodes =
            opencal::observers::naming::piece_stem("field", 1, 3, PieceKey{0, 5, true, true});

        // 把第二个块换成没有自有区节点的空块：块列表与归属未变，名字不能变。
        sim.mpi_blocks[1].block = BlockDomain(sim.mpi_blocks[1].block_id(), 2, 2, 1, 1, 0, 0);
        EXPECT_EQ(sim.mpi_blocks[1].block.num_inner_nodes(), 0u);
        EXPECT_TRUE(opencal::observers::naming::multi_block_output(sim));
        EXPECT_EQ(opencal::observers::naming::piece_stem("field", 1, 3, PieceKey{0, 5, true, true}),
                  with_nodes);
    }

    /// 单块运行不因分解结束而丢掉 rank：同一进程里多块时块号必须出现。
    TEST(OutputNaming, LocalBlocksAloneForceBlockSuffix)
    {
        opencal::SimulationAssembly sim;
        sim.blocks.resize(2);
        EXPECT_TRUE(opencal::observers::naming::multi_block_output(sim));
    }

    /// 目录名里的点不是扩展名：后缀必须插在文件名上。
    TEST(OutputNaming, RankSuffixIgnoresDotsInDirectoryNames)
    {
        const PieceKey key{1, 0, true, false};
        EXPECT_EQ(opencal::observers::naming::tagged_path("res.v2/perf.csv", key),
                  "res.v2/perf_r1.csv");
        EXPECT_EQ(opencal::observers::naming::tagged_path("perf", key), "perf_r1");
    }

    /// 性能日志每 rank 一份：两个 rank 的文件名必须不同，串行运行保持原名。
    TEST(OutputNaming, PerformanceFileIsUniquePerRank)
    {
        const auto name0 =
            opencal::observers::naming::tagged_path("perf.csv", PieceKey{0, 0, true, false});
        const auto name1 =
            opencal::observers::naming::tagged_path("perf.csv", PieceKey{1, 0, true, false});
        EXPECT_EQ(name0, "perf_r0.csv");
        EXPECT_EQ(name1, "perf_r1.csv");
        EXPECT_NE(name0, name1);
    }

    /// 同 rank 多块的真实落盘：两份 piece 都写成且互不覆盖。
    TEST(OutputNaming, MultiBlockPiecesAreWrittenSeparately)
    {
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
        EXPECT_EQ(piece3.filename().string(), opencal::observers::naming::piece_stem(
                                                  "field", 7, 4, PieceKey{0, 3, true, true}) +
                                                  ".vti");

        std::filesystem::remove_all(dir);
    }

    /// 分解快照的完整落盘：两片 + extras 写两个 .vti 与一个 .pvti，清单里的
    /// Source 全部命中磁盘，WholeExtent 与 piece 边界来自显式布局而不是块尺寸。
    TEST(OutputNaming, DecomposedSnapshotWritesPiecesAndManifestFromLayout)
    {
        const auto dir = fresh_dir("opencal_output_naming_decomposed");
        ObserverOutput out(dir.string());

        TestField f1(2, 2, 1);
        TestField f2(2, 2, 1);
        ScalarField s1(4);
        ScalarField s2(4);
        s1.values = {1.0, 2.0, 3.0, 4.0};
        s2.values = {5.0, 6.0, 7.0, 8.0};

        std::vector<opencal::observers::PieceSpec> pieces{
            {view_of(f1, 2, 2, 1), PieceKey{0, 3, true, true}},
            {view_of(f2, 2, 2, 1), PieceKey{0, 4, true, true}}};
        std::vector<std::vector<opencal::observers::SnapshotField>> extras{
            {{AnyFieldView(s1), ""}}, {{AnyFieldView(s2), ""}}};

        opencal::observers::SnapshotLayout layout;
        layout.global = {{0, 0, 0}, {4, 2, 1}};
        layout.halo = {1, 1, 0};
        layout.pieces = {{PieceKey{0, 3, true, true}, {{0, 0, 0}, {2, 2, 1}}},
                         {PieceKey{0, 4, true, true}, {{2, 0, 0}, {4, 2, 1}}}};

        ASSERT_TRUE(out.write_vti_snapshot("field", pieces, 7, 1.0, 1.0, 1.0, extras, layout, 4));

        const auto piece3 = dir / "field_step_0007_r0_b3.vti";
        const auto piece4 = dir / "field_step_0007_r0_b4.vti";
        const auto manifest = dir / "field_step_0007.pvti";
        ASSERT_TRUE(std::filesystem::exists(piece3));
        ASSERT_TRUE(std::filesystem::exists(piece4));
        ASSERT_TRUE(std::filesystem::exists(manifest));

        // 附加字段与主宏观场一起落盘：基线（单块同步写）的 DataArray 集合相同。
        std::vector<AnyFieldView> baseline_fields{AnyFieldView(f1), AnyFieldView(s1)};
        out.write_vti_snapshot("baseline", view_of(f1, 2, 2, 1), 7, 1.0, 1.0, 1.0, baseline_fields,
                               4);
        const auto expected = array_names(read_text(dir / "baseline_step_0007.vti"));
        EXPECT_EQ(array_names(read_text(piece3)), expected);
        EXPECT_EQ(array_names(read_text(piece4)), expected);

        // 清单只声明一片的字段，但 Source 必须全部指向真实落盘文件；WholeExtent
        // 与每片的 Extent 来自 layout（含 halo），不是块内数组尺寸。
        const std::string pvti = read_text(manifest);
        const char *real_type =
            sizeof(opencal::core::real_t) == sizeof(double) ? "Float64" : "Float32";
        const std::string expected_pvti =
            std::string("<?xml version=\"1.0\"?>\n"
                        "<VTKFile type=\"PImageData\" version=\"1.0\" byte_order=\"BigEndian\">\n"
                        "  <PImageData WholeExtent=\"-1 4 -1 2 0 0\" GhostLevel=\"0\" "
                        "Origin=\"0 0 0\" Spacing=\"1 1 1\">\n"
                        "    <PPointData Scalars=\"rho\" Vectors=\"Velocity\">\n"
                        "      <PDataArray type=\"") +
            real_type +
            "\" Name=\"rho\" NumberOfComponents=\"1\"/>\n"
            "      <PDataArray type=\"" +
            real_type +
            "\" Name=\"pressure\" NumberOfComponents=\"1\"/>\n"
            "      <PDataArray type=\"" +
            real_type +
            "\" Name=\"Velocity\" NumberOfComponents=\"3\"/>\n"
            "    </PPointData>\n"
            "    <Piece Extent=\"0 1 0 1 0 0\" Source=\"field_step_0007_r0_b3.vti\"/>\n"
            "    <Piece Extent=\"2 3 0 1 0 0\" Source=\"field_step_0007_r0_b4.vti\"/>\n"
            "  </PImageData>\n"
            "</VTKFile>\n";
        EXPECT_EQ(pvti, expected_pvti);
        // 清单没有 FieldData 段（Step 只属于每片），其余数组集合与 piece 一致。
        auto manifest_names = array_names(pvti);
        manifest_names.erase(std::remove(manifest_names.begin(), manifest_names.end(), "Step"),
                             manifest_names.end());
        auto piece_names = expected;
        piece_names.erase(std::remove(piece_names.begin(), piece_names.end(), "Step"),
                          piece_names.end());
        EXPECT_EQ(manifest_names, piece_names);

        for (const char *source : {"field_step_0007_r0_b3.vti", "field_step_0007_r0_b4.vti"})
            EXPECT_TRUE(std::filesystem::exists(dir / source));

        std::filesystem::remove_all(dir);
    }

    /// rank 0 没有任何本地片时仍需发布清单，否则其它 rank 的片在 PVTI 中不可见。
    TEST(OutputNaming, RankZeroWithoutPiecesStillPublishesManifest)
    {
        const auto dir = fresh_dir("opencal_output_naming_empty_rank");
        ObserverOutput out(dir.string());
        std::vector<opencal::observers::PieceSpec> pieces;
        std::vector<std::vector<opencal::observers::SnapshotField>> extras;
        opencal::observers::SnapshotLayout layout;
        layout.global = {{0, 0, 0}, {4, 2, 1}};
        layout.halo = {1, 1, 0};
        layout.pieces = {{PieceKey{0, 3, true, true}, {{0, 0, 0}, {2, 2, 1}}},
                         {PieceKey{0, 4, true, true}, {{2, 0, 0}, {4, 2, 1}}}};

        EXPECT_FALSE(out.write_vti_snapshot("field", pieces, 7, 1.0, 1.0, 1.0, extras, layout, 4));
        const auto manifest = dir / "field_step_0007.pvti";
        ASSERT_TRUE(std::filesystem::exists(manifest));
        const std::string pvti = read_text(manifest);
        EXPECT_NE(pvti.find("Source=\"field_step_0007_r0_b3.vti\""), std::string::npos);
        EXPECT_NE(pvti.find("Source=\"field_step_0007_r0_b4.vti\""), std::string::npos);
        std::filesystem::remove_all(dir);
    }

    /// 分布式清单引用的每个片都必须能在 layout 中找到，缺片时显式失败。
    TEST(OutputNaming, DistributedPieceMissingFromLayoutFails)
    {
        const auto dir = fresh_dir("opencal_output_naming_missing_piece");
        ObserverOutput out(dir.string());
        constexpr Index kMissingBlock = 9;
        TestField f1(2, 2, 1);
        std::vector<opencal::observers::PieceSpec> pieces{
            {view_of(f1, 2, 2, 1), PieceKey{0, kMissingBlock, true, true}}};
        std::vector<std::vector<opencal::observers::SnapshotField>> extras(1);
        opencal::observers::SnapshotLayout layout;
        layout.global = {{0, 0, 0}, {4, 2, 1}};
        layout.halo = {1, 1, 0};
        layout.pieces = {{PieceKey{0, 3, true, true}, {{0, 0, 0}, {2, 2, 1}}}};

        EXPECT_THROW(out.write_vti_snapshot("field", pieces, 7, 1.0, 1.0, 1.0, extras, layout, 4),
                     opencal::ConfigValidationFailed);
        std::filesystem::remove_all(dir);
    }

    /// 空盒与尺寸失配的 VTK/PVTI 几何在写盘前显式拒绝。
    TEST(OutputNaming, VtkAdaptersRejectEmptyOrMismatchedPieceGeometry)
    {
        opencal::io::VtkImageSnapshot snapshot =
            opencal::io::VtkImageSnapshot::piece("dummy.vti", 2, 2, 1);
        EXPECT_THROW(snapshot.set_region({{0, 0, 0}, {3, 2, 1}}, {{0, 0, 0}, {4, 2, 1}}, {0, 0, 0}),
                     opencal::ConfigValidationFailed);
        EXPECT_THROW(snapshot.set_region({{0, 0, 0}, {2, 2, 1}}, {{0, 0, 0}, {0, 0, 0}}, {0, 0, 0}),
                     opencal::ConfigValidationFailed);
        EXPECT_THROW(
            snapshot.set_region({{0, 0, 0}, {2, 2, 1}}, {{0, 0, 0}, {4, 2, 1}}, {-1, 0, 0}),
            opencal::ConfigValidationFailed);

        EXPECT_THROW(opencal::io::VtkPvtiWriter("dummy.pvti", {{0, 0, 0}, {0, 0, 0}}, {0, 0, 0}),
                     opencal::ConfigValidationFailed);
        opencal::io::VtkPvtiWriter pvti("dummy.pvti", {{0, 0, 0}, {4, 2, 1}}, {1, 1, 0});
        EXPECT_THROW(pvti.add_piece("a.vti", {{0, 0, 0}, {0, 2, 1}}),
                     opencal::ConfigValidationFailed);
        EXPECT_THROW(pvti.add_piece("a.vti", {{0, 0, 0}, {6, 2, 1}}),
                     opencal::ConfigValidationFailed);
        EXPECT_THROW(pvti.add_piece("", {{0, 0, 0}, {2, 2, 1}}), opencal::ConfigValidationFailed);
    }

    /// 同一 rank 上的块必须共享同一 halo 宽度，异构 halo 在配置期拒绝。
    TEST(OutputNaming, FieldSnapshotRejectsHeterogeneousHalo)
    {
        constexpr Index kHeteroGlobalNx = 8;
        constexpr int kHeteroSteps = 10;
        const auto dir = fresh_dir("opencal_output_naming_hetero_halo");
        opencal::SimulationAssembly sim;
        sim.global_domain.Nx = kHeteroGlobalNx;
        sim.global_domain.Ny = 4;
        sim.global_domain.Nz = 1;
        sim.mpi_blocks.push_back(
            MpiBlockInfo{BlockDomain(0, 4, 4, 1, 1, 1, 0, 0, 0, 0, 0, false, false, false), 0});
        sim.mpi_blocks.push_back(
            MpiBlockInfo{BlockDomain(1, 4, 4, 1, 2, 1, 0, 2, 0, 0, 0, false, false, false), 1});

        opencal::Config run_config;
        opencal::preprocessing::PreprocessingResult prep;
        opencal::pipeline::Driver driver;
        opencal::observers::EmptyObservationServices services;
        opencal::pipeline::ObserverFactoryArgs args{cfg::View{nullptr},
                                                    kHeteroSteps,
                                                    std::string("field"),
                                                    dir.string(),
                                                    sim,
                                                    run_config,
                                                    prep,
                                                    driver,
                                                    services};
        opencal::observers::FieldSnapshotObserver observer;
        EXPECT_THROW(observer.configure_impl(args), opencal::ConfigValidationFailed);
        std::filesystem::remove_all(dir);
    }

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

    /// 性能日志的每 rank 路径必须来自 configure_impl 本身：这是唯一决定写哪个
    /// 文件的地方，只测 naming::tagged_path 不能发现观察器忘了调用它。
    TEST(OutputNaming, PerformanceObserverWritesPerRankPath)
    {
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
        opencal::pipeline::ObserverFactoryArgs args{cfg::View{nullptr},
                                                    10,
                                                    std::string("perf.csv"),
                                                    std::string("out"),
                                                    sim,
                                                    run_config,
                                                    prep,
                                                    driver,
                                                    services};

        opencal::observers::PerformanceObserver observer;
        observer.configure_impl(args);

        EXPECT_EQ(observer.output_path(), "perf_r1.csv");
        // 吞吐分母是本 rank 的自有区节点，不是全局格点数。
        EXPECT_EQ(observer.counted_nodes(), 16u);
    }

    /// 串行运行保持原名：同一条 configure_impl 路径在无 MPI 时不加后缀。
    TEST(OutputNaming, PerformanceObserverKeepsPlainNameWhenSerial)
    {
        opencal::SimulationAssembly sim;
        sim.blocks.resize(1);
        sim.blocks[0].nx = 2;
        sim.blocks[0].ny = 2;
        sim.blocks[0].nz = 1;

        opencal::Config run_config;
        opencal::preprocessing::PreprocessingResult prep;
        opencal::pipeline::Driver driver;
        opencal::observers::EmptyObservationServices services;
        opencal::pipeline::ObserverFactoryArgs args{cfg::View{nullptr},
                                                    10,
                                                    std::string("perf.csv"),
                                                    std::string("out"),
                                                    sim,
                                                    run_config,
                                                    prep,
                                                    driver,
                                                    services};

        opencal::observers::PerformanceObserver observer;
        observer.configure_impl(args);

        EXPECT_EQ(observer.output_path(), "perf.csv");
        EXPECT_EQ(observer.counted_nodes(), 4u);
    }

    /// 能谱的全局结果只有一份：rank 0 负责创建与追加文件，其他 rank 仍必须
    /// 走 stage_spectrum（集合归约不能跳过），但不能创建或改写同一路径。
    struct SpectrumStubServices final : opencal::observers::IObservationServices,
                                        opencal::observers::IMomentServices
    {
        mutable int stage_calls = 0;

        const IMomentServices *moment() const override
        {
            return this;
        }
        double kinetic_energy() const override
        {
            return 0.0;
        }
        void stage_spectrum(opencal::observers::MomentSpectrumStage &stage) const override
        {
            ++stage_calls;
            stage.nx = 4;
            stage.ny = 4;
            stage.nz = 1;
            stage.dim = 2;
            stage.velocity.assign(4 * 4 * 2, real_t(1));
        }
        std::array<real_t, 3> wall_force() const override
        {
            return {real_t(0), real_t(0), real_t(0)};
        }
    };

    void run_spectrum_rank(int rank, const std::filesystem::path &path,
                           const std::filesystem::path &dir, SpectrumStubServices &services)
    {
        MpiGuardScope mpi(rank, 2);
        opencal::SimulationAssembly sim;
        opencal::Config run_config;
        opencal::preprocessing::PreprocessingResult prep;
        opencal::pipeline::Driver driver;
        opencal::pipeline::ObserverFactoryArgs args{
            cfg::View{nullptr}, 1,    path.string(), dir.string(), sim,
            run_config,         prep, driver,        services};
        opencal::observers::KineticEnergySpectrum observer;
        observer.configure_impl(args);
        observer.process(1, 0);
    }

    TEST(OutputNaming, KineticEnergySpectrumOnlyRootRankWritesFile)
    {
        const auto dir = fresh_dir("opencal_output_spectrum_writer");
        const auto path = dir / "energy_spectrum.csv";

        SpectrumStubServices root;
        run_spectrum_rank(0, path, dir, root);
        ASSERT_TRUE(std::filesystem::exists(path));
        const std::string written = read_text(path);
        EXPECT_NE(written.find("Step,Shell,Energy"), std::string::npos);
        EXPECT_GT(written.size(), std::string("Step,Shell,Energy\n").size());
        EXPECT_EQ(root.stage_calls, 1);

        // 非 root：仍然参与 staging 归约，但既不打开也不追加 rank 0 的文件。
        SpectrumStubServices worker;
        run_spectrum_rank(1, path, dir, worker);
        EXPECT_EQ(worker.stage_calls, 1);
        EXPECT_EQ(read_text(path), written);

        // 非 root 单独指向另一路径时也不能创建文件。
        const auto worker_only = dir / "worker_only.csv";
        SpectrumStubServices worker2;
        run_spectrum_rank(1, worker_only, dir, worker2);
        EXPECT_FALSE(std::filesystem::exists(worker_only));

        std::filesystem::remove_all(dir);
    }

    /// 能谱文件打开失败属于 Fatal：立即模式在发布时抛出，绑定执行器时由 drain
    /// 上报；所有 rank 仍先参与集合归约，不因 root 失败而跳过或挂死。
    TEST(OutputNaming, KineticEnergySpectrumOpenFailureIsFatal)
    {
        const auto dir = fresh_dir("opencal_output_spectrum_open_failure");
        const auto path = dir / "energy_spectrum.csv";
        // 同名目录占位：ofstream 打开必然失败，不依赖权限设置且可移植。
        std::filesystem::create_directories(path);

        // 立即模式：configure 不抛（否则其余 rank 等不到 root 的归约），
        // process 先参与归约再抛出。
        {
            MpiGuardScope mpi(0, 1);
            opencal::SimulationAssembly sim;
            opencal::Config run_config;
            opencal::preprocessing::PreprocessingResult prep;
            opencal::pipeline::Driver driver;
            SpectrumStubServices services;
            opencal::pipeline::ObserverFactoryArgs args{
                cfg::View{nullptr}, 1,    path.string(), dir.string(), sim,
                run_config,         prep, driver,        services};
            opencal::observers::KineticEnergySpectrum observer;
            EXPECT_NO_THROW(observer.configure_impl(args));
            EXPECT_THROW(observer.process(1, 0), std::runtime_error);
            EXPECT_EQ(services.stage_calls, 1);
        }

        // 绑定执行器：process 不抛，失败由 drain 按 SpectrumAppend Fatal 上报。
        {
            MpiGuardScope mpi(0, 2);
            opencal::SimulationAssembly sim;
            sim.io_queue = std::make_shared<opencal::io::AsyncExportQueue>(
                /*num_threads=*/1, /*threshold_bytes=*/0);
            opencal::Config run_config;
            opencal::preprocessing::PreprocessingResult prep;
            opencal::pipeline::Driver driver;
            SpectrumStubServices services;
            opencal::pipeline::ObserverFactoryArgs args{
                cfg::View{nullptr}, 1,    path.string(), dir.string(), sim,
                run_config,         prep, driver,        services};
            opencal::observers::KineticEnergySpectrum observer;
            observer.configure_impl(args);
            EXPECT_NO_THROW(observer.process(1, 0));
            EXPECT_EQ(services.stage_calls, 1);
            EXPECT_FALSE(sim.io_queue->drain());
            EXPECT_EQ(sim.io_queue->failure_class(), opencal::io::ArtifactClass::SpectrumAppend);
            EXPECT_EQ(sim.io_queue->failure_step(), static_cast<Index>(1));
            EXPECT_EQ(sim.io_queue->failure_path(), path.string());
        }

        // 非 root：即使路径打不开也不触碰文件，仍走完 stage_spectrum 归约。
        {
            MpiGuardScope mpi(1, 2);
            opencal::SimulationAssembly sim;
            opencal::Config run_config;
            opencal::preprocessing::PreprocessingResult prep;
            opencal::pipeline::Driver driver;
            SpectrumStubServices services;
            opencal::pipeline::ObserverFactoryArgs args{
                cfg::View{nullptr}, 1,    path.string(), dir.string(), sim,
                run_config,         prep, driver,        services};
            opencal::observers::KineticEnergySpectrum observer;
            observer.configure_impl(args);
            EXPECT_NO_THROW(observer.process(1, 0));
            EXPECT_EQ(services.stage_calls, 1);
        }

        std::filesystem::remove_all(dir);
    }

    /// configure 打开失败但在运行结束前从未被调度时，finalize 仍须按
    /// SpectrumAppend Fatal 上报；只由写出 rank 发布一次，非 root 不误报。
    TEST(OutputNaming, KineticEnergySpectrumOpenFailureReportedWithoutSampling)
    {
        const auto dir = fresh_dir("opencal_output_spectrum_open_failure_unsampled");
        const auto path = dir / "energy_spectrum.csv";
        std::filesystem::create_directories(path);

        // 立即模式：finalize 发布必败产物并抛出；重复调用保持幂等。
        {
            MpiGuardScope mpi(0, 1);
            opencal::SimulationAssembly sim;
            opencal::Config run_config;
            opencal::preprocessing::PreprocessingResult prep;
            opencal::pipeline::Driver driver;
            SpectrumStubServices services;
            opencal::pipeline::ObserverFactoryArgs args{
                cfg::View{nullptr}, 1,    path.string(), dir.string(), sim,
                run_config,         prep, driver,        services};
            opencal::observers::KineticEnergySpectrum observer;
            EXPECT_NO_THROW(observer.configure_impl(args));
            EXPECT_EQ(services.stage_calls, 0);
            EXPECT_THROW(observer.finalize(), std::runtime_error);
            EXPECT_NO_THROW(observer.finalize());
            EXPECT_EQ(services.stage_calls, 0);
        }

        // 绑定执行器：finalize 只入队，失败由 drain 按类别/步号/路径上报。
        {
            MpiGuardScope mpi(0, 2);
            opencal::SimulationAssembly sim;
            sim.io_queue = std::make_shared<opencal::io::AsyncExportQueue>(
                /*num_threads=*/1, /*threshold_bytes=*/0);
            opencal::Config run_config;
            opencal::preprocessing::PreprocessingResult prep;
            opencal::pipeline::Driver driver;
            SpectrumStubServices services;
            opencal::pipeline::ObserverFactoryArgs args{
                cfg::View{nullptr}, 1,    path.string(), dir.string(), sim,
                run_config,         prep, driver,        services};
            opencal::observers::KineticEnergySpectrum observer;
            observer.configure_impl(args);
            EXPECT_NO_THROW(observer.finalize());
            EXPECT_FALSE(sim.io_queue->drain());
            EXPECT_EQ(sim.io_queue->failure_class(), opencal::io::ArtifactClass::SpectrumAppend);
            EXPECT_EQ(sim.io_queue->failure_step(), static_cast<Index>(0));
            EXPECT_EQ(sim.io_queue->failure_path(), path.string());
        }

        // 非 root：不打开文件也不发布失败，仍不触碰路径。
        {
            MpiGuardScope mpi(1, 2);
            opencal::SimulationAssembly sim;
            opencal::Config run_config;
            opencal::preprocessing::PreprocessingResult prep;
            opencal::pipeline::Driver driver;
            SpectrumStubServices services;
            opencal::pipeline::ObserverFactoryArgs args{
                cfg::View{nullptr}, 1,    path.string(), dir.string(), sim,
                run_config,         prep, driver,        services};
            opencal::observers::KineticEnergySpectrum observer;
            observer.configure_impl(args);
            EXPECT_NO_THROW(observer.finalize());
            EXPECT_EQ(services.stage_calls, 0);
        }

        std::filesystem::remove_all(dir);
    }

    /// 吞吐分母只统计自有区：halo 是相邻块的副本，计入会把其他 rank 的格子算到
    /// 本进程头上，也会让 MLUPS 随分解方式漂移。
    TEST(OutputNaming, ThroughputDenominatorCountsOwnedNodesOnly)
    {
        opencal::SimulationAssembly sim;
        sim.blocks.resize(2);
        for (std::size_t i = 0; i < sim.blocks.size(); ++i)
        {
            sim.blocks[i].distributed = true;
            // nx=6 且 x 向 halo=1：自有区 4 个，y 向 4 个。块尺寸与 domain() 保持
            // 一致，避免 num_nodes() 与自有区节点数讲两个故事。
            sim.blocks[i].info.block = BlockDomain(static_cast<Index>(i), 6, 4, 1, 1, 0, 0);
            sim.blocks[i].nx = 6;
            sim.blocks[i].ny = 4;
            sim.blocks[i].nz = 1;
            EXPECT_EQ(sim.blocks[i].num_nodes(), 24u);
            EXPECT_EQ(sim.blocks[i].domain().num_inner_nodes(), 16u);
        }
        EXPECT_EQ(opencal::observers::SamplingView().owning_node_count(sim), 32u);

        // 静态加密的细层块也被推进：分母必须把细层自有区计入，否则复合网格
        // 的 MLUPS 被高估。
        sim.fine_level = std::make_shared<opencal::SimulationAssembly>();
        sim.fine_level->blocks.resize(1);
        sim.fine_level->blocks[0].distributed = true;
        sim.fine_level->blocks[0].info.block = BlockDomain(0, 8, 4, 1, 1, 0, 0);
        sim.fine_level->blocks[0].nx = 8;
        sim.fine_level->blocks[0].ny = 4;
        sim.fine_level->blocks[0].nz = 1;
        EXPECT_EQ(sim.fine_level->blocks[0].domain().num_inner_nodes(), 24u);
        EXPECT_EQ(opencal::observers::SamplingView().owning_node_count(sim), 56u);
    }

    /// 复合网格的混合层输出（时间平均场）沿用块后缀，单层快照则按层各自判定：
    /// 两层共享块号，只有混合通道必须带后缀避免覆盖。
    TEST(OutputNaming, CompositeOutputUsesBlockSuffixOnlyForMixedChannels)
    {
        opencal::SimulationAssembly sim;
        sim.blocks.resize(1);
        sim.blocks[0].nx = 4;
        sim.blocks[0].ny = 4;
        sim.blocks[0].nz = 1;
        EXPECT_FALSE(opencal::observers::naming::multi_block_output(sim));
        EXPECT_FALSE(opencal::observers::naming::level_multi_block(sim));

        sim.fine_level = std::make_shared<opencal::SimulationAssembly>();
        sim.fine_level->blocks.resize(1);
        sim.fine_level->blocks[0].nx = 4;
        sim.fine_level->blocks[0].ny = 4;
        sim.fine_level->blocks[0].nz = 1;
        EXPECT_TRUE(opencal::observers::naming::multi_block_output(sim));
        EXPECT_FALSE(opencal::observers::naming::level_multi_block(sim));
        EXPECT_FALSE(opencal::observers::naming::level_multi_block(*sim.fine_level));
    }

    /// 元数据只有 rank 0 写；力矩表示没有常驻宏观视图，也必须产出 naming 段。
    TEST(OutputNaming, RunManifestIsRankZeroOnlyAndListsNaming)
    {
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

        const std::string text = read_text(manifest);
        EXPECT_NE(text.find("naming:"), std::string::npos);
        EXPECT_NE(text.find("performance:"), std::string::npos);

        std::filesystem::remove_all(dir);
    }

} // namespace
