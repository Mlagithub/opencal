#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/any_field_view.hpp>
#include <OpenCAL/domain/macro_field_view.hpp>
#include <OpenCAL/observers/block_sampling.hpp>
#include <OpenCAL/observers/convergence_monitor.hpp>
#include <OpenCAL/observers/statistics_convergence_monitor.hpp>

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace opencal::communication
{

    /// 单测改写本进程的 rank 观测量，用来验证多 rank 输出只由 rank 0 创建。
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
    /// Round-off budget of the build's compute precision.  The values on this
    /// path travel through core::real_t, so an exact comparison only holds in
    /// a double-precision build.
    constexpr double kRealTol = std::is_same_v<opencal::core::real_t, float> ? 1e-6 : 1e-12;

    template <class A, class B> void expect_close(A a, B b)
    {
        EXPECT_NEAR(a, b, kRealTol);
    }
} // namespace

namespace
{

    using opencal::core::Index;
    using opencal::core::real_t;
    using opencal::domain::AnyFieldView;
    using opencal::domain::MacroFieldView;
    using opencal::domain::VecGroupInfo;
    using opencal::observers::ConvergenceMonitor;
    using opencal::observers::SampleTarget;
    using opencal::observers::StatisticsConvergenceMonitor;

    /// Minimal field exposing the components MacroFieldView needs.
    struct TestField
    {
        std::vector<real_t> rho{1.0, 1.0, 1.0};
        std::vector<real_t> ux{0.0, 0.0, 0.0};
        std::vector<real_t> uy{0.0, 0.0, 0.0};
        std::vector<real_t> uz{0.0, 0.0, 0.0};

        Index num_nodes() const
        {
            return static_cast<Index>(rho.size());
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

        VecGroupInfo vec_group(int) const
        {
            return VecGroupInfo{"Velocity", 1, 2, 3};
        }
    };

    MacroFieldView view_of(const TestField &field)
    {
        return MacroFieldView(AnyFieldView(field), field.num_nodes(), 1, 1);
    }

    /// 一块的采样输入；空节点表表示整块视图。
    SampleTarget sample_of(const TestField &field, std::vector<Index> nodes = {})
    {
        SampleTarget sample;
        if (field.num_nodes() > 0)
            sample.grid_geometry =
                std::make_shared<opencal::domain::GridGeometry>(field.num_nodes(), 1, 1);
        sample.macro = [&field]() -> std::optional<MacroFieldView> { return view_of(field); };
        sample.nodes = std::move(nodes);
        return sample;
    }

    TEST(ConvergenceMonitor, RelativeL2AndLinfOfVelocityChange)
    {
        TestField field;
        ConvergenceMonitor monitor({sample_of(field)},
                                   /*interval=*/2, /*tolerance=*/1e-3);
        monitor.set_warmup_steps(0);

        field.ux[0] = 1.0;
        monitor.process(2, 1);

        field.ux[0] = 1.1;
        monitor.process(4, 0);

        // sqrt((0.1)^2 / (1.1)^2) and 0.1/1.1
        EXPECT_NEAR(monitor.residual(), 0.1 / 1.1, kRealTol);
        EXPECT_NEAR(monitor.residual_linf(), 0.1 / 1.1, kRealTol);
        EXPECT_NEAR(monitor.last_raw_diff(), 0.1, kRealTol);
        EXPECT_FALSE(monitor.has_converged());
    }

    TEST(ConvergenceMonitor, OnlySampledFluidNodesContribute)
    {
        TestField field;
        ConvergenceMonitor monitor({sample_of(field, {1})},
                                   /*interval=*/2, /*tolerance=*/1e-3);
        monitor.set_warmup_steps(0);

        field.ux[1] = 1.0;
        monitor.process(2, 1);

        field.ux[0] = 100.0; // not sampled
        field.ux[1] = 1.2;
        monitor.process(4, 0);

        EXPECT_NEAR(monitor.residual(), 0.2 / 1.2, kRealTol);
    }

    /// 两块各自的节点表都要进残差：只取一块会让残差随分解方式变化。
    TEST(ConvergenceMonitor, MultiBlockResidualCombinesEveryBlocksNodes)
    {
        TestField first;  // 块 A：节点 {0, 1}
        TestField second; // 块 B：节点 {2}

        ConvergenceMonitor monitor({sample_of(first, {0, 1}), sample_of(second, {2})},
                                   /*interval=*/2, /*tolerance=*/1e-3);
        monitor.set_warmup_steps(0);

        first.ux = {1.0, 0.0, 1000.0};  // 节点 2 不参与块 A
        second.ux = {1000.0, 0.0, 2.0}; // 节点 0 不参与块 B
        monitor.process(2, 1);

        first.ux = {1.5, 0.0, 1000.0};
        second.ux = {1000.0, 0.0, 3.0};
        monitor.process(4, 0);

        // Σ|Δu|² = 0.25 + 1，Σ|u|² = 2.25 + 9 → R_L2 = sqrt(1.25/11.25) = 1/3
        EXPECT_NEAR(monitor.residual(), 1.0 / 3.0, kRealTol);
        EXPECT_NEAR(monitor.residual_linf(), 1.0 / 3.0, kRealTol);
        EXPECT_NEAR(monitor.last_raw_diff(), 1.0, kRealTol);
    }

    TEST(ConvergenceMonitor, AbsoluteModeConvergesOnSmallChange)
    {
        TestField field;
        ConvergenceMonitor monitor({sample_of(field)},
                                   /*interval=*/2, /*tolerance=*/1e-3);
        monitor.set_warmup_steps(0);

        field.ux[0] = 1.0;
        monitor.process(2, 1);
        monitor.process(4, 0); // unchanged field

        EXPECT_NEAR(monitor.residual(), 0.0, kRealTol);
        EXPECT_TRUE(monitor.has_converged());
    }

    TEST(StatisticsConvergenceMonitor, ConstantEnergyConverges)
    {
        TestField field;
        field.ux[0] = 1.0;
        field.ux[1] = 1.0;
        field.ux[2] = 1.0;

        StatisticsConvergenceMonitor monitor({sample_of(field)},
                                             /*check_interval=*/2, /*window_size=*/2,
                                             /*tolerance=*/1e-5);

        monitor.process(152, 1);
        monitor.process(154, 0);

        EXPECT_NEAR(monitor.relative_std(), 0.0, kRealTol);
        EXPECT_TRUE(monitor.has_converged());
    }

    /// 平均能量是「所有块的能量之和 ÷ 所有块的节点数之和」，与手工值逐位相等。
    TEST(StatisticsConvergenceMonitor, AverageEnergySumsEveryBlock)
    {
        TestField first;  // 块 A：节点 {0, 1}
        TestField second; // 块 B：节点 {2}

        first.ux = {2.0, 2.0, 1000.0};
        second.ux = {1000.0, 0.0, 1.0};

        StatisticsConvergenceMonitor monitor({sample_of(first, {0, 1}), sample_of(second, {2})},
                                             /*check_interval=*/2, /*window_size=*/2,
                                             /*tolerance=*/1e-5);
        monitor.set_warmup_steps(0);

        monitor.process(2, 1);
        monitor.process(4, 0);

        // (0.5·2²·2 + 0.5·1²) / 3 = 4.5 / 3
        EXPECT_EQ(monitor.mean_energy(), static_cast<real_t>(1.5));
        EXPECT_EQ(monitor.relative_std(), static_cast<real_t>(0.0));
        EXPECT_TRUE(monitor.has_converged());
    }

    TEST(StatisticsConvergenceMonitor, NoVerdictDuringWarmup)
    {
        TestField field;
        field.ux[0] = 1.0;
        field.ux[1] = 1.0;
        field.ux[2] = 1.0;

        StatisticsConvergenceMonitor monitor({sample_of(field)},
                                             /*check_interval=*/2, /*window_size=*/2,
                                             /*tolerance=*/1e-5,
                                             /*warmup_steps=*/200);

        monitor.process(150, 0);
        monitor.process(152, 0);

        // Window is full and Ïƒ/E is zero, but the transient gate holds the verdict.
        EXPECT_NEAR(monitor.relative_std(), 0.0, kRealTol);
        EXPECT_FALSE(monitor.has_converged());

        monitor.process(202, 0);
        monitor.process(204, 0);
        EXPECT_TRUE(monitor.has_converged());
    }

    TEST(ConvergenceMonitor, WarmupReportsResidualWithoutVerdict)
    {
        TestField field;
        ConvergenceMonitor monitor({sample_of(field)},
                                   /*interval=*/2, /*tolerance=*/1e-3);
        monitor.set_warmup_steps(10);

        field.ux[0] = 1.0;
        monitor.process(2, 1);

        field.ux[0] = 1.1;
        monitor.process(4, 0); // inside warmup: sampled, but no verdict

        EXPECT_NEAR(monitor.residual(), 0.1 / 1.1, kRealTol);
        EXPECT_FALSE(monitor.has_converged());

        field.ux[0] = 1.1;      // unchanged since the previous sample
        monitor.process(12, 0); // past warmup

        EXPECT_NEAR(monitor.residual(), 0.0, kRealTol);
        EXPECT_TRUE(monitor.has_converged());
    }

    /// 缺视图时整次采样作废：不能改动参考场或已报告的残差，视图恢复后
    /// 下一次比较仍以作废前的参考为基准。
    TEST(ConvergenceMonitor, MissingViewSkipsSampleWithoutPollutingReference)
    {
        TestField field;
        bool available = true;
        SampleTarget sample;
        sample.grid_geometry =
            std::make_shared<opencal::domain::GridGeometry>(field.num_nodes(), 1, 1);
        sample.macro = [&]() -> std::optional<MacroFieldView>
        {
            if (!available)
                return std::nullopt;
            return view_of(field);
        };

        ConvergenceMonitor monitor({sample}, /*interval=*/2, /*tolerance=*/1e-3);
        monitor.set_warmup_steps(0);

        field.ux[0] = 1.0;
        monitor.process(2, 1); // establishes the reference

        field.ux[0] = 1.1;
        available = false;
        monitor.process(4, 0);
        EXPECT_NEAR(monitor.residual(), 1.0, kRealTol);
        EXPECT_FALSE(monitor.has_converged());

        available = true;
        field.ux[0] = 1.2;
        monitor.process(6, 0);
        // 参考场仍是 1.0，而不是被跳过的 1.1。
        EXPECT_NEAR(monitor.residual(), 0.2 / 1.2, kRealTol);
        EXPECT_NEAR(monitor.residual_linf(), 0.2 / 1.2, kRealTol);
    }

    /// 首次采样缺视图时不建立参考；恢复后所有 rank 一起从恢复的那一步建立
    /// 参考，再下一步才给出残差。
    TEST(ConvergenceMonitor, MissingViewAtReferenceSampleRecovers)
    {
        TestField field;
        bool available = false;
        SampleTarget sample;
        sample.grid_geometry =
            std::make_shared<opencal::domain::GridGeometry>(field.num_nodes(), 1, 1);
        sample.macro = [&]() -> std::optional<MacroFieldView>
        {
            if (!available)
                return std::nullopt;
            return view_of(field);
        };

        ConvergenceMonitor monitor({sample}, /*interval=*/2, /*tolerance=*/1e-3);
        monitor.set_warmup_steps(0);

        field.ux[0] = 1.0;
        monitor.process(2, 1);
        EXPECT_NEAR(monitor.residual(), 1.0, kRealTol);

        available = true;
        monitor.process(4, 0); // establishes the reference
        field.ux[0] = 1.1;
        monitor.process(6, 0);
        EXPECT_NEAR(monitor.residual(), 0.1 / 1.1, kRealTol);
    }

    /// 本 rank 没有可采样节点（count == 0）不算缺视图：贡献 0 并照常参与
    /// 归约，残差仍按全局值更新而不是保留作废前的值。
    TEST(ConvergenceMonitor, EmptySampleContributesZeroWithoutInvalidating)
    {
        TestField empty;
        empty.rho.clear();
        empty.ux.clear();
        empty.uy.clear();
        empty.uz.clear();

        SampleTarget sample;
        sample.macro = [&empty]() -> std::optional<MacroFieldView> { return view_of(empty); };

        ConvergenceMonitor monitor({sample}, /*interval=*/2, /*tolerance=*/1e-3);
        monitor.set_warmup_steps(0);
        monitor.process(2, 1);

        EXPECT_NEAR(monitor.residual(), 0.0, kRealTol);
        EXPECT_TRUE(monitor.has_converged());
    }

    namespace
    {

        struct MpiRankScope
        {
            MpiRankScope(int rank, int size)
            {
                opencal::communication::MpiGuardTestAccess::set(rank, size, size > 1);
            }
            ~MpiRankScope()
            {
                opencal::communication::MpiGuardTestAccess::set(0, 1, false);
            }
            MpiRankScope(const MpiRankScope &) = delete;
            MpiRankScope &operator=(const MpiRankScope &) = delete;
        };

        std::filesystem::path monitor_temp_dir(const char *name)
        {
            auto dir = std::filesystem::temp_directory_path() / name;
            std::filesystem::remove_all(dir);
            std::filesystem::create_directories(dir);
            return dir;
        }

    } // namespace

    /// 残差 CSV 是全局归约结果：非 root 打开会截断/交错同一文件，因此只有
    /// rank 0 创建与追加。
    TEST(ConvergenceMonitor, CsvOutputOnlyOpenedByRootRank)
    {
        const auto dir = monitor_temp_dir("opencal_convergence_csv_rank");
        const auto path = dir / "convergence.csv";

        {
            MpiRankScope mpi(1, 2);
            TestField field;
            ConvergenceMonitor monitor({sample_of(field)}, 1, 1e-3);
            monitor.set_csv_output(path.string());
            EXPECT_FALSE(std::filesystem::exists(path));
        }
        {
            TestField field;
            ConvergenceMonitor monitor({sample_of(field)}, 1, 1e-3);
            monitor.process(1, 0);
            EXPECT_FALSE(std::filesystem::exists(path));
        }

        {
            MpiRankScope mpi(0, 2);
            TestField field;
            ConvergenceMonitor monitor({sample_of(field)}, 1, 1e-3);
            monitor.set_csv_output(path.string());
            EXPECT_TRUE(std::filesystem::exists(path));
        }
        {
            TestField field;
            ConvergenceMonitor monitor({sample_of(field)}, 1, 1e-3);
            // 以 root 打开并写一行，用于验证非 root 没有改写这份内容。
            monitor.set_csv_output(path.string());
            monitor.process(2, 0);
            monitor.process(4, 0);
        }
        const auto read_all = [](const std::filesystem::path &p)
        {
            std::ifstream in(p, std::ios::binary);
            return std::string{std::istreambuf_iterator<char>(in),
                               std::istreambuf_iterator<char>()};
        };
        const std::string root_written = read_all(path);
        std::ifstream in(path);
        std::string header;
        std::getline(in, header);
        EXPECT_EQ(header, "Step,ResidualL2,ResidualLinf,MaxVelocity");
        std::string row;
        EXPECT_TRUE(static_cast<bool>(std::getline(in, row)));
        in.close();

        // 非 root 即使拿到同一路径也不能打开（截断/改写）这份已有文件。
        {
            MpiRankScope mpi(1, 2);
            TestField field;
            ConvergenceMonitor monitor({sample_of(field)}, 1, 1e-3);
            monitor.set_csv_output(path.string());
        }
        EXPECT_EQ(read_all(path), root_written);

        std::filesystem::remove_all(dir);
    }

    TEST(StatisticsConvergenceMonitor, CsvOutputOnlyOpenedByRootRank)
    {
        const auto dir = monitor_temp_dir("opencal_stat_convergence_csv_rank");
        const auto path = dir / "stats.csv";

        {
            MpiRankScope mpi(1, 2);
            TestField field;
            StatisticsConvergenceMonitor monitor({sample_of(field)}, 2, 3, 1e-3, 0);
            monitor.enable_csv_output(path.string());
            EXPECT_FALSE(std::filesystem::exists(path));
        }
        {
            TestField field;
            StatisticsConvergenceMonitor monitor({sample_of(field)}, 2, 2, 1e-3, 0);
            monitor.enable_csv_output(path.string());
            EXPECT_TRUE(std::filesystem::exists(path));
            monitor.process(2, 0);
            monitor.process(4, 0);
            monitor.finalize();
        }
        const auto read_all = [](const std::filesystem::path &p)
        {
            std::ifstream in(p, std::ios::binary);
            return std::string{std::istreambuf_iterator<char>(in),
                               std::istreambuf_iterator<char>()};
        };
        const std::string root_written = read_all(path);
        EXPECT_FALSE(root_written.empty());

        // 非 root 对同一路径执行打开与收尾，文件内容不得被截断或追加。
        {
            MpiRankScope mpi(1, 2);
            TestField field;
            StatisticsConvergenceMonitor monitor({sample_of(field)}, 2, 2, 1e-3, 0);
            monitor.enable_csv_output(path.string());
            monitor.finalize();
        }
        EXPECT_EQ(read_all(path), root_written);
        std::filesystem::remove_all(dir);
    }

} // namespace
