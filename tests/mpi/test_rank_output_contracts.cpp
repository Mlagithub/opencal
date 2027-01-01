#include "rank_output_test_helpers.hpp"

using namespace rank_output_test_helpers;

namespace
{
    TEST(MpiRootOutput, ConvergenceMonitorWritesOnlyOnRankZero)
    {
        if (!require_two_ranks())
            return;
        const auto &mpi = ensure_mpi();
        SharedDirGuard dir(shared_dir("conv_monitor"));
        // 两条路径互不相交：worker 的路径不存在时它不得创建；root 的路径由 root 创建。
        const auto worker_path = dir.path() / "worker_convergence.csv";
        const auto root_path = dir.path() / "root_convergence.csv";

        // 非 root 先构造成 CSV 输出：此时文件不存在，任何打开都会留下空文件。
        RingField field;
        field.ux[0] = 1.0;
        {
            opencal::observers::ConvergenceMonitor worker({sample_of(field)}, 1, 1e-3);
            opencal::observers::ConvergenceMonitor root({sample_of(field)}, 1, 1e-3);
            worker.set_warmup_steps(0);
            root.set_warmup_steps(0);
            if (mpi.rank() == 1)
                worker.set_csv_output(worker_path.string());
            opencal::communication::global_barrier();
            EXPECT_FALSE(fs::exists(worker_path));

            if (mpi.rank() == 0)
                root.set_csv_output(root_path.string());
            opencal::communication::global_barrier();
            ASSERT_TRUE(fs::exists(root_path));

            worker.process(2, 0);
            root.process(2, 0);
            worker.process(4, 0);
            root.process(4, 0);
            opencal::communication::global_barrier();
        }

        EXPECT_FALSE(fs::exists(worker_path));
        const auto lines = read_lines(root_path);
        // 第 1 次检查只建立参考场，不写行；第二次（step 4）写出唯一一行。
        ASSERT_EQ(lines.size(), 2u);
        EXPECT_EQ(lines[0], "Step,ResidualL2,ResidualLinf,MaxVelocity");
        EXPECT_EQ(lines[1].rfind("4,", 0), 0u);
    }

    TEST(MpiRootOutput, StatisticsConvergenceMonitorWritesOnlyOnRankZero)
    {
        if (!require_two_ranks())
            return;
        const auto &mpi = ensure_mpi();
        SharedDirGuard dir(shared_dir("stat_conv_monitor"));
        const auto worker_path = dir.path() / "worker_stats.csv";
        const auto root_path = dir.path() / "root_stats.csv";

        RingField field;
        {
            opencal::observers::StatisticsConvergenceMonitor worker({sample_of(field)}, 2, 2, 1e-3,
                                                                    0);
            opencal::observers::StatisticsConvergenceMonitor root({sample_of(field)}, 2, 2, 1e-3,
                                                                  0);
            if (mpi.rank() == 1)
                worker.enable_csv_output(worker_path.string());
            opencal::communication::global_barrier();
            EXPECT_FALSE(fs::exists(worker_path));

            if (mpi.rank() == 0)
                root.enable_csv_output(root_path.string());
            opencal::communication::global_barrier();
            ASSERT_TRUE(fs::exists(root_path));

            worker.process(2, 0);
            root.process(2, 0);
            worker.process(4, 0);
            root.process(4, 0);
            worker.finalize();
            root.finalize();
            opencal::communication::global_barrier();
        }

        EXPECT_FALSE(fs::exists(worker_path));
        const auto lines = read_lines(root_path);
        // 只有 rank 0 写出窗口满后的那一行；worker 若打开同一路径会出现重复行。
        ASSERT_EQ(lines.size(), 1u);
        EXPECT_EQ(lines.front().rfind("4,", 0), 0u);
    }

    TEST(MpiRootOutput, PerformanceObserverUsesRankSuffix)
    {
        if (!require_two_ranks())
            return;
        const auto &mpi = ensure_mpi();

        opencal::SimulationAssembly sim;
        sim.blocks.resize(1);
        sim.blocks[0].nx = 4;
        sim.blocks[0].ny = 4;
        sim.blocks[0].nz = 1;
        opencal::Config run_config;
        opencal::preprocessing::PreprocessingResult prep;
        opencal::pipeline::Driver driver;
        opencal::observers::EmptyObservationServices services;
        auto args = make_args(sim, run_config, prep, driver, "perf.csv", "out", services);

        opencal::observers::PerformanceObserver observer;
        observer.configure_impl(args);
        EXPECT_EQ(observer.output_path(), "perf_r" + std::to_string(mpi.rank()) + ".csv");
        EXPECT_EQ(observer.counted_nodes(), 16u);
    }

    TEST(MpiRootOutput, SpectrumWritesOnlyOnRankZero)
    {
        if (!require_two_ranks())
            return;
        const auto &mpi = ensure_mpi();
        SharedDirGuard dir(shared_dir("spectrum_write"));
        const auto root_path = dir.path() / "spectrum_root.csv";
        const auto worker_path = dir.path() / "spectrum_worker.csv";

        opencal::SimulationAssembly sim;
        opencal::Config run_config;
        opencal::preprocessing::PreprocessingResult prep;
        opencal::pipeline::Driver driver;
        opencal::test_support::SpectrumStubServices services;
        const auto &path = mpi.rank() == 0 ? root_path : worker_path;
        auto args = make_args(sim, run_config, prep, driver, path.string(), dir.path().string(),
                              services);

        opencal::observers::KineticEnergySpectrum observer;
        observer.configure_impl(args);
        observer.process(1, 0);
        opencal::communication::global_barrier();

        EXPECT_EQ(services.stage_calls, 1);
        if (mpi.rank() == 0)
        {
            const auto lines = read_lines(root_path);
            ASSERT_GE(lines.size(), 2u);
            EXPECT_EQ(lines[0], "Step,Shell,Energy");
        }
        else
        {
            EXPECT_FALSE(fs::exists(worker_path));
        }
    }

    TEST(MpiRootOutput, SpectrumOpenFailureOnlyRankZeroFails)
    {
        if (!require_two_ranks())
            return;
        const auto &mpi = ensure_mpi();
        SharedDirGuard dir(shared_dir("spectrum_open_fail"));
        const auto path = dir.path() / "spectrum.csv";
        if (mpi.rank() == 0)
            fs::create_directories(path);
        opencal::communication::global_barrier();

        opencal::SimulationAssembly sim;
        opencal::Config run_config;
        opencal::preprocessing::PreprocessingResult prep;
        opencal::pipeline::Driver driver;
        opencal::test_support::SpectrumStubServices services;
        auto args = make_args(sim, run_config, prep, driver, path.string(), dir.path().string(),
                              services);
        opencal::observers::KineticEnergySpectrum observer;
        observer.configure_impl(args);

        if (mpi.rank() == 0)
            EXPECT_THROW(observer.process(1, 0), std::runtime_error);
        else
            EXPECT_NO_THROW(observer.process(1, 0));
        EXPECT_EQ(services.stage_calls, 1);
    }

    TEST(MpiRootOutput, SpectrumUnsampledFailureOnlyRankZeroReports)
    {
        if (!require_two_ranks())
            return;
        const auto &mpi = ensure_mpi();
        SharedDirGuard dir(shared_dir("spectrum_finalize_fail"));
        const auto path = dir.path() / "spectrum.csv";
        if (mpi.rank() == 0)
            fs::create_directories(path);
        opencal::communication::global_barrier();

        opencal::SimulationAssembly sim;
        opencal::Config run_config;
        opencal::preprocessing::PreprocessingResult prep;
        opencal::pipeline::Driver driver;
        opencal::test_support::SpectrumStubServices services;
        auto args = make_args(sim, run_config, prep, driver, path.string(), dir.path().string(),
                              services);
        opencal::observers::KineticEnergySpectrum observer;
        observer.configure_impl(args);
        if (mpi.rank() == 0)
        {
            EXPECT_THROW(observer.finalize(), std::runtime_error);
            EXPECT_NO_THROW(observer.finalize());
        }
        else
        {
            EXPECT_NO_THROW(observer.finalize());
        }
        EXPECT_EQ(services.stage_calls, 0);
    }

    TEST(MpiRootOutput, RunManifestWrittenOnlyByRankZero)
    {
        if (!require_two_ranks())
            return;
        const auto &mpi = ensure_mpi();
        SharedDirGuard dir(shared_dir("run_manifest"));
        const auto manifest = dir.path() / "metadata.yaml";

        opencal::SimulationAssembly sim;
        sim.blocks.resize(1);
        sim.blocks[0].nx = 4;
        sim.blocks[0].ny = 4;
        sim.blocks[0].nz = 1;

        if (mpi.rank() == 1)
            opencal::observers::write_run_manifest(sim, dir.path().string());
        opencal::communication::global_barrier();
        EXPECT_FALSE(fs::exists(manifest));

        if (mpi.rank() == 0)
            opencal::observers::write_run_manifest(sim, dir.path().string());
        opencal::communication::global_barrier();
        ASSERT_TRUE(fs::exists(manifest));
        const auto lines = read_lines(manifest);
        EXPECT_FALSE(lines.empty());
    }

} // namespace
