// 全观察器任务集审计：一个算例同时挂上所有可用观察器，运行 200 步后检查
// 写盘队列收到的产物类别与数量。覆盖快照、断点、收尾、能谱追加与运行清单，
// 任何新增产物类别都会让集合比较失败，从而提醒审计清单需要同步扩展。

#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/io/artifact.hpp>
#include <OpenCAL/io/async_export.hpp>
#include <OpenCAL/pipeline/simulation.hpp>
#include <OpenCAL/assembly/simulation_assembly.hpp>

#include <paramweave/parameter.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>

#ifdef _WIN32
#include <process.h>
#define OPENCAL_TEST_GETPID _getpid
#else
#include <unistd.h>
#define OPENCAL_TEST_GETPID getpid
#endif

namespace
{

    using opencal::core::Index;
    using opencal::io::ArtifactClass;

    constexpr const char *kAuditConfig = R"YAML(
Domain:
  Resolution: 256
  Size: [1.0, 1.0, 0.0]
  Periodic: ["x", "y"]

Physics:
  Model: "IsothermalFlow"
  Representation: "Moment"
  Lattice: "D2Q9"
  Dynamics: "BGK"
  Re: 1000.0
  L0: 1.0
  LatticeVelocity: 0.05

InitialCondition:
  type: "UniformFlow"
  velocity: [0.02, 0.0, 0.0]

Execution:
  MaxSteps: 200
  Backend: "CpuSerial"
  IOThreads: 1
  Convergence:
    Enabled: true
    Mode: "Absolute"
    Interval: 50
    Tolerance: 0.0
    Warmup: 1000000
    OutputPath: "residual.csv"
  Checkpoint:
    Enabled: true
    Interval: 50
    Keep: 4
    Directory: "checkpoints"
  Observers:
    - type: "FieldSnapshot"
      interval: 20
    - type: "TimeAveragedField"
      interval: 10
      start_step: 0
      output_path: "time_avg.csv"
    - type: "CuttingPlane"
      interval: 20
      output_path: "cutting_plane.csv"
      plane_axis: 0
      plane_pos: 1
    - type: "FlowRate"
      interval: 20
      output_path: "flow_rate.csv"
      axis: 0
      pos: 1
    - type: "MassFlowRate"
      interval: 20
      output_path: "mass_flow.csv"
      normal_dir: 0
      plane_pos: 1
    - type: "PointProbe"
      interval: 20
      output_path: "point_probe.csv"
      x: 1
      y: 1
      z: 0
    - type: "LineProbe"
      interval: 20
      output_path: "line_probe.csv"
      axis: 0
      y: 1
    - type: "KineticEnergy"
      interval: 20
      output_path: "kinetic_energy.csv"
    - type: "Enstrophy"
      interval: 20
      output_path: "enstrophy.csv"
    - type: "PerformanceObserver"
      interval: 20
      output_path: "perf.csv"
    - type: "KineticEnergySpectrum"
      interval: 35
      output_path: "energy_spectrum.csv"
    - type: "ForceCoefficients"
      interval: 20
      output_path: "force_coefficients.csv"
      ref_velocity: 0.05
      ref_area: 1.0
      flow_dir_x: 1.0
      flow_dir_y: 0.0
      flow_dir_z: 0.0
    - type: "StrouhalNumber"
      interval: 20
      output_path: "strouhal.csv"
      ref_length: 1.0
      ref_vel: 0.05
      window_size: 20

Zones: []
)YAML";

    std::filesystem::path fresh_temp_dir(const char *tag)
    {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        auto dir = std::filesystem::temp_directory_path() /
                   ("opencal_" + std::string(tag) + "_" + std::to_string(OPENCAL_TEST_GETPID()) +
                    "_" + std::to_string(stamp));
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
        return dir;
    }

    double median_ms(std::vector<double> samples)
    {
        if (samples.empty())
            return 0.0;
        std::sort(samples.begin(), samples.end());
        const std::size_t middle = samples.size() / 2u;
        if (samples.size() % 2u == 1u)
            return samples[middle];
        return 0.5 * (samples[middle - 1u] + samples[middle]);
    }

    std::map<ArtifactClass, std::uint64_t> merge_kinds(
        const std::map<ArtifactClass, std::uint64_t> &queued,
        const std::map<ArtifactClass, std::uint64_t> &inline_kinds)
    {
        std::map<ArtifactClass, std::uint64_t> total = queued;
        for (const auto &[cls, count] : inline_kinds)
            total[cls] += count;
        return total;
    }

    TEST(ObserverAudit, AllObserversSubmitExpectedArtifactKinds)
    {
        if (opencal::communication::MpiGuard::instance().enabled())
        {
            GTEST_SKIP() << "the audit runs a single-rank moment case";
        }

        const auto dir = fresh_temp_dir("observer_audit");
        const auto config_path = dir / "audit.yaml";
        const auto out_dir = dir / "out";
        {
            std::ofstream out(config_path, std::ios::binary | std::ios::trunc);
            out << kAuditConfig;
        }

        paramweave::Parameter params;
        params.load(config_path.string());

        using Clock = std::chrono::steady_clock;
        const auto elapsed_ms = [](Clock::time_point start)
        { return std::chrono::duration<double, std::milli>(Clock::now() - start).count(); };

        std::vector<double> baseline_ms;
        std::vector<double> snapshot_ms;
        std::vector<double> checkpoint_ms;
        std::vector<double> spectrum_ms;
        double finalize_ms = 0.0;
        {
            auto sim = opencal::Simulation::init(params.view(), "observer_audit", out_dir.string());
            constexpr Index kSteps = 200;
            for (Index step = 1; step <= kSteps; ++step)
            {
                const auto started = Clock::now();
                const bool advanced = sim.step();
                const double ms = elapsed_ms(started);
                ASSERT_TRUE(advanced) << "step " << step;

                const bool snapshot = step % 20 == 0;
                const bool checkpoint = step % 50 == 0;
                const bool spectrum = step % 35 == 0;
                const bool time_average = step % 10 == 0;
                const bool performance = step % 20 == 0;
                if (snapshot)
                    snapshot_ms.push_back(ms);
                if (checkpoint)
                    checkpoint_ms.push_back(ms);
                if (spectrum)
                    spectrum_ms.push_back(ms);
                if (!snapshot && !checkpoint && !spectrum && !time_average && !performance)
                    baseline_ms.push_back(ms);
            }
            ASSERT_TRUE(sim.assembly().driver->current_step() == kSteps);

            const auto finalize_started = Clock::now();
            ASSERT_TRUE(sim.finalize());
            finalize_ms = elapsed_ms(finalize_started);

            auto &queue = *sim.assembly().io_queue;
            ASSERT_FALSE(queue.failed());
            const auto queued = queue.queued_kinds();
            const auto inline_kinds = queue.inline_kinds();
            const auto total = merge_kinds(queued, inline_kinds);

            std::set<ArtifactClass> expected_classes{
                ArtifactClass::SnapshotPiece,  ArtifactClass::RunManifest,
                ArtifactClass::Checkpoint,     ArtifactClass::AveragedField,
                ArtifactClass::SpectrumAppend,
            };
            // 串行布局没有跨块 piece 清单；只有分布式运行才写 PVTI 清单。
            if (!sim.assembly().mpi_blocks.empty())
                expected_classes.insert(ArtifactClass::SnapshotManifest);

            std::set<ArtifactClass> actual_classes;
            for (const auto &[cls, count] : total)
            {
                EXPECT_GT(count, 0u) << opencal::io::artifact_class_name(cls);
                actual_classes.insert(cls);
            }
            EXPECT_EQ(actual_classes, expected_classes);

            const auto total_of = [&](ArtifactClass cls) -> std::uint64_t
            {
                const auto it = total.find(cls);
                return it == total.end() ? 0u : it->second;
            };
            // 数量随观察器间隔变化，不再逐项快照总数；只锁定「每类至少产出一份」
            // 与「运行结束产物恰好一份」这类结构契约，类别集合由上面的等值判断覆盖。
            for (const ArtifactClass cls : expected_classes)
                EXPECT_GT(total_of(cls), 0u) << opencal::io::artifact_class_name(cls);
            EXPECT_EQ(total_of(ArtifactClass::RunManifest), 1u);
            EXPECT_EQ(total_of(ArtifactClass::AveragedField), 1u);

            // 大负载与追加型产物必须真正经过后台队列；运行清单体积小，走同步写。
            const auto queued_of = [&](ArtifactClass cls) -> std::uint64_t
            {
                const auto it = queued.find(cls);
                return it == queued.end() ? 0u : it->second;
            };
            EXPECT_GT(queued_of(ArtifactClass::SnapshotPiece), 0u);
            EXPECT_GT(queued_of(ArtifactClass::SpectrumAppend), 0u);
            EXPECT_GT(queued_of(ArtifactClass::Checkpoint), 0u);
            EXPECT_EQ(queued_of(ArtifactClass::AveragedField), 1u);
            EXPECT_EQ(queued_of(ArtifactClass::RunManifest), 0u);
            const auto inline_it = inline_kinds.find(ArtifactClass::RunManifest);
            ASSERT_TRUE(inline_it != inline_kinds.end());
            EXPECT_EQ(inline_it->second, 1u);

            EXPECT_TRUE(std::filesystem::exists(out_dir / "metadata.yaml"));
            EXPECT_TRUE(std::filesystem::exists(out_dir / "field_step_020.vti"));
            EXPECT_TRUE(std::filesystem::exists(out_dir / "energy_spectrum.csv"));
            EXPECT_TRUE(std::filesystem::exists(out_dir / "residual.csv"));
            EXPECT_TRUE(std::filesystem::exists(out_dir / "time_avg_mean_velocity.csv"));
            EXPECT_TRUE(std::filesystem::exists(out_dir / "checkpoints"));

            std::cout << std::fixed << std::setprecision(3)
                      << "[METRIC] snapshot_step_ms=" << median_ms(snapshot_ms)
                      << "\n[METRIC] checkpoint_step_ms=" << median_ms(checkpoint_ms)
                      << "\n[METRIC] spectrum_step_ms=" << median_ms(spectrum_ms)
                      << "\n[METRIC] baseline_step_ms=" << median_ms(baseline_ms)
                      << "\n[METRIC] finalize_ms=" << finalize_ms
                      << "\n[METRIC] snapshot_step_samples=" << snapshot_ms.size()
                      << "\n[METRIC] checkpoint_step_samples=" << checkpoint_ms.size()
                      << "\n[METRIC] spectrum_step_samples=" << spectrum_ms.size()
                      << "\n[METRIC] baseline_step_samples=" << baseline_ms.size() << "\n";
            for (const auto &[cls, count] : total)
                std::cout << "[METRIC] artifact_" << opencal::io::artifact_class_name(cls) << "="
                          << count << "\n";
        }

        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }

} // namespace
