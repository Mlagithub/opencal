// ============================================================================
//  test_run_status.cpp — terminal run state protocol (L0.1)
// ============================================================================
//
//  Verifies that every terminal state has a distinct exit code, that an
//  exception escaping the facade maps to the right state, and that the facade
//  propagates the driver's verdict through step()/run_to()/run() instead of
//  collapsing it into a bool or an unconditional success.

#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/run_status.hpp>
#include <OpenCAL/interfaces/IObserver.hpp>
#include <OpenCAL/pipeline/simulation.hpp>

#include <paramweave/parameter.h>

#include <gtest/gtest.h>
#include <yaml-cpp/yaml.h>

#include <chrono>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#include <process.h>
#define OPENCAL_RUN_STATUS_TEST_GETPID _getpid
#else
#include <unistd.h>
#define OPENCAL_RUN_STATUS_TEST_GETPID getpid
#endif

namespace opencal
{
    namespace
    {
        namespace fs = std::filesystem;

        /// 持有临时 YAML 文件与解析出的参数树，保证 cfg::View 在使用期内有效。
        class ParsedYaml
        {
          public:
            explicit ParsedYaml(const std::string &yaml)
                : path_(
                      fs::temp_directory_path() /
                      ("opencal_status_" + std::to_string(OPENCAL_RUN_STATUS_TEST_GETPID()) + "_" +
                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
                       ".yaml"))
            {
                std::ofstream out(path_, std::ios::binary | std::ios::trunc);
                out << yaml;
                out.close();
                params_.load(path_.string());
            }

            ~ParsedYaml()
            {
                std::error_code error;
                fs::remove(path_, error);
            }

            ParsedYaml(const ParsedYaml &) = delete;
            ParsedYaml &operator=(const ParsedYaml &) = delete;

            cfg::View view() const
            {
                return params_.view();
            }

          private:
            fs::path path_;
            paramweave::Parameter params_;
        };

        fs::path temp_output_dir(const std::string &tag)
        {
            return fs::temp_directory_path() /
                   ("opencal_status_out_" + tag + "_" +
                    std::to_string(OPENCAL_RUN_STATUS_TEST_GETPID()) + "_" +
                    std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        }

        /// 最小周期域算例：只推进步数，不触发收敛/发散判定。
        std::string periodic_yaml(int max_steps)
        {
            return R"YAML(
Domain:
  Resolution: 8
  Size: [1.0, 1.0, 0.0]

Physics:
  Model: "IsothermalFlow"
  Re: 100.0
  L0: 1.0
  LatticeVelocity: 0.05

Execution:
  MaxSteps: )YAML" +
                   std::to_string(max_steps) + R"YAML(
  Backend: "CpuSerial"
  Convergence:
    Enabled: false
)YAML";
        }

        /// 方腔算例：Re 与壁面速度决定它收敛还是发散，用来走通真实驱动路径。
        std::string cavity_yaml(double lid_velocity, double tolerance, int max_steps)
        {
            return R"YAML(
Domain:
  Resolution: 16

Physics:
  Model: "IsothermalFlow"
  Re: 100000.0
  LatticeVelocity: 0.4

Execution:
  MaxSteps: )YAML" +
                   std::to_string(max_steps) + R"YAML(
  Backend: "CpuSerial"
  Convergence:
    Enabled: true
    Tolerance: )YAML" +
                   std::to_string(tolerance) + R"YAML(
    Interval: 1
    Mode: "Absolute"
    Warmup: 0

Zones:
  - name: "left_wall"
    geometry: { type: "Box", min: [0.0, 0.0, 0.0], max: [0.0, 0.1, 0.0] }
    boundary: "BounceBack"
  - name: "right_wall"
    geometry: { type: "Box", min: [0.1, 0.0, 0.0], max: [0.1, 0.1, 0.0] }
    boundary: "BounceBack"
  - name: "bottom_wall"
    geometry: { type: "Box", min: [0.0, 0.0, 0.0], max: [0.1, 0.0, 0.0] }
    boundary: "BounceBack"
  - name: "moving_lid"
    geometry: { type: "Box", min: [0.0, 0.1, 0.0], max: [0.1, 0.1, 0.0] }
    boundary: "MovingWall"
    velocity: [)YAML" +
                   std::to_string(lid_velocity) + R"YAML(, 0.0, 0.0]
)YAML";
        }

        /// 在第一步抛 DeviceError 的观察器，模拟设备内核启动失败。
        class DeviceFailureObserver final : public core::IObserver
        {
          public:
            core::Index interval() const override
            {
                return 1;
            }
            void set_interval(core::Index /*interval*/) override
            {
            }
            bool should_execute(core::Index step) const override
            {
                return step >= 1;
            }
            void process(core::Index /*step*/, int /*parity*/) const override
            {
                throw DeviceError("injected device kernel failure");
            }
            bool needs_host_macro() const override
            {
                return false;
            }
        };

        /// 只在收尾写盘时抛 FileWriteError 的观察器，模拟输出文件写失败。
        class FinalizeIoFailureObserver final : public core::IObserver
        {
          public:
            core::Index interval() const override
            {
                return 0;
            }
            void set_interval(core::Index /*interval*/) override
            {
            }
            bool should_execute(core::Index /*step*/) const override
            {
                return false;
            }
            void process(core::Index /*step*/, int /*parity*/) const override
            {
            }
            bool needs_host_macro() const override
            {
                return false;
            }
            void finalize() override
            {
                throw FileWriteError("injected.csv", "injected write failure");
            }
        };

        TEST(RunStatusProtocol, EveryStateHasADistinctExitCodeAndName)
        {
            EXPECT_EQ(exit_code(RunStatus::Completed), 0);
            EXPECT_EQ(exit_code(RunStatus::Converged), 0);
            EXPECT_TRUE(succeeded(RunStatus::Completed));
            EXPECT_TRUE(succeeded(RunStatus::Converged));

            const RunStatus failures[] = {
                RunStatus::Diverged, RunStatus::StepRejected, RunStatus::DeviceError,
                RunStatus::IoError,  RunStatus::InvalidInput, RunStatus::Cancelled,
            };
            for (RunStatus status : failures)
            {
                EXPECT_NE(exit_code(status), 0) << to_string(status);
                EXPECT_FALSE(succeeded(status)) << to_string(status);
                EXPECT_STRNE(to_string(status), "");
                EXPECT_STRNE(to_string(status), "Unknown");
            }

            // Every failure state is distinguishable from every other one so a
            // batch runner can tell a diverged run from an I/O failure.
            for (std::size_t i = 0; i < std::size(failures); ++i)
            {
                for (std::size_t j = i + 1; j < std::size(failures); ++j)
                    EXPECT_NE(exit_code(failures[i]), exit_code(failures[j]))
                        << to_string(failures[i]) << " vs " << to_string(failures[j]);
            }
            EXPECT_EQ(exit_code(RunStatus::InvalidInput), 1);
        }

        TEST(RunStatusProtocol, ClassifiesExceptionsIntoTerminalStates)
        {
            EXPECT_EQ(classify_exception(DeviceError("kernel launch failed")),
                      RunStatus::DeviceError);
            EXPECT_EQ(classify_exception(MemoryAllocationFailed(1024, "device alloc")),
                      RunStatus::DeviceError);
            EXPECT_EQ(classify_exception(FileWriteError("out.csv", "disk full")),
                      RunStatus::IoError);
            EXPECT_EQ(classify_exception(FileReadError("state.bin", "truncated")),
                      RunStatus::IoError);
            EXPECT_EQ(classify_exception(IOError("out.csv", "open failed")), RunStatus::IoError);
            EXPECT_EQ(classify_exception(std::runtime_error("unknown")), RunStatus::InvalidInput);
        }

        TEST(RunStatusProtocol, CompletedRunReachesMaxStepsAndKeepsVerdict)
        {
            const ParsedYaml yaml(periodic_yaml(5));
            const fs::path output_dir = temp_output_dir("completed");
            auto sim = Simulation::init(yaml.view(), "status_completed", output_dir.string());
            ASSERT_EQ(sim.run(), RunStatus::Completed);
            EXPECT_TRUE(sim.has_status());
            EXPECT_EQ(sim.status(), RunStatus::Completed);
            EXPECT_EQ(exit_code(sim.status()), 0);
            // A terminal run must not restart when a staged driver calls step().
            EXPECT_FALSE(sim.step());
            EXPECT_EQ(sim.status(), RunStatus::Completed);

            std::error_code error;
            fs::remove_all(output_dir, error);
        }

        TEST(RunStatusProtocol, ConvergedRunReportsConverged)
        {
            const ParsedYaml yaml(cavity_yaml(0.05, 1e6, 50));
            const fs::path output_dir = temp_output_dir("converged");
            auto sim = Simulation::init(yaml.view(), "status_converged", output_dir.string());
            EXPECT_EQ(sim.run(), RunStatus::Converged);
            EXPECT_EQ(sim.status(), RunStatus::Converged);
            EXPECT_EQ(exit_code(sim.status()), 0);
            EXPECT_LT(sim.assembly().driver->current_step(), 50u);

            std::error_code error;
            fs::remove_all(output_dir, error);
        }

        TEST(RunStatusProtocol, DivergedRunReportsDiverged)
        {
            const ParsedYaml yaml(cavity_yaml(1.0, 1e-12, 200));
            const fs::path output_dir = temp_output_dir("diverged");
            auto sim = Simulation::init(yaml.view(), "status_diverged", output_dir.string());
            EXPECT_EQ(sim.run(), RunStatus::Diverged);
            EXPECT_EQ(sim.status(), RunStatus::Diverged);
            EXPECT_NE(exit_code(sim.status()), 0);
            EXPECT_LT(sim.assembly().driver->current_step(), 200u);

            std::error_code error;
            fs::remove_all(output_dir, error);
        }

        TEST(RunStatusProtocol, CancelledRunStopsAtTheNextStepBoundary)
        {
            const ParsedYaml yaml(periodic_yaml(20));
            const fs::path output_dir = temp_output_dir("cancelled");
            auto sim = Simulation::init(yaml.view(), "status_cancelled", output_dir.string());
            ASSERT_TRUE(sim.step());
            sim.request_cancel();
            EXPECT_EQ(sim.run_to(10), RunStatus::Cancelled);
            EXPECT_EQ(sim.status(), RunStatus::Cancelled);
            EXPECT_EQ(exit_code(sim.status()), 6);
            // The cancelled step must not have advanced past the boundary.
            EXPECT_EQ(sim.assembly().driver->current_step(), 1u);

            std::error_code error;
            fs::remove_all(output_dir, error);
        }

        TEST(RunStatusProtocol, DeviceFailureInStepReportsDeviceError)
        {
            const ParsedYaml yaml(periodic_yaml(10));
            const fs::path output_dir = temp_output_dir("device");
            auto sim = Simulation::init(yaml.view(), "status_device", output_dir.string());
            sim.assembly().driver->add_observer(std::make_shared<DeviceFailureObserver>(), 1);

            EXPECT_EQ(sim.run(), RunStatus::DeviceError);
            EXPECT_EQ(sim.status(), RunStatus::DeviceError);
            EXPECT_EQ(exit_code(sim.status()), 4);

            std::error_code error;
            fs::remove_all(output_dir, error);
        }

        TEST(RunStatusProtocol, FinalizeWriteFailureReportsIoError)
        {
            const ParsedYaml yaml(periodic_yaml(3));
            const fs::path output_dir = temp_output_dir("io");
            auto sim = Simulation::init(yaml.view(), "status_io", output_dir.string());
            sim.assembly().driver->add_observer(std::make_shared<FinalizeIoFailureObserver>(), 0);

            EXPECT_EQ(sim.run(), RunStatus::IoError);
            EXPECT_EQ(sim.status(), RunStatus::IoError);
            EXPECT_EQ(exit_code(sim.status()), 5);

            std::error_code error;
            fs::remove_all(output_dir, error);
        }

        TEST(RunStatusProtocol, RejectedConfigurationMapsToInvalidInput)
        {
            const fs::path output_dir = temp_output_dir("invalid");
            try
            {
                const ParsedYaml yaml(R"YAML(
Domain:
  Resolution: 8
  Size: [1.0, 1.0, 0.0]

Physics:
  Model: "IsothermalFlow"
  Re: 100.0
  L0: 1.0
  Representation: "Bogus"
)YAML");
                auto sim = Simulation::init(yaml.view(), "status_invalid", output_dir.string());
                FAIL() << "an unknown representation must be rejected";
            }
            catch (const std::exception &error)
            {
                EXPECT_EQ(classify_exception(error), RunStatus::InvalidInput);
                EXPECT_EQ(exit_code(classify_exception(error)), 1);
            }

            std::error_code error;
            fs::remove_all(output_dir, error);
        }

        /// Periodic case with an explicit observer block appended under Execution.
        std::string periodic_yaml_with_observers(int max_steps, const std::string &observers)
        {
            return R"YAML(
Domain:
  Resolution: 8
  Size: [1.0, 1.0, 0.0]

Physics:
  Model: "IsothermalFlow"
  Re: 100.0
  L0: 1.0
  LatticeVelocity: 0.05

Execution:
  MaxSteps: )YAML" +
                   std::to_string(max_steps) + R"YAML(
  Backend: "CpuSerial"
  Convergence:
    Enabled: false
  Observers:
)YAML" + observers;
        }

        TEST(RunStatusProtocol, ProbeOpenFailureIsFatal)
        {
            const fs::path output_dir = temp_output_dir("probe_open");
            fs::create_directories(output_dir);
            // The probe's parent directory does not exist: opening the file
            // must fail the run instead of silently producing no time series.
            const fs::path probe_path = output_dir / "missing_dir" / "probe.csv";
            const std::string observers = "    - type: \"PointProbe\"\n"
                                          "      interval: 1\n"
                                          "      output_path: \"" +
                                          probe_path.generic_string() +
                                          "\"\n"
                                          "      x: 1\n"
                                          "      y: 1\n"
                                          "      z: 0\n";
            try
            {
                const ParsedYaml yaml(periodic_yaml_with_observers(2, observers));
                auto sim = Simulation::init(yaml.view(), "status_probe_open", output_dir.string());
                FAIL() << "an unopenable probe output file must fail the run";
            }
            catch (const std::exception &error)
            {
                EXPECT_EQ(classify_exception(error), RunStatus::IoError);
                EXPECT_EQ(exit_code(classify_exception(error)), 5);
            }

            std::error_code error;
            fs::remove_all(output_dir, error);
        }

        TEST(RunStatusProtocol, LineProbeHeaderMatchesDataColumns)
        {
            const fs::path output_dir = temp_output_dir("line_probe");
            const std::string observers = "    - type: \"LineProbe\"\n"
                                          "      interval: 1\n"
                                          "      output_path: \"line_probe.csv\"\n"
                                          "      axis: 0\n"
                                          "      y: 1\n";
            const ParsedYaml yaml(periodic_yaml_with_observers(2, observers));
            auto sim = Simulation::init(yaml.view(), "status_line_probe", output_dir.string());
            ASSERT_EQ(sim.run(), RunStatus::Completed);
            ASSERT_TRUE(sim.finalize());

            std::ifstream in(output_dir / "line_probe.csv");
            ASSERT_TRUE(in.is_open());
            std::string header;
            ASSERT_TRUE(static_cast<bool>(std::getline(in, header)));
            EXPECT_EQ(header, "Step,X,Y,Z,rho,ux,uy,uz");

            int rows = 0;
            std::string row;
            while (std::getline(in, row))
            {
                if (row.empty())
                    continue;
                ++rows;
                std::size_t columns = 1;
                for (const char c : row)
                    if (c == ',')
                        ++columns;
                EXPECT_EQ(columns, 8u) << row;
            }
            EXPECT_GT(rows, 0);

            std::error_code error;
            fs::remove_all(output_dir, error);
        }

        TEST(RunStatusProtocol, RunManifestRecordsResolvedConfiguration)
        {
            const fs::path output_dir = temp_output_dir("manifest");
            const ParsedYaml yaml(R"YAML(
Domain:
  Resolution: 8
  Size: [1.0, 1.0, 0.0]

Physics:
  Model: "IsothermalFlow"
  Representation: "Moment"
  Lattice: "D2Q9"
  Re: 100.0
  L0: 1.0
  LatticeVelocity: 0.05
  BodyForce: [0.0001, 0.0, 0.0]

Execution:
  MaxSteps: 2
  Backend: "CpuSerial"
  Convergence:
    Enabled: false
)YAML");
            auto sim = Simulation::init(yaml.view(), "status_manifest", output_dir.string());
            ASSERT_EQ(sim.run(), RunStatus::Completed);
            ASSERT_TRUE(sim.finalize());

            const fs::path manifest = output_dir / "metadata.yaml";
            std::ifstream in(manifest, std::ios::binary);
            ASSERT_TRUE(in.is_open());
            const std::string text((std::istreambuf_iterator<char>(in)),
                                   std::istreambuf_iterator<char>());
            EXPECT_NE(text.find("representation: \"Moment\""), std::string::npos) << text;
            EXPECT_NE(text.find("lattice: \"D2Q9\""), std::string::npos) << text;
            EXPECT_NE(text.find("backend: \"CpuSerial\""), std::string::npos) << text;
            EXPECT_NE(text.find("body_force: [0.0001, 0, 0]"), std::string::npos) << text;
            EXPECT_NE(text.find("Re: 100"), std::string::npos) << text;
            EXPECT_NE(text.find("omega:"), std::string::npos) << text;
            EXPECT_NE(text.find("refinement:"), std::string::npos) << text;
            EXPECT_NE(text.find("  enabled: false"), std::string::npos) << text;

            // Windows paths carry backslashes and quotes would be escaped;
            // parse the whole document with a real YAML parser so indentation,
            // the channel list and every scalar are validated together.
            const YAML::Node doc = YAML::Load(text);
            ASSERT_TRUE(doc.IsMap());
            EXPECT_EQ(doc["output_dir"].as<std::string>(), output_dir.string());
            EXPECT_EQ(doc["grid"].as<std::vector<int>>(), (std::vector<int>{8, 8, 1}));
            EXPECT_DOUBLE_EQ(doc["Re"].as<double>(), 100.0);
            EXPECT_GT(doc["tau"].as<double>(), 0.5);
            EXPECT_GT(doc["omega"].as<double>(), 0.0);
            EXPECT_EQ(doc["representation"].as<std::string>(), "Moment");
            EXPECT_EQ(doc["lattice"].as<std::string>(), "D2Q9");
            EXPECT_EQ(doc["backend"].as<std::string>(), "CpuSerial");
            EXPECT_EQ(doc["status"].as<std::string>(), "Completed");
            EXPECT_EQ(doc["body_force"].as<std::vector<double>>(),
                      (std::vector<double>{0.0001, 0.0, 0.0}));
            ASSERT_TRUE(doc["refinement"].IsMap());
            EXPECT_FALSE(doc["refinement"]["enabled"].as<bool>());
            EXPECT_EQ(doc["refinement"]["levels"].as<int>(), 1);
            EXPECT_EQ(doc["refinement"]["ratio"].as<int>(), 2);
            EXPECT_EQ(doc["refinement"]["fine_grid"].as<std::vector<int>>(),
                      (std::vector<int>{0, 0, 0}));
            ASSERT_TRUE(doc["naming"].IsMap());
            EXPECT_FALSE(doc["naming"]["composite_block_suffix"].as<bool>());
            ASSERT_TRUE(doc["channels"].IsSequence());
            bool saw_field = false;
            for (const auto &channel : doc["channels"])
            {
                ASSERT_TRUE(channel.IsMap());
                if (channel["name"].as<std::string>() == "field")
                {
                    saw_field = true;
                    EXPECT_EQ(channel["format"].as<std::string>(), "vti");
                }
            }
            EXPECT_TRUE(saw_field) << text;

            std::error_code error;
            fs::remove_all(output_dir, error);
        }

    } // namespace
} // namespace opencal
