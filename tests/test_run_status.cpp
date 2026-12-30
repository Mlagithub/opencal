// ============================================================================
//  test_run_status.cpp — terminal run state protocol (L0.1)
// ============================================================================
//
//  Verifies that every terminal state has a distinct exit code, that an
//  exception escaping the facade maps to the right state, and that the facade
//  propagates the driver's verdict through step()/run_to()/run() instead of
//  collapsing it into a bool or an unconditional success.

#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice_slot.hpp>
#include <OpenCAL/core/run_status.hpp>
#include <OpenCAL/core/stability_mask.hpp>
#include <OpenCAL/interfaces/IObserver.hpp>
#include <OpenCAL/pipeline/simulation.hpp>

#include <paramweave/parameter.h>

#include <gtest/gtest.h>

#ifdef OPENCAL_ENABLE_CUDA
#include <OpenCAL/backend/gpu_collision.cuh>
#include <OpenCAL/backend/gpu_dynamics.hpp>

#include <cuda_runtime.h>
#endif
#include <yaml-cpp/yaml.h>

#include <chrono>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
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

        TEST(RunStatusProtocol, NonPositiveInitialDensityDivergesUnderDefaultPreset)
        {
            // A non-positive initial density must trip the always-on stability
            // mask in the default build (no diagnostic option required) and
            // stop the run as Diverged with a non-zero exit code.
            const std::string yaml = R"YAML(
Domain:
  Resolution: 8
  Size: [1.0, 1.0, 0.0]

Physics:
  Model: "IsothermalFlow"
  Re: 100.0
  L0: 1.0
  LatticeVelocity: 0.05

InitialCondition:
  type: "Rest"
  rho: -1.0

Execution:
  MaxSteps: 5
  Backend: "CpuSerial"
  Convergence:
    Enabled: false
)YAML";
            const ParsedYaml parsed(yaml);
            const fs::path output_dir = temp_output_dir("negative_rho");
            auto sim = Simulation::init(parsed.view(), "status_negative_rho", output_dir.string());
            EXPECT_EQ(sim.run(), RunStatus::Diverged);
            EXPECT_EQ(sim.status(), RunStatus::Diverged);
            EXPECT_NE(exit_code(sim.status()), 0);
            EXPECT_LT(sim.assembly().driver->current_step(), 5u);

            std::error_code error;
            fs::remove_all(output_dir, error);
        }

#ifdef OPENCAL_ENABLE_CUDA
        TEST(RunStatusProtocol, GpuCollisionMaskMatchesCpuStabilityMask)
        {
            int device_count = 0;
            if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0)
                GTEST_SKIP() << "no CUDA device is available";

            using Lattice = core::lattice::D2Q9;
            constexpr int Q = Lattice::Q;
            constexpr int N = 3;
            const auto slot_of = [](int q) { return core::pdf_slot<Lattice>(q, 1); };
            std::vector<core::real_t> host_pdfs(static_cast<std::size_t>(Q) * N, core::real_t(0));
            for (int q = 0; q < Q; ++q)
            {
                // Node 0: density = -1.
                host_pdfs[static_cast<std::size_t>(slot_of(q)) * N + 0] =
                    -Lattice::w[static_cast<std::size_t>(q)];
                // Node 1: NaN density.
                host_pdfs[static_cast<std::size_t>(slot_of(q)) * N + 1] =
                    q == 0 ? std::numeric_limits<core::real_t>::quiet_NaN() : core::real_t(0);
                // Node 2: density = 1, velocity = (1, 0).
                host_pdfs[static_cast<std::size_t>(slot_of(q)) * N + 2] =
                    Lattice::w[static_cast<std::size_t>(q)] *
                    (core::real_t(1) + core::real_t(3) * core::real_t(Lattice::c_at(q, 0)));
            }

            std::uint64_t expected_bits = 0;
            for (int node = 0; node < N; ++node)
            {
                core::real_t rho = 0;
                core::real_t velocity_x = 0;
                core::real_t velocity_y = 0;
                for (int q = 0; q < Q; ++q)
                {
                    const core::real_t f =
                        host_pdfs[static_cast<std::size_t>(slot_of(q)) * N + node];
                    rho += f;
                    velocity_x += f * static_cast<core::real_t>(Lattice::c_at(q, 0));
                    velocity_y += f * static_cast<core::real_t>(Lattice::c_at(q, 1));
                }
                velocity_x /= rho;
                velocity_y /= rho;
                expected_bits |= core::stability_mask(
                    rho, velocity_x * velocity_x + velocity_y * velocity_y, Lattice::cs_sq);
            }
            EXPECT_EQ(expected_bits, core::kStabilityBitNegativeDensity |
                                         core::kStabilityBitNotANumber |
                                         core::kStabilityBitMachExceeded);

            core::real_t *d_pdfs = nullptr;
            core::real_t *d_macro = nullptr;
            core::Index *d_indices = nullptr;
            std::uint64_t *d_error = nullptr;
            backend::DeviceBgkParams *d_params = nullptr;
            ASSERT_EQ(cudaMalloc(&d_pdfs, host_pdfs.size() * sizeof(core::real_t)), cudaSuccess);
            ASSERT_EQ(cudaMalloc(&d_macro, static_cast<std::size_t>(N) * 4 * sizeof(core::real_t)),
                      cudaSuccess);
            ASSERT_EQ(cudaMalloc(&d_indices, N * sizeof(core::Index)), cudaSuccess);
            ASSERT_EQ(cudaMalloc(&d_error, sizeof(std::uint64_t)), cudaSuccess);
            ASSERT_EQ(cudaMalloc(&d_params, sizeof(backend::DeviceBgkParams)), cudaSuccess);
            const core::Index host_indices[N] = {0, 1, 2};
            backend::DeviceBgkParams host_params{};
            host_params.omega = core::real_t(1);
            host_params.tau = core::real_t(1);
            cudaMemcpy(d_pdfs, host_pdfs.data(), host_pdfs.size() * sizeof(core::real_t),
                       cudaMemcpyHostToDevice);
            cudaMemcpy(d_indices, host_indices, sizeof(host_indices), cudaMemcpyHostToDevice);
            cudaMemcpy(d_params, &host_params, sizeof(host_params), cudaMemcpyHostToDevice);
            cudaMemset(d_error, 0, sizeof(std::uint64_t));

            backend::launch_gpu_collision(LatticeTag::D2Q9, "BGK", d_pdfs, d_macro, nullptr,
                                          d_params, d_error, d_indices, N, N, 0, nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            std::uint64_t host_error = 0;
            ASSERT_EQ(cudaMemcpy(&host_error, d_error, sizeof(host_error), cudaMemcpyDeviceToHost),
                      cudaSuccess);
            EXPECT_EQ(host_error, expected_bits);

            cudaFree(d_pdfs);
            cudaFree(d_macro);
            cudaFree(d_indices);
            cudaFree(d_error);
            cudaFree(d_params);
        }
#endif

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
