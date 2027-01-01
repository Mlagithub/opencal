// ============================================================================
//  test_mpi_failure_propagation.cpp — 步进中的本地异常让整个多 rank 作业失败退出
// ============================================================================
//
//  两个 rank 跑同一算例，rank 1 的观察器在第一步抛异常。宿主（单进程）用
//  mpiexec 拉起本用例的子进程模式，断言作业在超时前以非零码整体退出；若异常
//  只在本 rank 传播、其余 rank 进入收尾的 barrier，mpiexec 会一直挂到超时。
//  子进程模式由 tests/verify_mpi_failure_propagation.py 驱动，直接跑 ctest 时跳过。

#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/interfaces/IObserver.hpp>
#include <OpenCAL/assembly/driver.hpp>
#include <OpenCAL/pipeline/simulation.hpp>

#include <configweave/configweave.h>
#include <paramweave/parameter.h>

#include <gtest/gtest.h>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>

#ifdef _WIN32
#include <process.h>
#define OPENCAL_CRASH_TEST_GETPID _getpid
#else
#include <unistd.h>
#define OPENCAL_CRASH_TEST_GETPID getpid
#endif

namespace opencal
{
    namespace
    {
        namespace fs = std::filesystem;

        constexpr const char *kChildRoleEnv = "OPENCAL_TEST_CRASH_ROLE";

        /// 持有临时 YAML 文件与解析出的参数树，保证 cfg::View 在使用期内有效。
        class ParsedYaml
        {
          public:
            explicit ParsedYaml(const std::string &yaml)
                : path_(
                      fs::temp_directory_path() /
                      ("opencal_crash_" + std::to_string(OPENCAL_CRASH_TEST_GETPID()) + "_" +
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

        std::string crash_config()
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
  MaxSteps: 20
  Backend: "CpuSerial"
  Convergence:
    Enabled: false
)YAML";
        }

        /// 只在指定 rank 上抛异常的观察器；其余 rank 正常步进并进入集合通信，
        /// 这样异常若只在本 rank 传播，作业就会卡在归约或收尾 barrier 上。
        class ThrowingObserver final : public core::IObserver
        {
          public:
            ThrowingObserver(int fail_rank, core::Index fail_from_step)
                : fail_rank_(fail_rank), fail_from_step_(fail_from_step)
            {
            }

            core::Index interval() const override
            {
                return 1;
            }
            void set_interval(core::Index /*interval*/) override
            {
            }
            bool should_execute(core::Index step) const override
            {
                return step >= fail_from_step_;
            }
            void process(core::Index step, int /*parity*/) const override
            {
                if (communication::MpiGuard::instance().rank() == fail_rank_)
                    throw std::runtime_error("injected step failure on rank " +
                                             std::to_string(fail_rank_) + " at step " +
                                             std::to_string(step));
            }
            bool needs_host_macro() const override
            {
                return false;
            }

          private:
            int fail_rank_;
            core::Index fail_from_step_;
        };

        const communication::MpiGuard &ensure_mpi()
        {
            static communication::MpiEnvironment environment;
            return communication::MpiGuard::instance();
        }

        TEST(MpiFailurePropagation, RankThrowsInStepAbortsJob)
        {
            const char *role = std::getenv(kChildRoleEnv);
            if (role == nullptr || std::string(role) != "child")
                GTEST_SKIP() << "driver mode: run tests/verify_mpi_failure_propagation.py";

            const communication::MpiGuard &mpi = ensure_mpi();
            ASSERT_TRUE(mpi.enabled());
            ASSERT_GE(mpi.size(), 2);

            const ParsedYaml yaml(crash_config());
            const fs::path output_dir =
                fs::temp_directory_path() /
                ("opencal_crash_out_" + std::to_string(OPENCAL_CRASH_TEST_GETPID()) + "_" +
                 std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
            fs::remove_all(output_dir);

            auto sim = Simulation::init(yaml.view(), "crash_propagation", output_dir.string());
            sim.assembly().driver->add_observer(std::make_shared<ThrowingObserver>(1, 1), 1);

            // 正常情况下作业在这里被整体终止，进程不会返回；返回即说明异常没有
            // 让作业失败。
            sim.run();
            FAIL() << "run() returned although rank 1 threw during a step";
        }
    } // namespace
} // namespace opencal
