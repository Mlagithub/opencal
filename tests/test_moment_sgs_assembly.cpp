// ============================================================================
//  test_moment_sgs_assembly.cpp — Moment + SGS assembly path
// ============================================================================
//
//  The capability table is the single authority on which physics combinations
//  are legal.  Assembly must accept the legal Moment combinations through the
//  full Simulation::init path (so the builder actually instantiates the chosen
//  subgrid model) and must reject every illegal one with a message naming the
//  offending configuration field instead of silently dropping the model.

#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/pipeline/simulation.hpp>

#include <paramweave/parameter.h>

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>

#ifdef _WIN32
#include <process.h>
#define OPENCAL_SGS_TEST_GETPID _getpid
#else
#include <unistd.h>
#define OPENCAL_SGS_TEST_GETPID getpid
#endif

namespace
{

    std::string replace_all(std::string text, const std::string &from, const std::string &to)
    {
        std::size_t pos = 0;
        while ((pos = text.find(from, pos)) != std::string::npos)
        {
            text.replace(pos, from.size(), to);
            pos += to.size();
        }
        return text;
    }

    /// A tiny periodic 3D Moment case; only the selection fields vary between the
    /// cases so the test isolates the capability and assembly checks.
    std::string moment_config(const std::string &sgs, const std::string &dynamics = "BGK",
                              const std::string &backend = "CpuSerial",
                              const std::string &lattice = "D3Q19")
    {
        std::string yaml = R"YAML(
Domain:
  Resolution: 4
  Size: [0.5, 0.5, 0.5]
  Periodic: ["x-axis", "y-axis", "z-axis"]

Physics:
  Model: "IsothermalFlow"
  Representation: "Moment"
  Lattice: "@@LATTICE@@"
  Dynamics: "@@DYNAMICS@@"
  Sgs: "@@SGS@@"
  Re: 100.0
  L0: 1.0
  LatticeVelocity: 0.05

InitialCondition:
  type: "UniformFlow"
  velocity: [0.02, 0.0, 0.0]

Execution:
  MaxSteps: 1
  Backend: "@@BACKEND@@"
  Convergence:
    Enabled: false
)YAML";
        yaml = replace_all(std::move(yaml), "@@LATTICE@@", lattice);
        yaml = replace_all(std::move(yaml), "@@DYNAMICS@@", dynamics);
        yaml = replace_all(std::move(yaml), "@@SGS@@", sgs);
        return replace_all(std::move(yaml), "@@BACKEND@@", backend);
    }

    struct InitOutcome
    {
        bool ok = false;
        std::string error;
    };

    /// Run one configuration through Simulation::init with a private output
    /// directory and report the validation message on failure.
    InitOutcome try_init(const std::string &yaml, const std::string &tag)
    {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        const auto dir = std::filesystem::temp_directory_path() /
                         ("opencal_moment_sgs_" + tag + "_" +
                          std::to_string(OPENCAL_SGS_TEST_GETPID()) + "_" + std::to_string(stamp));
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
        const auto config_path = dir / "case.yaml";
        {
            std::ofstream out(config_path, std::ios::binary | std::ios::trunc);
            out << yaml;
        }

        InitOutcome outcome;
        try
        {
            paramweave::Parameter params;
            params.load(config_path.string());
            auto sim = opencal::Simulation::init(params.view(), "moment_sgs_" + tag,
                                                 (dir / "out").string());
            (void)sim;
            outcome.ok = true;
        }
        catch (const std::exception &error)
        {
            outcome.ok = false;
            outcome.error = error.what();
        }

        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        return outcome;
    }

    bool mpi_active()
    {
        return opencal::communication::MpiGuard::instance().enabled();
    }

    TEST(MomentSgsAssembly, AcceptsMomentWithSmagorinskyWrapper)
    {
        if (mpi_active())
            GTEST_SKIP() << "the assembly cases run a single-rank moment case";

        const InitOutcome outcome = try_init(moment_config("Smagorinsky"), "smagorinsky");
        EXPECT_TRUE(outcome.ok) << outcome.error;
    }

    TEST(MomentSgsAssembly, AcceptsMomentWithWaleWrapper)
    {
        if (mpi_active())
            GTEST_SKIP() << "the assembly cases run a single-rank moment case";

        const InitOutcome outcome = try_init(moment_config("Wale"), "wale");
        EXPECT_TRUE(outcome.ok) << outcome.error;
    }

    TEST(MomentSgsAssembly, AcceptsAliasDynamicsWithoutSgsField)
    {
        if (mpi_active())
            GTEST_SKIP() << "the assembly cases run a single-rank moment case";

        const InitOutcome outcome = try_init(moment_config("None", "Smagorinsky"), "alias");
        EXPECT_TRUE(outcome.ok) << outcome.error;
    }

    TEST(MomentSgsAssembly, AcceptsMomentWithoutSgsWrapper)
    {
        if (mpi_active())
            GTEST_SKIP() << "the assembly cases run a single-rank moment case";

        const InitOutcome outcome = try_init(moment_config("None"), "none");
        EXPECT_TRUE(outcome.ok) << outcome.error;
    }

    TEST(MomentSgsAssembly, AcceptsCumulantWithWaleOnCpu)
    {
        if (mpi_active())
            GTEST_SKIP() << "the assembly cases run a single-rank moment case";

        const InitOutcome outcome =
            try_init(moment_config("Wale", "Cumulant", "CpuSerial", "D3Q27"), "cumulant_wale_cpu");
        EXPECT_TRUE(outcome.ok) << outcome.error;
    }

    TEST(MomentSgsAssembly, RejectsCumulantWithCudaBackendAndSgs)
    {
        const InitOutcome outcome =
            try_init(moment_config("Smagorinsky", "Cumulant", "Cuda"), "cumulant_cuda");
        EXPECT_FALSE(outcome.ok);
        EXPECT_NE(outcome.error.find("Cumulant"), std::string::npos) << outcome.error;
        EXPECT_NE(outcome.error.find("Physics.Sgs"), std::string::npos) << outcome.error;
        EXPECT_NE(outcome.error.find("Cuda"), std::string::npos) << outcome.error;
    }

    TEST(MomentSgsAssembly, RejectsConflictingAliasAndExplicitSgs)
    {
        const InitOutcome outcome =
            try_init(moment_config("Wale", "Smagorinsky"), "alias_conflict");
        EXPECT_FALSE(outcome.ok);
        EXPECT_NE(outcome.error.find("Physics.Dynamics"), std::string::npos) << outcome.error;
        EXPECT_NE(outcome.error.find("Physics.Sgs"), std::string::npos) << outcome.error;
    }

    TEST(MomentSgsAssembly, RejectsRuleWithoutMomentImplementation)
    {
        const InitOutcome outcome =
            try_init(moment_config("Smagorinsky", "MRT"), "unsupported_rule");
        EXPECT_FALSE(outcome.ok);
        EXPECT_NE(outcome.error.find("Physics.Dynamics"), std::string::npos) << outcome.error;
        EXPECT_NE(outcome.error.find("Moment"), std::string::npos) << outcome.error;
    }

    TEST(MomentSgsAssembly, RejectsUnknownSgsValue)
    {
        const InitOutcome outcome = try_init(moment_config("Bogus"), "unknown_sgs");
        EXPECT_FALSE(outcome.ok);
        EXPECT_NE(outcome.error.find("Sgs"), std::string::npos) << outcome.error;
        EXPECT_NE(outcome.error.find("Bogus"), std::string::npos) << outcome.error;
    }

} // namespace
