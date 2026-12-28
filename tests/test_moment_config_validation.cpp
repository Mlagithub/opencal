// ============================================================================
//  test_moment_config_validation.cpp — configuration checks shared by builders
// ============================================================================
//
//  A Periodic zone selects nodes that the solver treats as wrapping across
//  the grid; on an axis whose global periodicity is disabled those nodes are
//  not streamed and keep stale values.  These cases drive the full
//  Simulation::init path to verify that the configuration is rejected with a
//  readable message instead of producing a run that reads uninitialised data.

#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/pipeline/simulation.hpp>

#include <paramweave/parameter.h>

#include <gtest/gtest.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>

#ifdef _WIN32
#include <process.h>
#define OPENCAL_CONFIG_TEST_GETPID _getpid
#else
#include <unistd.h>
#define OPENCAL_CONFIG_TEST_GETPID getpid
#endif

namespace
{

    std::string periodic_zone_config(const std::string &representation)
    {
        std::string yaml = R"YAML(
Domain:
  Resolution: 8
  Periodic: ["y"]

Physics:
  Model: "IsothermalFlow"
  Representation: "@@REPRESENTATION@@"
  Lattice: "D2Q9"
  Dynamics: "BGK"
  Re: 100.0
  L0: 1.0
  LatticeVelocity: 0.05

Execution:
  MaxSteps: 1
  Backend: "CpuSerial"
  Convergence:
    Enabled: false

Zones:
  - name: "periodic_x"
    geometry: { type: "Box", min: [0.0, 0.0, 0.0], max: [0.0, 0.875, 0.0] }
    boundary: "Periodic"
  - name: "far_wall"
    geometry: { type: "Box", min: [0.875, 0.0, 0.0], max: [0.875, 0.875, 0.0] }
    boundary: "BounceBack"
)YAML";
        const std::string placeholder = "@@REPRESENTATION@@";
        yaml.replace(yaml.find(placeholder), placeholder.size(), representation);
        return yaml;
    }

    struct InitOutcome
    {
        bool ok = false;
        std::string error;
    };

    InitOutcome try_init(const std::string &yaml, const std::string &tag)
    {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        const auto dir =
            std::filesystem::temp_directory_path() /
            ("opencal_config_validation_" + tag + "_" +
             std::to_string(OPENCAL_CONFIG_TEST_GETPID()) + "_" + std::to_string(stamp));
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
            auto sim = opencal::Simulation::init(params.view(), "config_validation_" + tag,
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

    void expect_periodic_zone_rejected_on_x(const std::string &representation,
                                            const std::string &tag)
    {
        const InitOutcome outcome = try_init(periodic_zone_config(representation), tag);
        EXPECT_FALSE(outcome.ok);
        EXPECT_NE(outcome.error.find("periodic_x"), std::string::npos) << outcome.error;
        EXPECT_NE(outcome.error.find("Periodic"), std::string::npos) << outcome.error;
        EXPECT_NE(outcome.error.find("x face"), std::string::npos) << outcome.error;
        EXPECT_NE(outcome.error.find("Domain.Periodic"), std::string::npos) << outcome.error;
    }

    TEST(MomentConfigValidation, RejectsPeriodicZoneOnNonPeriodicFace)
    {
        if (opencal::communication::MpiGuard::instance().enabled())
            GTEST_SKIP() << "the configuration cases run a single-rank simulation";

        expect_periodic_zone_rejected_on_x("Moment", "moment");
    }

    TEST(MomentConfigValidation, RejectsPeriodicZoneOnNonPeriodicFaceForPdf)
    {
        if (opencal::communication::MpiGuard::instance().enabled())
            GTEST_SKIP() << "the configuration cases run a single-rank simulation";

        expect_periodic_zone_rejected_on_x("Pdf", "pdf");
    }

} // namespace
