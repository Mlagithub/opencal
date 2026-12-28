// ============================================================================
//  test_moment_pressure_outlet.cpp — assembly checks for the moment pressure outlet
// ============================================================================
//
//  A pressure outlet copies momentum and stress from a donor one cell inward.
//  A missing donor, a donor outside the block interior or a solid donor cannot
//  produce that value, so the moment builder must reject the configuration
//  with a readable message instead of building a scheme that reads stale or
//  solid data.  These cases drive the full Simulation::init path so the zone
//  parsing, patch construction and builder checks are exercised together.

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
#define OPENCAL_PO_TEST_GETPID _getpid
#else
#include <unistd.h>
#define OPENCAL_PO_TEST_GETPID getpid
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

    /// Small 8 x 8 channel with a wall on x = 0 and the outlet zone on x = 7.
    /// The placeholder fields let each case vary only the condition under test.
    std::string channel_config(const std::string &density, const std::string &wall_dir,
                               const std::string &extra_zones,
                               const std::string &outlet_min = "[0.875, 0.0, 0.0]",
                               const std::string &outlet_max = "[0.875, 0.875, 0.0]")
    {
        std::string yaml = R"YAML(
Domain:
  Resolution: 8
  Periodic: ["y"]

Physics:
  Model: "IsothermalFlow"
  Representation: "Moment"
  Lattice: "D2Q9"
  Dynamics: "BGK"
  Re: 100.0
  L0: 1.0
  LatticeVelocity: 0.05

InitialCondition:
  type: "UniformFlow"
  velocity: [0.02, 0.0, 0.0]

Execution:
  MaxSteps: 1
  Backend: "CpuSerial"
  Convergence:
    Enabled: false

Zones:
  - name: "left_wall"
    geometry: { type: "Box", min: [0.0, 0.0, 0.0], max: [0.0, 0.875, 0.0] }
    boundary: "BounceBack"
  - name: "outlet"
    geometry: { type: "Box", min: @@OUTLET_MIN@@, max: @@OUTLET_MAX@@ }
    boundary: "PressureOutlet"
    density: @@DENSITY@@
    wall_axis: 0
    wall_dir: @@WALL_DIR@@
@@EXTRA@@
)YAML";
        yaml = replace_all(std::move(yaml), "@@DENSITY@@", density);
        yaml = replace_all(std::move(yaml), "@@WALL_DIR@@", wall_dir);
        yaml = replace_all(std::move(yaml), "@@EXTRA@@", extra_zones);
        yaml = replace_all(std::move(yaml), "@@OUTLET_MIN@@", outlet_min);
        yaml = replace_all(std::move(yaml), "@@OUTLET_MAX@@", outlet_max);
        return yaml;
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
                         ("opencal_pressure_outlet_" + tag + "_" +
                          std::to_string(OPENCAL_PO_TEST_GETPID()) + "_" + std::to_string(stamp));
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
            auto sim = opencal::Simulation::init(params.view(), "pressure_outlet_" + tag,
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

    TEST(MomentPressureOutletAssembly, AcceptsValidDonor)
    {
        if (opencal::communication::MpiGuard::instance().enabled())
            GTEST_SKIP() << "the assembly cases run a single-rank moment case";

        const InitOutcome outcome = try_init(channel_config("1.05", "-1", ""), "valid");
        EXPECT_TRUE(outcome.ok) << outcome.error;
    }

    TEST(MomentPressureOutletAssembly, RejectsSolidDonor)
    {
        if (opencal::communication::MpiGuard::instance().enabled())
            GTEST_SKIP() << "the assembly cases run a single-rank moment case";

        // The plug covers x = 6, which is the donor cell of the outlet on x = 7.
        const std::string plug = R"YAML(
  - name: "plug"
    geometry: { type: "Box", min: [0.75, 0.0, 0.0], max: [0.75, 0.875, 0.0] }
    boundary: "BounceBack"
)YAML";
        const InitOutcome outcome = try_init(channel_config("1.05", "-1", plug), "solid_donor");
        EXPECT_FALSE(outcome.ok);
        EXPECT_NE(outcome.error.find("PressureOutlet"), std::string::npos) << outcome.error;
        EXPECT_NE(outcome.error.find("outlet"), std::string::npos) << outcome.error;
        EXPECT_NE(outcome.error.find("solid"), std::string::npos) << outcome.error;
    }

    TEST(MomentPressureOutletAssembly, RejectsMissingDonor)
    {
        if (opencal::communication::MpiGuard::instance().enabled())
            GTEST_SKIP() << "the assembly cases run a single-rank moment case";

        // wall_dir +1 steps from x = 7 out of the grid, so no donor exists.
        const InitOutcome outcome = try_init(channel_config("1.05", "1", ""), "missing_donor");
        EXPECT_FALSE(outcome.ok);
        EXPECT_NE(outcome.error.find("PressureOutlet"), std::string::npos) << outcome.error;
        EXPECT_NE(outcome.error.find("outlet"), std::string::npos) << outcome.error;
        EXPECT_NE(outcome.error.find("no donor"), std::string::npos) << outcome.error;
    }

    TEST(MomentPressureOutletAssembly, RejectsDonorInsideSamePatch)
    {
        if (opencal::communication::MpiGuard::instance().enabled())
            GTEST_SKIP() << "the assembly cases run a single-rank moment case";

        // An outlet box covering x = 6 and x = 7 makes the donor of the x = 7
        // node (x = 6) another node of the same patch.  Reading it in the same
        // pass would depend on the visit order on the host and race on the
        // device, so assembly must refuse the configuration.
        const InitOutcome outcome =
            try_init(channel_config("1.05", "-1", "", "[0.75, 0.0, 0.0]", "[0.875, 0.875, 0.0]"),
                     "multi_layer");
        EXPECT_FALSE(outcome.ok);
        EXPECT_NE(outcome.error.find("PressureOutlet"), std::string::npos) << outcome.error;
        EXPECT_NE(outcome.error.find("outlet"), std::string::npos) << outcome.error;
        EXPECT_NE(outcome.error.find("patch node"), std::string::npos) << outcome.error;
        EXPECT_NE(outcome.error.find("multi-layer"), std::string::npos) << outcome.error;
    }

    TEST(MomentPressureOutletAssembly, RejectsNonPositiveDensity)
    {
        if (opencal::communication::MpiGuard::instance().enabled())
            GTEST_SKIP() << "the assembly cases run a single-rank moment case";

        const InitOutcome outcome = try_init(channel_config("0.0", "-1", ""), "zero_density");
        EXPECT_FALSE(outcome.ok);
        EXPECT_NE(outcome.error.find("PressureOutlet"), std::string::npos) << outcome.error;
        EXPECT_NE(outcome.error.find("outlet"), std::string::npos) << outcome.error;
        EXPECT_NE(outcome.error.find("positive density"), std::string::npos) << outcome.error;
    }

} // namespace
