// ============================================================================
//  test_refinement_config.cpp — production entry for static refinement
// ============================================================================
//
//  Verifies that Domain.Refinement reaches the compile pipeline, builds two
//  levels on the driver and conserves the combined mass and momentum across
//  the coarse/fine interface.

#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/domain/block_geometry.hpp>
#include <OpenCAL/pipeline/simulation.hpp>
#include <OpenCAL/representation/moment/view.hpp>

#include <configweave/configweave.h>
#include <paramweave/parameter.h>

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>

#ifdef _WIN32
#include <process.h>
#define OPENCAL_REFINE_TEST_GETPID _getpid
#else
#include <unistd.h>
#define OPENCAL_REFINE_TEST_GETPID getpid
#endif

namespace opencal
{
    namespace
    {
        namespace fs = std::filesystem;

        class ParsedYaml
        {
          public:
            ParsedYaml(std::string tag, const std::string &yaml)
                : path_(
                      fs::temp_directory_path() /
                      ("opencal_refine_" + std::move(tag) + "_" +
                       std::to_string(OPENCAL_REFINE_TEST_GETPID()) + "_" +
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

        std::string refinement_yaml(const std::string &representation, const std::string &min_box,
                                    const std::string &max_box)
        {
            return "Domain:\n"
                   "  Resolution: 16\n"
                   "  Size: [1.0, 1.0, 0.0]\n"
                   "  Periodic: [\"x\", \"y\"]\n"
                   "  Refinement:\n"
                   "    Min: " +
                   min_box +
                   "\n"
                   "    Max: " +
                   max_box +
                   "\n"
                   "    Ratio: 2\n"
                   "Physics:\n"
                   "  Model: \"IsothermalFlow\"\n"
                   "  Re: 100.0\n"
                   "  L0: 1.0\n"
                   "  LatticeVelocity: 0.05\n"
                   "  Representation: \"" +
                   representation +
                   "\"\n"
                   "InitialCondition:\n"
                   "  type: \"TaylorGreenVortex\"\n"
                   "  u0: 0.05\n"
                   "Execution:\n"
                   "  MaxSteps: 3\n"
                   "  Backend: \"CpuSerial\"\n"
                   "  Convergence:\n"
                   "    Enabled: false\n"
                   "  Observers:\n"
                   "    - type: \"FieldSnapshot\"\n"
                   "      interval: 3\n"
                   "Zones: []\n";
        }

        fs::path temp_output_dir(const std::string &tag)
        {
            const fs::path dir =
                fs::temp_directory_path() /
                ("opencal_refine_out_" + tag + "_" + std::to_string(OPENCAL_REFINE_TEST_GETPID()) +
                 "_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
            fs::remove_all(dir);
            return dir;
        }

        struct GlobalTotals
        {
            double mass = 0;
            double momentum_x = 0;
            double momentum_y = 0;
        };

        GlobalTotals combined_totals(SimulationAssembly &assembly, int coarse_n, int lower,
                                     int upper)
        {
            GlobalTotals totals;
            const GridSpec coarse_grid = assembly.global_domain;
            const double fine_weight = 1.0 / static_cast<double>(2 * coarse_n * 2 * coarse_n);
            const double coarse_weight = 4.0 * fine_weight;
            const domain::GridGeometry coarse_geometry(coarse_grid);
            for (auto &block_state : assembly.blocks)
            {
                auto &storage = block_state.distributions.front().moment_state<2>().storage();
                representation::moment::MomentView<2> view(
                    storage.current(), storage.macro_params(), storage.pi_params());
                const domain::BlockDomain block_domain = block_state.domain();
                const domain::BlockGeometry geometry(block_domain, coarse_geometry);
                geometry.for_each_inner_cell(
                    [&](const core::LatticeIndex &, const core::LatticeIndex &global_cell,
                        core::Index node)
                    {
                        if (global_cell.x >= lower && global_cell.x < upper &&
                            global_cell.y >= lower && global_cell.y < upper)
                            return;
                        const double rho = static_cast<double>(view.rho(node));
                        totals.mass += rho * coarse_weight;
                        totals.momentum_x +=
                            rho * static_cast<double>(view.u(node, 0)) * coarse_weight;
                        totals.momentum_y +=
                            rho * static_cast<double>(view.u(node, 1)) * coarse_weight;
                    });
            }
            auto &fine_assembly = *assembly.fine_level;
            const GridSpec fine_grid = fine_assembly.global_domain;
            const domain::GridGeometry fine_geometry(fine_grid);
            for (auto &block_state : fine_assembly.blocks)
            {
                auto &storage = block_state.distributions.front().moment_state<2>().storage();
                representation::moment::MomentView<2> view(
                    storage.current(), storage.macro_params(), storage.pi_params());
                const domain::BlockDomain block_domain = block_state.domain();
                const domain::BlockGeometry geometry(block_domain, fine_geometry);
                geometry.for_each_inner_cell(
                    [&](const core::LatticeIndex &, const core::LatticeIndex &, core::Index node)
                    {
                        const double rho = static_cast<double>(view.rho(node));
                        totals.mass += rho * fine_weight;
                        totals.momentum_x +=
                            rho * static_cast<double>(view.u(node, 0)) * fine_weight;
                        totals.momentum_y +=
                            rho * static_cast<double>(view.u(node, 1)) * fine_weight;
                    });
            }
            return totals;
        }

        TEST(RefinementConfig, ProductionSimulationBuildsTwoLevelsAndConservesMass)
        {
            const ParsedYaml yaml(
                "runs", refinement_yaml("Moment", "[0.25, 0.25, 0.0]", "[0.75, 0.75, 0.0]"));
            const fs::path output_dir = temp_output_dir("runs");
            auto sim = Simulation::init(yaml.view(), "refinement_runs", output_dir.string());
            auto &assembly = sim.assembly();
            ASSERT_NE(assembly.fine_level, nullptr);
            ASSERT_FALSE(assembly.blocks.empty());
            ASSERT_FALSE(assembly.fine_level->blocks.empty());
            EXPECT_EQ(assembly.blocks.front().domain().level(), 0);
            EXPECT_EQ(assembly.fine_level->blocks.front().domain().level(), 1);
            EXPECT_TRUE(assembly.driver->has_level_hierarchy());
            EXPECT_EQ(assembly.fine_level->refinement_level, 1);

            const GlobalTotals before = combined_totals(assembly, 16, 4, 12);
            ASSERT_TRUE(sim.run_to(3));
            const GlobalTotals after = combined_totals(assembly, 16, 4, 12);
            EXPECT_NEAR(after.mass, before.mass, 1e-10);
            EXPECT_NEAR(after.momentum_x, before.momentum_x, 1e-10);
            EXPECT_NEAR(after.momentum_y, before.momentum_y, 1e-10);
            EXPECT_GT(std::abs(before.momentum_x) + std::abs(before.momentum_y), 0.0);

            std::error_code error;
            fs::remove_all(output_dir, error);
        }

        TEST(RefinementConfig, RejectsUnsupportedRepresentationAndMisalignedBox)
        {
            const fs::path output_dir = temp_output_dir("rejects");
            {
                const ParsedYaml yaml(
                    "pdf", refinement_yaml("Pdf", "[0.25, 0.25, 0.0]", "[0.75, 0.75, 0.0]"));
                EXPECT_THROW(Simulation::init(yaml.view(), "refinement_pdf", output_dir.string()),
                             ConfigValidationFailed);
            }
            {
                const ParsedYaml yaml("misaligned", refinement_yaml("Moment", "[0.251, 0.25, 0.0]",
                                                                    "[0.75, 0.75, 0.0]"));
                try
                {
                    auto sim =
                        Simulation::init(yaml.view(), "refinement_misaligned", output_dir.string());
                    FAIL() << "a misaligned refinement box must be rejected";
                }
                catch (const ConfigValidationFailed &error)
                {
                    const std::string message = error.what();
                    EXPECT_NE(message.find("Domain.Refinement"), std::string::npos) << message;
                }
            }
            std::error_code error;
            fs::remove_all(output_dir, error);
        }

    } // namespace
} // namespace opencal
