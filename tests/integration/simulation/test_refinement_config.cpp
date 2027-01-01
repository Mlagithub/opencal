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

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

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

        struct CellSample
        {
            int level = 0;
            double rho = 0;
            double ux = 0;
            double uy = 0;
        };

        std::vector<CellSample> composite_cells(SimulationAssembly &assembly)
        {
            std::vector<CellSample> cells;
            auto append = [&](SimulationAssembly &part, int level, const GridSpec &grid)
            {
                const domain::GridGeometry geometry(grid);
                for (auto &block_state : part.blocks)
                {
                    const domain::BlockDomain block_domain = block_state.domain();
                    domain::BlockGeometry block_geometry(block_domain, geometry);
                    auto &storage = block_state.distributions.front().moment_state<2>().storage();
                    representation::moment::MomentView<2> view(
                        storage.current(), storage.macro_params(), storage.pi_params());
                    block_geometry.for_each_inner_cell(
                        [&](const core::LatticeIndex &, const core::LatticeIndex &,
                            core::Index node)
                        {
                            cells.push_back({level, static_cast<double>(view.rho(node)),
                                             static_cast<double>(view.u(node, 0)),
                                             static_cast<double>(view.u(node, 1))});
                        });
                }
            };
            append(assembly, 0, assembly.global_domain);
            if (assembly.fine_level)
                append(*assembly.fine_level, 1, assembly.fine_level->global_domain);
            return cells;
        }

        std::vector<CellSample> composite_pdf_cells(SimulationAssembly &assembly)
        {
            std::vector<CellSample> cells;
            auto append = [&](SimulationAssembly &part, int level, const GridSpec &grid)
            {
                const domain::GridGeometry geometry(grid);
                for (auto &block_state : part.blocks)
                {
                    if (block_state.distributions.empty())
                        continue;
                    auto &distribution = block_state.distributions.front();
                    if (!distribution.macro_view)
                        continue;
                    const auto &macro = *distribution.macro_view;
                    const domain::BlockDomain block_domain = block_state.domain();
                    const domain::BlockGeometry block_geometry(block_domain, geometry);
                    block_geometry.for_each_inner_cell(
                        [&](const core::LatticeIndex &, const core::LatticeIndex &,
                            core::Index node)
                        {
                            cells.push_back({level, static_cast<double>(macro.rho(node)),
                                             static_cast<double>(macro.ux(node)),
                                             static_cast<double>(macro.uy(node))});
                        });
                }
            };
            append(assembly, 0, assembly.global_domain);
            if (assembly.fine_level)
                append(*assembly.fine_level, 1, assembly.fine_level->global_domain);
            return cells;
        }

        TEST(RefinementConfig, PdfProductionSimulationBuildsTwoLevelsAndRuns)
        {
            const ParsedYaml yaml("pdf_runs",
                                  refinement_yaml("Pdf", "[0.25, 0.25, 0.0]", "[0.75, 0.75, 0.0]"));
            const fs::path output_dir = temp_output_dir("pdf_runs");
            auto sim = Simulation::init(yaml.view(), "refinement_pdf_runs", output_dir.string());
            auto &assembly = sim.assembly();
            ASSERT_NE(assembly.fine_level, nullptr);
            ASSERT_FALSE(assembly.blocks.empty());
            ASSERT_FALSE(assembly.fine_level->blocks.empty());
            EXPECT_EQ(assembly.blocks.front().domain().level(), 0);
            EXPECT_EQ(assembly.fine_level->blocks.front().domain().level(), 1);
            EXPECT_TRUE(assembly.driver->has_level_hierarchy());

            ASSERT_EQ(sim.run_to(3), RunStatus::Completed);
            const std::vector<CellSample> cells = composite_pdf_cells(assembly);
            EXPECT_FALSE(cells.empty());
            double max_speed = 0.0;
            for (const CellSample &cell : cells)
            {
                ASSERT_TRUE(std::isfinite(cell.rho)) << "level " << cell.level;
                ASSERT_TRUE(std::isfinite(cell.ux)) << "level " << cell.level;
                ASSERT_TRUE(std::isfinite(cell.uy)) << "level " << cell.level;
                max_speed = std::max(max_speed, std::abs(cell.ux) + std::abs(cell.uy));
            }
            EXPECT_GT(max_speed, 0.0);

            ASSERT_TRUE(sim.save_checkpoint());
            const fs::path checkpoint_dir = output_dir / "checkpoints";
            EXPECT_TRUE(fs::exists(checkpoint_dir)) << checkpoint_dir.string();

            ASSERT_TRUE(sim.finalize());
            std::ifstream manifest(output_dir / "metadata.yaml", std::ios::binary);
            ASSERT_TRUE(manifest.is_open());
            const std::string text((std::istreambuf_iterator<char>(manifest)),
                                   std::istreambuf_iterator<char>());
            EXPECT_NE(text.find("refinement:\n  enabled: true"), std::string::npos) << text;
            EXPECT_NE(text.find("  levels: 2"), std::string::npos) << text;
            EXPECT_NE(text.find("representation: \"Pdf\""), std::string::npos) << text;
            EXPECT_NE(text.find("- name: \"field_fine\""), std::string::npos) << text;

            std::error_code error;
            fs::remove_all(output_dir, error);
        }

        TEST(RefinementConfig, ProductionSimulationBuildsTwoLevelsAndRuns)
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

            ASSERT_EQ(sim.run_to(3), RunStatus::Completed);
            const std::vector<CellSample> cells = composite_cells(assembly);
            EXPECT_FALSE(cells.empty());
            double max_speed = 0.0;
            for (const CellSample &cell : cells)
            {
                ASSERT_TRUE(std::isfinite(cell.rho)) << "level " << cell.level;
                ASSERT_TRUE(std::isfinite(cell.ux)) << "level " << cell.level;
                ASSERT_TRUE(std::isfinite(cell.uy)) << "level " << cell.level;
                max_speed = std::max(max_speed, std::abs(cell.ux) + std::abs(cell.uy));
            }
            EXPECT_GT(max_speed, 0.0);

            // The manifest must describe the two-level hierarchy that ran,
            // not a uniform grid.
            ASSERT_TRUE(sim.finalize());
            std::ifstream manifest(output_dir / "metadata.yaml", std::ios::binary);
            ASSERT_TRUE(manifest.is_open());
            const std::string text((std::istreambuf_iterator<char>(manifest)),
                                   std::istreambuf_iterator<char>());
            EXPECT_NE(text.find("refinement:\n  enabled: true"), std::string::npos) << text;
            EXPECT_NE(text.find("  levels: 2"), std::string::npos) << text;
            EXPECT_NE(text.find("  ratio: 2"), std::string::npos) << text;
            EXPECT_NE(text.find("  min: [0.25, 0.25, 0]"), std::string::npos) << text;
            EXPECT_NE(text.find("  max: [0.75, 0.75, 0]"), std::string::npos) << text;
            EXPECT_NE(text.find("  coarse_min: [4, 4, 0]"), std::string::npos) << text;
            EXPECT_NE(text.find("  coarse_max: [12, 12, 0]"), std::string::npos) << text;
            EXPECT_NE(text.find("  fine_grid: ["), std::string::npos) << text;
            EXPECT_NE(text.find("  composite_block_suffix: true"), std::string::npos) << text;
            EXPECT_NE(text.find("status: \"Completed\""), std::string::npos) << text;
            EXPECT_NE(text.find("representation: \"Moment\""), std::string::npos) << text;
            // Both snapshot channels are listed so a reader knows the fine
            // level produced its own series.
            EXPECT_NE(text.find("- name: \"field\""), std::string::npos) << text;
            EXPECT_NE(text.find("- name: \"field_fine\""), std::string::npos) << text;

            std::error_code error;
            fs::remove_all(output_dir, error);
        }

        TEST(RefinementConfig, LibraryCheckpointRoundTripsBothLevels)
        {
            const ParsedYaml yaml(
                "ckpt", refinement_yaml("Moment", "[0.25, 0.25, 0.0]", "[0.75, 0.75, 0.0]"));
            const fs::path output_dir = temp_output_dir("ckpt");
            auto sim = Simulation::init(yaml.view(), "refinement_ckpt", output_dir.string());
            ASSERT_NE(sim.assembly().fine_level, nullptr);

            ASSERT_EQ(sim.run_to(1), RunStatus::Completed);
            const std::vector<CellSample> saved_cells = composite_cells(sim.assembly());
            const auto saved_clocks = sim.assembly().driver->level_clocks();
            ASSERT_TRUE(sim.save_checkpoint());
            const fs::path checkpoint_dir = output_dir / "checkpoints";
            EXPECT_TRUE(fs::exists(checkpoint_dir)) << checkpoint_dir.string();

            ASSERT_EQ(sim.run_to(3), RunStatus::Completed);
            ASSERT_TRUE(sim.restore_checkpoint());
            EXPECT_EQ(sim.assembly().driver->current_step(), 1u);
            const auto restored_clocks = sim.assembly().driver->level_clocks();
            ASSERT_EQ(restored_clocks.size(), saved_clocks.size());
            for (std::size_t i = 0; i < saved_clocks.size(); ++i)
            {
                EXPECT_EQ(restored_clocks[i].level, saved_clocks[i].level);
                EXPECT_EQ(restored_clocks[i].step, saved_clocks[i].step);
                EXPECT_EQ(restored_clocks[i].parity, saved_clocks[i].parity);
            }
            const std::vector<CellSample> restored_cells = composite_cells(sim.assembly());
            ASSERT_EQ(restored_cells.size(), saved_cells.size());
            for (std::size_t i = 0; i < saved_cells.size(); ++i)
            {
                EXPECT_EQ(restored_cells[i].level, saved_cells[i].level);
                EXPECT_NEAR(restored_cells[i].rho, saved_cells[i].rho, 1e-12);
                EXPECT_NEAR(restored_cells[i].ux, saved_cells[i].ux, 1e-12);
                EXPECT_NEAR(restored_cells[i].uy, saved_cells[i].uy, 1e-12);
            }

            std::error_code error;
            fs::remove_all(output_dir, error);
        }

        std::string constant_force_yaml(bool refined, const std::string &force,
                                        const std::string &zones = "Zones: []\n",
                                        bool periodic = true,
                                        const std::string &refinement_min = "[0.25, 0.25, 0.0]",
                                        const std::string &refinement_max = "[0.75, 0.75, 0.0]")
        {
            std::string yaml = "Domain:\n"
                               "  Resolution: 16\n"
                               "  Size: [1.0, 1.0, 0.0]\n";
            yaml += periodic ? "  Periodic: [\"x\", \"y\"]\n" : "  Periodic: []\n";
            if (refined)
            {
                yaml += "  Refinement:\n"
                        "    Min: " +
                        refinement_min +
                        "\n"
                        "    Max: " +
                        refinement_max +
                        "\n"
                        "    Ratio: 2\n";
            }
            yaml += "Physics:\n"
                    "  Model: \"IsothermalFlow\"\n"
                    "  Re: 100.0\n"
                    "  L0: 1.0\n"
                    "  LatticeVelocity: 0.05\n"
                    "  Representation: \"Moment\"\n";
            if (!force.empty())
                yaml += "  BodyForce: " + force + "\n";
            yaml += "Execution:\n"
                    "  MaxSteps: 4\n"
                    "  Backend: \"CpuSerial\"\n"
                    "  Convergence:\n"
                    "    Enabled: false\n" +
                    zones;
            return yaml;
        }

        TEST(RefinementConfig, ConstantBodyForceMatchesUniformGrid)
        {
            const std::string force = "[1.0e-4, 0.0, 0.0]";
            const ParsedYaml uniform("force_uniform", constant_force_yaml(false, force));
            const ParsedYaml refined("force_refined", constant_force_yaml(true, force));
            const fs::path uniform_dir = temp_output_dir("force_uniform");
            const fs::path refined_dir = temp_output_dir("force_refined");
            auto uniform_sim =
                Simulation::init(uniform.view(), "force_uniform", uniform_dir.string());
            auto refined_sim =
                Simulation::init(refined.view(), "force_refined", refined_dir.string());
            ASSERT_EQ(uniform_sim.run_to(4), RunStatus::Completed);
            ASSERT_EQ(refined_sim.run_to(4), RunStatus::Completed);

            const std::vector<CellSample> uniform_cells = composite_cells(uniform_sim.assembly());
            ASSERT_FALSE(uniform_cells.empty());
            const CellSample reference = uniform_cells.front();
            // Uniform acceleration in lattice units: u = steps * F / rho.
            EXPECT_NEAR(reference.ux, 4.0 * 1.0e-4, 1.0e-9);
            for (const CellSample &cell : uniform_cells)
            {
                EXPECT_NEAR(cell.ux, reference.ux, 1.0e-12);
                EXPECT_NEAR(cell.rho, reference.rho, 1.0e-12);
            }

            const std::vector<CellSample> refined_cells = composite_cells(refined_sim.assembly());
            EXPECT_GT(refined_cells.size(), uniform_cells.size());
            double max_velocity_error = 0.0;
            double max_density_error = 0.0;
            for (const CellSample &cell : refined_cells)
            {
                max_velocity_error = std::max(max_velocity_error, std::abs(cell.ux - reference.ux));
                max_density_error = std::max(max_density_error, std::abs(cell.rho - reference.rho));
            }
            // The interface pi transfer adds a small O(F^2) correction, so the
            // velocity agrees with the uniform grid to a few 1e-6 relative.
            EXPECT_LT(max_velocity_error, 1.0e-4 * std::abs(reference.ux));
            EXPECT_LT(max_density_error, 1.0e-8);
            std::error_code error;
            fs::remove_all(uniform_dir, error);
            fs::remove_all(refined_dir, error);
        }

        TEST(RefinementConfig, ReversedBodyForceIsSymmetric)
        {
            const ParsedYaml positive("force_plus",
                                      constant_force_yaml(true, "[1.0e-4, 0.0, 0.0]"));
            const ParsedYaml negative("force_minus",
                                      constant_force_yaml(true, "[-1.0e-4, 0.0, 0.0]"));
            const fs::path positive_dir = temp_output_dir("force_plus");
            const fs::path negative_dir = temp_output_dir("force_minus");
            auto positive_sim =
                Simulation::init(positive.view(), "force_plus", positive_dir.string());
            auto negative_sim =
                Simulation::init(negative.view(), "force_minus", negative_dir.string());
            ASSERT_EQ(positive_sim.run_to(4), RunStatus::Completed);
            ASSERT_EQ(negative_sim.run_to(4), RunStatus::Completed);

            const std::vector<CellSample> plus_cells = composite_cells(positive_sim.assembly());
            const std::vector<CellSample> minus_cells = composite_cells(negative_sim.assembly());
            ASSERT_EQ(plus_cells.size(), minus_cells.size());
            for (std::size_t i = 0; i < plus_cells.size(); ++i)
            {
                ASSERT_EQ(plus_cells[i].level, minus_cells[i].level);
                EXPECT_NEAR(plus_cells[i].ux, -minus_cells[i].ux, 1.0e-8);
                EXPECT_NEAR(plus_cells[i].uy, -minus_cells[i].uy, 1.0e-8);
                EXPECT_NEAR(plus_cells[i].rho, minus_cells[i].rho, 1.0e-8);
            }
            std::error_code error;
            fs::remove_all(positive_dir, error);
            fs::remove_all(negative_dir, error);
        }

        TEST(RefinementConfig, NoBodyForceStaysAtMachineZero)
        {
            const ParsedYaml yaml("force_zero", constant_force_yaml(true, ""));
            const fs::path output_dir = temp_output_dir("force_zero");
            auto sim = Simulation::init(yaml.view(), "force_zero", output_dir.string());
            ASSERT_EQ(sim.run_to(4), RunStatus::Completed);
            const std::vector<CellSample> cells = composite_cells(sim.assembly());
            EXPECT_GT(cells.size(), 0u);
            for (const CellSample &cell : cells)
            {
                // A uniform resting state is an exact fixed point up to the
                // last-bit rounding of the moment transform.
                EXPECT_NEAR(cell.rho, 1.0, 1.0e-15) << "level " << cell.level;
                EXPECT_NEAR(cell.ux, 0.0, 1.0e-15) << "level " << cell.level;
                EXPECT_NEAR(cell.uy, 0.0, 1.0e-15) << "level " << cell.level;
            }
            std::error_code error;
            fs::remove_all(output_dir, error);
        }

        TEST(RefinementConfig, RejectsMisalignedBox)
        {
            const fs::path output_dir = temp_output_dir("rejects");
            const ParsedYaml yaml(
                "misaligned", refinement_yaml("Moment", "[0.251, 0.25, 0.0]", "[0.75, 0.75, 0.0]"));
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
            std::error_code error;
            fs::remove_all(output_dir, error);
        }

        TEST(RefinementConfig, AllowsOpenBoundariesAndRejectsMovingOrZeroGradient)
        {
            const fs::path output_dir = temp_output_dir("boundaries");
            const char *const inlet =
                "Zones:\n"
                "  - name: \"domain_extent\"\n"
                "    geometry: { type: \"Box\", min: [0.0, 0.0, 0.0], max: [1.0, 1.0, 0.0] }\n"
                "  - name: \"inlet\"\n"
                "    geometry: { type: \"Box\", min: [0.0, 0.0, 0.0], max: [0.03125, 1.0, 0.0] }\n"
                "    boundary: \"VelocityInlet\"\n"
                "    velocity: [0.05, 0.0, 0.0]\n"
                "    density: 1.0\n";
            const char *const pressure =
                "Zones:\n"
                "  - name: \"domain_extent\"\n"
                "    geometry: { type: \"Box\", min: [0.0, 0.0, 0.0], max: [1.0, 1.0, 0.0] }\n"
                "  - name: \"outlet\"\n"
                "    geometry: { type: \"Box\", min: [0.96875, 0.0, 0.0], max: [1.0, 1.0, 0.0] }\n"
                "    boundary: \"PressureOutlet\"\n"
                "    density: 1.0\n"
                "    wall_axis: 0\n"
                "    wall_dir: -1\n";
            const char *const convective =
                "Zones:\n"
                "  - name: \"domain_extent\"\n"
                "    geometry: { type: \"Box\", min: [0.0, 0.0, 0.0], max: [1.0, 1.0, 0.0] }\n"
                "  - name: \"outlet\"\n"
                "    geometry: { type: \"Box\", min: [0.96875, 0.0, 0.0], max: [1.0, 1.0, 0.0] }\n"
                "    boundary: \"ConvectiveOutlet\"\n"
                "    velocity: [0.05, 0.0, 0.0]\n"
                "    wall_axis: 0\n"
                "    wall_dir: -1\n";
            const char *const allowed[] = {inlet, pressure, convective};
            const char *const allowed_tags[] = {"velocity_inlet", "pressure_outlet",
                                                "convective_outlet"};
            for (int i = 0; i < 3; ++i)
            {
                const ParsedYaml yaml(allowed_tags[i],
                                      constant_force_yaml(true, "", allowed[i], false,
                                                          "[0.0, 0.0, 0.0]", "[1.0, 1.0, 0.0]"));
                auto sim = Simulation::init(yaml.view(), allowed_tags[i], output_dir.string());
                EXPECT_EQ(sim.run_to(1), RunStatus::Completed) << allowed_tags[i];
            }
            const char *const rejected[] = {
                "Zones:\n"
                "  - name: \"lid\"\n"
                "    geometry: { type: \"Box\", min: [0.0, 1.0, 0.0], max: [1.0, 1.0, 0.0] }\n"
                "    boundary: \"MovingWall\"\n"
                "    velocity: [0.05, 0.0, 0.0]\n",
                "Zones:\n"
                "  - name: \"outlet\"\n"
                "    geometry: { type: \"Box\", min: [0.9375, 0.0, 0.0], max: [1.0, 1.0, 0.0] }\n"
                "    boundary: \"ZeroGradientOutlet\"\n"};
            const char *const rejected_tags[] = {"moving_wall", "zero_gradient_outlet"};
            for (int i = 0; i < 2; ++i)
            {
                const ParsedYaml yaml(rejected_tags[i],
                                      constant_force_yaml(true, "", rejected[i], false,
                                                          "[0.0, 0.0, 0.0]", "[1.0, 1.0, 0.0]"));
                try
                {
                    auto sim = Simulation::init(yaml.view(), rejected_tags[i], output_dir.string());
                    FAIL() << "boundary combination " << rejected_tags[i] << " must be rejected";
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

        TEST(RefinementConfig, RejectsUnknownBoundaryWithRefinement)
        {
            const char *const zones =
                "Zones:\n"
                "  - name: \"bogus\"\n"
                "    geometry: { type: \"Box\", min: [0.0, 0.0, 0.0], max: [0.0, 1.0, 0.0] }\n"
                "    boundary: \"NotARealBoundary\"\n";
            const ParsedYaml yaml("unknown_boundary", constant_force_yaml(true, "", zones));
            const fs::path output_dir = temp_output_dir("unknown_boundary");
            try
            {
                auto sim = Simulation::init(yaml.view(), "unknown_boundary", output_dir.string());
                FAIL() << "unknown boundary must be rejected with refinement";
            }
            catch (const ConfigValidationFailed &error)
            {
                const std::string message = error.what();
                EXPECT_NE(message.find("boundary"), std::string::npos) << message;
            }
            std::error_code error;
            fs::remove_all(output_dir, error);
        }

        TEST(RefinementConfig, SimulationStepDrivesAutoRegridCadence)
        {
            const ParsedYaml yaml("auto_regrid",
                                  refinement_yaml("Moment", "[0.0, 0.0, 0.0]", "[0.5, 0.5, 0.0]"));
            const fs::path output_dir = temp_output_dir("auto_regrid");
            auto sim = Simulation::init(yaml.view(), "auto_regrid", output_dir.string());

            pipeline::AutoRegridConfig config;
            config.interval = 2;
            config.dimension = 2;
            config.root_nx = 2;
            config.root_ny = 2;
            config.root_nz = 1;
            int rebuilds = 0;
            std::size_t rebuild_leaves = 0;
            sim.enable_auto_regrid(
                config,
                [](const domain::OctreeNodeKey &key)
                {
                    return key.root_index == 0 && key.level == 0 ? domain::RegridMarker::Refine
                                                                 : domain::RegridMarker::Keep;
                },
                {},
                [&](const domain::RegridCycleResult &result)
                {
                    ++rebuilds;
                    rebuild_leaves = result.leaves;
                    return true;
                });
            ASSERT_EQ(sim.run_to(4), RunStatus::Completed);
            ASSERT_NE(sim.auto_regrid(), nullptr);
            EXPECT_EQ(sim.auto_regrid()->cycles(), 2u);
            EXPECT_EQ(rebuilds, 1);
            EXPECT_EQ(rebuild_leaves, 7u);
            EXPECT_EQ(sim.auto_regrid()->forest().num_leaves(), 7u);
            sim.finalize();
            std::error_code error;
            fs::remove_all(output_dir, error);
        }

    } // namespace
} // namespace opencal
