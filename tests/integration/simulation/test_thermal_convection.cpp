// ============================================================================
//  test_thermal_convection.cpp — 热对流模型的特征长度与浮力耦合解析
// ============================================================================
//
//  这些用例固定热对流模型的两个约束：特征长度只取全局域高度，不随块
//  分解的局部尺寸变化；Boussinesq 耦合与日志共用同一份解析后的 g_beta，
//  显式正值配置优先于按瑞利数推导的值。

#include <OpenCAL/communication/global_reduce.hpp>
#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/config.hpp>
#include <OpenCAL/core/lattice/D2Q5.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/physics/thermal_convection.hpp>
#include <OpenCAL/pipeline/simulation.hpp>
#include <OpenCAL/assembly/state_factory.hpp>
#include <OpenCAL/representation/moment/view.hpp>

#include <configweave/configweave.h>
#include <paramweave/parameter.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#include <process.h>
#define OPENCAL_THERMAL_TEST_GETPID _getpid
#else
#include <unistd.h>
#define OPENCAL_THERMAL_TEST_GETPID getpid
#endif

namespace opencal
{
    namespace
    {

        namespace fs = std::filesystem;

        using core::Index;
        using core::lattice::D2Q5;
        using core::lattice::D2Q9;

        constexpr double kRa = 1000.0;
        constexpr double kPr = 0.71;
        constexpr double kHotTemperature = 1.0;
        constexpr double kColdTemperature = 0.1;
        constexpr double kFluidTau = 0.55;

        /// 持有临时 YAML 文件与解析出的参数树，保证 cfg::View 在使用期内有效。
        class ParsedYaml
        {
          public:
            ParsedYaml(std::string tag, const std::string &yaml)
                : path_(
                      fs::temp_directory_path() /
                      ("opencal_thermal_" + std::move(tag) + "_" +
                       std::to_string(OPENCAL_THERMAL_TEST_GETPID()) + "_" +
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

        std::string model_config(double explicit_g_beta)
        {
            std::string yaml = R"YAML(
Domain:
  Resolution: 8
  Size: [1.0, 1.0, 0.0]

Physics:
  Model: "ThermalConvection"
  Ra: 1000.0
  Pr: 0.71
  L0: 1.0
  g_beta: @@G_BETA@@
)YAML";
            const std::string placeholder = "@@G_BETA@@";
            yaml.replace(yaml.find(placeholder), placeholder.size(),
                         std::to_string(explicit_g_beta));
            return yaml;
        }

        std::string simulation_config(bool decomposed = false)
        {
            std::string yaml = R"YAML(
Materials:
  hot_wall: { temperature: 1.0 }
  cold_wall: { temperature: 0.1 }

Domain:
  Resolution: 8
@@DECOMPOSITION@@

Physics:
  Model: "ThermalConvection"
  Ra: 1000.0
  Pr: 0.71
  L0: 0.016

Execution:
  MaxSteps: 5
  Backend: "CpuSerial"
  Convergence:
    Enabled: false
  Observers: []

Zones:
  - name: "bottom"
    geometry: { type: "Box", min: [0.0, 0.0, 0.0], max: [0.064, 0.001, 0.0] }
    boundary: "BounceBack"
    material: "hot_wall"
  - name: "top"
    geometry: { type: "Box", min: [0.0, 0.016, 0.0], max: [0.064, 0.017, 0.0] }
    boundary: "BounceBack"
    material: "cold_wall"
)YAML";
            const std::string placeholder = "@@DECOMPOSITION@@";
            const std::string decomposition =
                decomposed ? "  Decomposition:\n    Blocks: [2, 2, 1]\n" : "";
            yaml.replace(yaml.find(placeholder), placeholder.size(), decomposition);
            return yaml;
        }

        std::string moment_simulation_config(bool decomposed = false,
                                             const std::string &backend = "CpuSerial")
        {
            std::string yaml = simulation_config(decomposed);
            const std::string physics = "Physics:\n  Model: \"ThermalConvection\"\n";
            const std::string replacement =
                "Physics:\n  Model: \"ThermalConvection\"\n  Representation: \"Moment\"\n";
            yaml.replace(yaml.find(physics), physics.size(), replacement);
            if (backend != "CpuSerial")
            {
                const std::string backend_line = "  Backend: \"CpuSerial\"\n";
                yaml.replace(yaml.find(backend_line), backend_line.size(),
                             "  Backend: \"" + backend + "\"\n");
            }
            return yaml;
        }

        std::string moment_periodic_config(bool decomposed = false,
                                           const std::string &backend = "CpuSerial",
                                           bool moment = true)
        {
            std::string yaml = moment ? moment_simulation_config(decomposed, backend)
                                      : simulation_config(decomposed);
            const std::string domain = "Domain:\n  Resolution: 8\n";
            const std::string replacement = "Domain:\n  Resolution: 8\n  Periodic: [\"x\"]\n";
            const auto pos = yaml.find(domain);
            EXPECT_NE(pos, std::string::npos);
            if (pos != std::string::npos)
                yaml.replace(pos, domain.size(), replacement);
            return yaml;
        }

        void expect_moment_rejection_message(const std::string &message)
        {
            EXPECT_NE(message.find("Execution.Backend"), std::string::npos) << message;
            EXPECT_NE(message.find("CpuSerial"), std::string::npos) << message;
            EXPECT_NE(message.find("CpuOmp"), std::string::npos) << message;
        }

        std::string moment_rejection_message(cfg::View view, const std::string &name,
                                             const fs::path &output_dir)
        {
            std::string message;
            try
            {
                auto sim = Simulation::init(view, name, output_dir.string());
                (void)sim;
                ADD_FAILURE() << "ThermalConvection with the Moment representation was accepted";
            }
            catch (const ConfigValidationFailed &error)
            {
                message = error.what();
            }
            catch (const std::exception &error)
            {
                ADD_FAILURE() << "expected ConfigValidationFailed, got: " << error.what();
            }
            return message;
        }

        MaterialTable thermal_materials()
        {
            MaterialTable materials;
            materials.push_back(Material{"default"});
            Material hot;
            hot.name = "hot";
            hot.temperature = core::real_t(kHotTemperature);
            materials.push_back(hot);
            Material cold;
            cold.name = "cold";
            cold.temperature = core::real_t(kColdTemperature);
            materials.push_back(cold);
            return materials;
        }

        SimulationAssembly::BlockState make_block(const MaterialTable &materials, Index block_id,
                                                  Index nx, Index ny, Index nz, int halo_x,
                                                  int halo_y, Index offset_x, Index offset_y)
        {
            SimulationAssembly::BlockState block;
            block.nx = nx;
            block.ny = ny;
            block.nz = nz;
            block.per_x = false;
            block.per_y = false;
            block.per_z = false;
            block.distributed = true;
            block.info.block = domain::BlockDomain(block_id, nx, ny, nz, halo_x, halo_y, 0,
                                                   offset_x, offset_y, 0, 0, false, false, false);
            block.material_ids.assign(static_cast<std::size_t>(nx * ny * nz), 1);
            for (std::size_t i = 0; i < block.material_ids.size(); i += 2)
                block.material_ids[i] = 2;
            block.material_table = &materials;
            return block;
        }

        void initialize_model_block(ThermalConvectionModel<D2Q9, D2Q5> &model,
                                    SimulationAssembly::BlockState &block, const Config &spec)
        {
            auto blocks = pipeline::StateFactory::create(block, model.definition());
            model.initialize_fields(block, blocks, spec, {}, nullptr);
        }

        double coupling_g_beta(const ThermalConvectionModel<D2Q9, D2Q5> &model)
        {
            const std::vector<CouplingSpec> specs = model.coupling_specs();
            EXPECT_EQ(specs.size(), 1u);
            if (specs.empty())
                return 0.0;
            const auto *coupling = std::get_if<BoussinesqCoupling>(&specs.front());
            EXPECT_NE(coupling, nullptr);
            return coupling != nullptr ? coupling->g_beta : 0.0;
        }

        double block_max_speed(const SimulationAssembly::BlockState &block)
        {
            if (block.distributions.empty())
                return 0.0;
            const auto &fluid = block.distributions.front();
            if (!fluid.macro_view.has_value())
                return 0.0;
            double max_speed = 0.0;
            for (Index i = 0; i < fluid.macro_view->num_nodes(); ++i)
            {
                max_speed =
                    std::max(max_speed, std::abs(static_cast<double>(fluid.macro_view->ux(i))) +
                                            std::abs(static_cast<double>(fluid.macro_view->uy(i))));
            }
            return max_speed;
        }

        double block_moment_max_speed(SimulationAssembly::BlockState &block)
        {
            if (block.distributions.empty())
                return 0.0;
            auto &fluid = block.distributions.front();
            if (fluid.representation != RepresentationKind::Moment || fluid.d() != 2)
                return 0.0;
            auto &storage = fluid.moment_state<2>().storage();
            representation::moment::MomentView<2> view(storage.current(), storage.macro_params(),
                                                       storage.pi_params());
            double max_speed = 0.0;
            for (Index i = 0; i < storage.num_nodes(); ++i)
            {
                max_speed = std::max(max_speed, std::abs(static_cast<double>(view.u(i, 0))) +
                                                    std::abs(static_cast<double>(view.u(i, 1))));
            }
            return max_speed;
        }

        double temperature_at(const SimulationAssembly::BlockState &block, Index local_index)
        {
            return static_cast<double>(
                block.distributions[1].scalar_views.at("temperature")(local_index));
        }

        std::uint64_t double_bits(double value)
        {
            std::uint64_t bits = 0;
            std::memcpy(&bits, &value, sizeof(bits));
            return bits;
        }

        double expected_g_beta(const Config &spec)
        {
            const double global_height = static_cast<double>(spec.grid.Ny);
            const double tau_temperature = 0.5 + (kFluidTau - 0.5) / kPr;
            const double nu = D2Q9::cs_sq * (kFluidTau - 0.5);
            const double alpha = D2Q5::cs_sq * (tau_temperature - 0.5);
            const double delta_temperature = kHotTemperature - kColdTemperature;
            return kRa * nu * alpha /
                   (delta_temperature * global_height * global_height * global_height);
        }

        TEST(ThermalConvectionModelTest, GlobalHeightDrivesGBetaAcrossBlockSplits)
        {
            const ParsedYaml yaml("blocks", model_config(0.0));
            Config spec = Config::setup(yaml.view(), "thermal_blocks");
            ASSERT_EQ(spec.grid.Nx, 8u);
            ASSERT_EQ(spec.grid.Ny, 8u);

            ThermalConvectionModel<D2Q9, D2Q5> model;
            model.configure(yaml.view());

            const MaterialTable materials = thermal_materials();
            const double expected = expected_g_beta(spec);
            ASSERT_GT(expected, 0.0);

            SimulationAssembly::BlockState single = make_block(materials, 0, 8, 8, 1, 0, 0, 0, 0);
            initialize_model_block(model, single, spec);
            const double single_g_beta = coupling_g_beta(model);
            EXPECT_GT(single_g_beta, 0.0);
            EXPECT_NEAR(single_g_beta, expected, std::abs(expected) * 1e-12);

            // 2x2 块划分：每块内区 4x4，含一圈 halo 后局部尺寸为 6x6。
            for (Index row = 0; row < 2; ++row)
            {
                for (Index column = 0; column < 2; ++column)
                {
                    const Index block_id = row * 2 + column;
                    SimulationAssembly::BlockState block =
                        make_block(materials, block_id, 6, 6, 1, 1, 1, column * 4, row * 4);
                    initialize_model_block(model, block, spec);
                    const double block_g_beta = coupling_g_beta(model);
                    EXPECT_GT(block_g_beta, 0.0);
                    EXPECT_NEAR(block_g_beta, expected, std::abs(expected) * 1e-12)
                        << "block " << block_id;
                }
            }
        }

        TEST(ThermalConvectionModelTest, ExplicitPositiveGBetaAvailableBeforeInitialization)
        {
            const ParsedYaml yaml("explicit_configure", model_config(0.25));

            ThermalConvectionModel<D2Q9, D2Q5> model;
            model.configure(yaml.view());

            // 显式正值只依赖配置解析，耦合注册不能等初始化写回后才看到它。
            EXPECT_NEAR(coupling_g_beta(model), 0.25, 1e-15);
        }

        TEST(ThermalConvectionModelTest, ExplicitPositiveGBetaOverridesFormula)
        {
            const ParsedYaml yaml("explicit", model_config(0.25));
            Config spec = Config::setup(yaml.view(), "thermal_explicit");

            ThermalConvectionModel<D2Q9, D2Q5> model;
            model.configure(yaml.view());

            const MaterialTable materials = thermal_materials();
            SimulationAssembly::BlockState block = make_block(materials, 0, 6, 6, 1, 1, 1, 0, 0);
            initialize_model_block(model, block, spec);

            EXPECT_NEAR(coupling_g_beta(model), 0.25, 1e-15);
            EXPECT_NE(std::abs(coupling_g_beta(model) - expected_g_beta(spec)), 0.0);
        }

        TEST(ThermalConvectionModelTest, TemperaturePerturbationIsCoordinateHashAcrossBlocks)
        {
            const ParsedYaml yaml("perturbation", model_config(0.0));
            Config spec = Config::setup(yaml.view(), "thermal_perturbation");
            ThermalConvectionModel<D2Q9, D2Q5> model;
            model.configure(yaml.view());

            const MaterialTable materials = thermal_materials();
            constexpr double kHalfWidth = 0.05;
            constexpr Index kResolution = 8;
            constexpr Index kInner = 4;

            SimulationAssembly::BlockState single =
                make_block(materials, 0, kResolution, kResolution, 1, 0, 0, 0, 0);
            // 全部节点使用同一温度材质，使跨分解比较只受扰动取值影响。
            single.material_ids.assign(single.material_ids.size(), 1);
            initialize_model_block(model, single, spec);

            std::vector<double> single_values;
            single_values.reserve(static_cast<std::size_t>(single.num_nodes()));
            double min_temperature = 0.0;
            double max_temperature = 0.0;
            for (Index i = 0; i < single.num_nodes(); ++i)
            {
                const double value = temperature_at(single, i);
                single_values.push_back(value);
                if (i == 0)
                {
                    min_temperature = value;
                    max_temperature = value;
                }
                min_temperature = std::min(min_temperature, value);
                max_temperature = std::max(max_temperature, value);
                EXPECT_GE(value, kHotTemperature - kHalfWidth);
                EXPECT_LE(value, kHotTemperature + kHalfWidth);
            }
            EXPECT_GT(max_temperature - min_temperature, 0.0);

            for (Index row = 0; row < 2; ++row)
            {
                for (Index column = 0; column < 2; ++column)
                {
                    const Index block_id = row * 2 + column;
                    SimulationAssembly::BlockState block =
                        make_block(materials, block_id, kInner + 2, kInner + 2, 1, 1, 1,
                                   column * kInner, row * kInner);
                    block.material_ids.assign(block.material_ids.size(), 1);
                    initialize_model_block(model, block, spec);

                    for (Index iy = 0; iy < kInner; ++iy)
                    {
                        for (Index ix = 0; ix < kInner; ++ix)
                        {
                            const Index global_x = column * kInner + ix;
                            const Index global_y = row * kInner + iy;
                            const Index single_index = global_y * kResolution + global_x;
                            const Index local_index = (iy + 1) * (kInner + 2) + (ix + 1);
                            EXPECT_EQ(double_bits(temperature_at(block, local_index)),
                                      double_bits(single_values[single_index]))
                                << "block " << block_id << " global (" << global_x << ", "
                                << global_y << ")";
                        }
                    }
                }
            }
        }

        TEST(ThermalConvectionSimulationTest, BuoyancyIsActiveWithDefaultGBeta)
        {
            const ParsedYaml yaml("buoyancy", simulation_config());
            const fs::path output_dir =
                fs::temp_directory_path() /
                ("opencal_thermal_out_" + std::to_string(OPENCAL_THERMAL_TEST_GETPID()) + "_" +
                 std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
            fs::remove_all(output_dir);

            auto sim = Simulation::init(yaml.view(), "thermal_buoyancy", output_dir.string());
            ASSERT_EQ(sim.run_to(5), RunStatus::Completed);
            ASSERT_FALSE(sim.assembly().blocks.empty());

            double max_speed = 0.0;
            for (const auto &block : sim.assembly().blocks)
            {
                ASSERT_FALSE(block.distributions.empty());
                ASSERT_TRUE(block.distributions.front().macro_view.has_value());
                max_speed = std::max(max_speed, block_max_speed(block));
            }
            EXPECT_GT(max_speed, 0.0);

            std::error_code error;
            fs::remove_all(output_dir, error);
        }

        TEST(ThermalConvectionSimulationTest, MomentConfigRunsAndTemperatureEvolves)
        {
            const ParsedYaml yaml("moment_runs", moment_simulation_config());
            const fs::path output_dir =
                fs::temp_directory_path() /
                ("opencal_thermal_moment_out_" + std::to_string(OPENCAL_THERMAL_TEST_GETPID()) +
                 "_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
            fs::remove_all(output_dir);

            auto sim = Simulation::init(yaml.view(), "thermal_moment_runs", output_dir.string());
            ASSERT_FALSE(sim.assembly().blocks.empty());
            auto &block = sim.assembly().blocks.front();
            ASSERT_EQ(block.distributions.size(), 2u);
            ASSERT_EQ(block.distributions[0].representation, RepresentationKind::Moment);
            ASSERT_EQ(block.distributions[1].representation, RepresentationKind::Pdf);

            std::vector<double> initial_temperature;
            initial_temperature.reserve(static_cast<std::size_t>(block.num_nodes()));
            for (Index i = 0; i < block.num_nodes(); ++i)
                initial_temperature.push_back(temperature_at(block, i));

            ASSERT_EQ(sim.run_to(5), RunStatus::Completed);
            EXPECT_GT(block_moment_max_speed(block), 0.0);

            double max_temperature_change = 0.0;
            for (Index i = 0; i < block.num_nodes(); ++i)
            {
                max_temperature_change =
                    std::max(max_temperature_change,
                             std::abs(temperature_at(block, i) -
                                      initial_temperature[static_cast<std::size_t>(i)]));
            }
            EXPECT_GT(max_temperature_change, 0.0);

            std::error_code error;
            fs::remove_all(output_dir, error);
        }

        TEST(ThermalConvectionSimulationTest, MomentMatchesPdfOnPeriodicDomain)
        {
            const ParsedYaml pdf_yaml2("pdf_compare2",
                                       moment_periodic_config(false, "CpuSerial", false));
            const ParsedYaml moment_yaml("moment_compare",
                                         moment_periodic_config(true, "CpuSerial", true));
            const fs::path pdf_dir =
                fs::temp_directory_path() /
                ("opencal_thermal_pdf_compare_" + std::to_string(OPENCAL_THERMAL_TEST_GETPID()) +
                 "_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
            const fs::path moment_dir = pdf_dir.string() + "_moment";
            fs::remove_all(pdf_dir);
            fs::remove_all(moment_dir);

            auto pdf_sim =
                Simulation::init(pdf_yaml2.view(), "thermal_pdf_compare", pdf_dir.string());
            auto moment_sim =
                Simulation::init(moment_yaml.view(), "thermal_moment_compare", moment_dir.string());
            ASSERT_EQ(pdf_sim.run_to(5), RunStatus::Completed);
            ASSERT_EQ(moment_sim.run_to(5), RunStatus::Completed);
            ASSERT_EQ(pdf_sim.assembly().blocks.size(), moment_sim.assembly().blocks.size());
            auto &pdf_block = pdf_sim.assembly().blocks.front();
            auto &moment_block = moment_sim.assembly().blocks.front();
            ASSERT_EQ(pdf_block.num_nodes(), moment_block.num_nodes());
            ASSERT_TRUE(pdf_block.distributions.front().macro_view.has_value());
            auto &pdf_macro = *pdf_block.distributions.front().macro_view;
            auto &moment_storage = moment_block.distributions.front().moment_state<2>().storage();
            representation::moment::MomentView<2> moment_view(moment_storage.current(),
                                                              moment_storage.macro_params(),
                                                              moment_storage.pi_params());

            double max_rho_diff = 0.0;
            double max_velocity_diff = 0.0;
            double max_temperature_diff = 0.0;
            for (Index i = 0; i < pdf_block.num_nodes(); ++i)
            {
                if (pdf_block.flag_field->get_flag(i) != NodeFlag::FLUID)
                    continue;
                max_rho_diff =
                    std::max(max_rho_diff, std::abs(static_cast<double>(pdf_macro.rho(i)) -
                                                    static_cast<double>(moment_view.rho(i))));
                max_velocity_diff =
                    std::max(max_velocity_diff,
                             std::max(std::abs(static_cast<double>(pdf_macro.ux(i)) -
                                               static_cast<double>(moment_view.u(i, 0))),
                                      std::abs(static_cast<double>(pdf_macro.uy(i)) -
                                               static_cast<double>(moment_view.u(i, 1)))));
                max_temperature_diff =
                    std::max(max_temperature_diff, std::abs(temperature_at(pdf_block, i) -
                                                            temperature_at(moment_block, i)));
            }
            // 以单位格点速度（算例来流 0.05，浮力扰动同量级）为尺度，5e-4 对应
            // 0.05% 的相对上限：只用于捕捉两套离散路径的分叉，不放宽到掩盖量级错误。
            constexpr double kParityRelativeTolerance = 5e-4;
            constexpr double kReferenceScale = 1.0;
            EXPECT_LT(max_rho_diff, kParityRelativeTolerance * kReferenceScale);
            EXPECT_LT(max_velocity_diff, kParityRelativeTolerance * kReferenceScale);
            EXPECT_LT(max_temperature_diff, kParityRelativeTolerance * kReferenceScale);

            std::error_code error;
            fs::remove_all(pdf_dir, error);
            fs::remove_all(moment_dir, error);
        }

        TEST(ThermalConvectionSimulationTest, MomentCudaConfigIsRejectedOnHostScalarPath)
        {
            const ParsedYaml yaml("moment_cuda_rejected", moment_simulation_config(false, "Cuda"));
            const fs::path output_dir =
                fs::temp_directory_path() /
                ("opencal_thermal_moment_cuda_out_" +
                 std::to_string(OPENCAL_THERMAL_TEST_GETPID()) + "_" +
                 std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
            fs::remove_all(output_dir);

            const std::string message =
                moment_rejection_message(yaml.view(), "thermal_moment_cuda_rejected", output_dir);
            expect_moment_rejection_message(message);

            std::error_code error;
            fs::remove_all(output_dir, error);
        }

#ifdef OPENCAL_ENABLE_MPI

        const communication::MpiGuard &ensure_mpi()
        {
            static communication::MpiEnvironment environment;
            return communication::MpiGuard::instance();
        }

        TEST(MpiRealFour, ThermalConvectionBuoyancyActiveAcrossBlocks)
        {
            const communication::MpiGuard &mpi = ensure_mpi();
            if (!mpi.enabled() || mpi.size() != 4)
                GTEST_SKIP() << "run this case through mpiexec -n 4";

            const ParsedYaml yaml("mpi_buoyancy", simulation_config(true));
            const fs::path output_dir =
                fs::temp_directory_path() /
                ("opencal_thermal_mpi_out_" + std::to_string(OPENCAL_THERMAL_TEST_GETPID()) + "_" +
                 std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
            fs::remove_all(output_dir);

            auto sim = Simulation::init(yaml.view(), "thermal_mpi_buoyancy", output_dir.string());
            ASSERT_EQ(sim.run_to(5), RunStatus::Completed);
            ASSERT_FALSE(sim.assembly().blocks.empty());

            for (const auto &block : sim.assembly().blocks)
            {
                ASSERT_FALSE(block.distributions.empty());
                ASSERT_TRUE(block.distributions.front().macro_view.has_value());
                EXPECT_GT(block_max_speed(block), 0.0) << "block " << block.block_id();
            }

            std::error_code error;
            fs::remove_all(output_dir, error);
        }

        TEST(MpiRealFour, ThermalConvectionMomentBuoyancyActiveAcrossBlocks)
        {
            const communication::MpiGuard &mpi = ensure_mpi();
            if (!mpi.enabled() || mpi.size() != 4)
                GTEST_SKIP() << "run this case through mpiexec -n 4";

            const ParsedYaml yaml("mpi_moment_buoyancy", moment_periodic_config(true));
            const fs::path output_dir =
                fs::temp_directory_path() /
                ("opencal_thermal_mpi_moment_out_" + std::to_string(OPENCAL_THERMAL_TEST_GETPID()) +
                 "_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
            fs::remove_all(output_dir);

            auto sim =
                Simulation::init(yaml.view(), "thermal_mpi_moment_buoyancy", output_dir.string());
            ASSERT_FALSE(sim.assembly().blocks.empty());
            std::vector<double> initial_temperature;
            for (auto &block : sim.assembly().blocks)
            {
                ASSERT_EQ(block.distributions.size(), 2u);
                ASSERT_EQ(block.distributions[0].representation, RepresentationKind::Moment);
                ASSERT_EQ(block.distributions[1].representation, RepresentationKind::Pdf);
                for (Index i = 0; i < block.num_nodes(); ++i)
                    initial_temperature.push_back(temperature_at(block, i));
            }
            ASSERT_EQ(sim.run_to(5), RunStatus::Completed);
            std::size_t offset = 0;
            double max_temperature_change = 0.0;
            for (auto &block : sim.assembly().blocks)
            {
                EXPECT_GT(block_moment_max_speed(block), 0.0) << "block " << block.block_id();
                for (Index i = 0; i < block.num_nodes(); ++i)
                {
                    max_temperature_change = std::max(
                        max_temperature_change,
                        std::abs(temperature_at(block, i) -
                                 initial_temperature[offset + static_cast<std::size_t>(i)]));
                }
                offset += static_cast<std::size_t>(block.num_nodes());
            }
            EXPECT_GT(max_temperature_change, 0.0);

            std::error_code error;
            fs::remove_all(output_dir, error);
        }

#endif // OPENCAL_ENABLE_MPI

    } // namespace
} // namespace opencal
