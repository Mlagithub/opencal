#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/dynamics/collision/moment/common.hpp>
#include <OpenCAL/dynamics/collision/pdf/bgk_collision.hpp>
#include <OpenCAL/dynamics/composed_collision.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <OpenCAL/dynamics/material_property.hpp>
#include <OpenCAL/dynamics/pdf_collision_operator.hpp>
#include <OpenCAL/pipeline/material_spec.hpp>
#include <OpenCAL/pipeline/simulation.hpp>
#include <OpenCAL/representation/moment/storage.hpp>
#include <OpenCAL/representation/moment/view.hpp>
#include <OpenCAL/representation/pdf/view.hpp>

#include <paramweave/parameter.h>

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#ifdef _WIN32
#include <process.h>
#define OPENCAL_MATERIAL_TEST_GETPID _getpid
#else
#include <unistd.h>
#define OPENCAL_MATERIAL_TEST_GETPID getpid
#endif

namespace opencal
{
    namespace
    {

        using Lattice = core::lattice::D2Q9;
        using Real = core::real_t;
        using PdfView = opencal::representation::pdf::PdfView<Lattice>;
        using MacroView = opencal::representation::pdf::MacroView;
        using PdfContext = dynamics::PdfCollisionContext<Lattice>;
        using PdfCollision = dynamics::ComposedCollision<Lattice, dynamics::BgkCollision<Lattice>>;
        using PdfOperator = dynamics::PdfCollisionOperator<Lattice, PdfCollision>;

        dynamics::CarreauParameters carreau_parameters(Real zero_shear, Real infinite_shear,
                                                       Real relaxation_time, Real exponent)
        {
            dynamics::CarreauParameters parameters;
            parameters.zero_shear_viscosity = zero_shear;
            parameters.infinite_shear_viscosity = infinite_shear;
            parameters.relaxation_time = relaxation_time;
            parameters.exponent = exponent;
            return parameters;
        }

        dynamics::MaterialPropertyTable constant_table(Real viscosity)
        {
            dynamics::MaterialPropertyTable table;
            table.resize(1);
            table.set_viscosity(0,
                                dynamics::ResolvedMaterialProperty::constant_viscosity(viscosity));
            table.finalize();
            return table;
        }

        dynamics::MaterialPropertyTable carreau_table(const dynamics::CarreauParameters &parameters)
        {
            dynamics::MaterialPropertyTable table;
            table.resize(1);
            dynamics::CarreauViscosityProperty property(parameters);
            table.set_viscosity(0, property.resolve());
            table.finalize();
            return table;
        }

        std::uint64_t double_bits(Real value)
        {
            std::uint64_t bits = 0;
            static_assert(sizeof(bits) == sizeof(value));
            std::memcpy(&bits, &value, sizeof(bits));
            return bits;
        }

        void seed_pdf(PdfView &pdf, const std::vector<Real> &perturbation, Real rho, Real ux,
                      Real uy)
        {
            core::Vector<Real, Lattice::D> velocity{};
            velocity[0] = ux;
            velocity[1] = uy;
            const core::Index n = pdf.num_nodes();
            for (core::Index idx = 0; idx < n; ++idx)
            {
                for (int direction = 0; direction < Lattice::Q; ++direction)
                {
                    const Real equilibrium =
                        dynamics::compute_feq<Lattice>(direction, rho, velocity);
                    const Real delta =
                        perturbation.empty()
                            ? Real(0)
                            : perturbation[static_cast<std::size_t>(idx * Lattice::Q + direction)];
                    pdf.write(idx, direction, 0) = equilibrium + delta;
                    pdf.write(idx, direction, 1) = equilibrium + delta;
                }
            }
        }

        std::vector<Real> make_perturbation(core::Index node_count)
        {
            std::vector<Real> perturbation(static_cast<std::size_t>(node_count) * Lattice::Q);
            for (std::size_t i = 0; i < perturbation.size(); ++i)
            {
                const int offset = static_cast<int>(i % 7) - 3;
                perturbation[i] = Real(1e-4) * static_cast<Real>(offset);
            }
            return perturbation;
        }

        std::string material_config(bool with_model)
        {
            std::string yaml = R"YAML(
Materials:
  fluid:
    viscosity: 0.02
    viscosity_model:
      type: "Carreau"
      mu0: 0.02
      mu_inf: 0.002
      lambda: 1.0
      exponent: 0.5

Domain:
  Resolution: 4

Physics:
  Model: "IsothermalFlow"
  Representation: "Pdf"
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
  Observers: []

Zones:
  - name: "box"
    geometry: { type: "Box", min: [0.0, 0.0, 0.0], max: [1.0, 1.0, 0.0] }
    material: "fluid"
)YAML";
            if (!with_model)
            {
                const std::string block = R"YAML(
    viscosity_model:
      type: "Carreau"
      mu0: 0.02
      mu_inf: 0.002
      lambda: 1.0
      exponent: 0.5
)YAML";
                const std::size_t position = yaml.find(block);
                if (position != std::string::npos)
                    yaml.erase(position, block.size());
            }
            return yaml;
        }

        struct SimulationInitOutcome
        {
            bool ok = false;
            std::string error;
            bool has_dynamic_viscosity = false;
            bool has_override = false;
        };

        SimulationInitOutcome run_simulation_init(const std::string &yaml, const std::string &tag)
        {
            const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
            const auto dir =
                std::filesystem::temp_directory_path() /
                ("opencal_material_" + tag + "_" + std::to_string(OPENCAL_MATERIAL_TEST_GETPID()) +
                 "_" + std::to_string(stamp));
            std::filesystem::remove_all(dir);
            std::filesystem::create_directories(dir);
            const auto config_path = dir / "case.yaml";
            {
                std::ofstream out(config_path, std::ios::binary | std::ios::trunc);
                out << yaml;
            }

            SimulationInitOutcome outcome;
            try
            {
                paramweave::Parameter params;
                params.load(config_path.string());
                auto sim =
                    Simulation::init(params.view(), "material_" + tag, (dir / "out").string());
                outcome.has_override = sim.assembly().material_properties.has_viscosity_override();
                outcome.has_dynamic_viscosity =
                    sim.assembly().material_properties.has_dynamic_viscosity();
                outcome.ok = true;
            }
            catch (const std::exception &error)
            {
                outcome.error = error.what();
            }

            std::error_code error;
            std::filesystem::remove_all(dir, error);
            return outcome;
        }

        TEST(MaterialProperty, CarreauZeroShearMatchesConstant)
        {
            const dynamics::CarreauParameters parameters =
                carreau_parameters(Real(0.02), Real(0.002), Real(2.0), Real(0.5));
            dynamics::CarreauViscosityProperty property(parameters);

            dynamics::MaterialLocalState state;
            EXPECT_EQ(property.evaluate(state), Real(0.02));
            EXPECT_EQ(dynamics::evaluate_material_property(property.resolve(), state), Real(0.02));

            state.velocity_gradient(0, 1) = Real(0.5);
            state.velocity_gradient(1, 0) = Real(0.5);
            const Real shear_rate =
                dynamics::shear_rate_from_velocity_gradient(state.velocity_gradient);
            EXPECT_NEAR(shear_rate, 1.0, 1e-15);

            const Real expected = Real(0.002) + (Real(0.02) - Real(0.002)) *
                                                    std::pow(Real(1) + (Real(2.0) * shear_rate) *
                                                                           (Real(2.0) * shear_rate),
                                                             (Real(0.5) - Real(1)) / Real(2));
            const Real value = property.evaluate(state);
            EXPECT_NEAR(value, expected, 1e-15);
            EXPECT_GT(value, Real(0.002));
            EXPECT_LT(value, Real(0.02));

            state.velocity_gradient = core::Tensor2<3, Real>{};
            state.velocity_gradient(0, 1) = Real(1e12);
            state.velocity_gradient(1, 0) = Real(1e12);
            EXPECT_NEAR(property.evaluate(state), Real(0.002), 1e-6);

            dynamics::CarreauViscosityProperty zero_relaxation(
                carreau_parameters(Real(0.02), Real(0.002), Real(0), Real(0.5)));
            state.velocity_gradient = core::Tensor2<3, Real>{};
            state.velocity_gradient(0, 1) = Real(10);
            state.velocity_gradient(1, 0) = Real(10);
            EXPECT_EQ(zero_relaxation.evaluate(state), Real(0.02));
        }

        TEST(MaterialProperty, TableResolvesByMaterialIdAndKeepsConstants)
        {
            MaterialTable materials;
            materials.push_back(Material{"default"});

            Material constant_material;
            constant_material.name = "constant";
            constant_material.viscosity = Real(0.03);
            materials.push_back(constant_material);

            Material carreau_material;
            carreau_material.name = "carreau";
            carreau_material.viscosity_property =
                std::make_shared<dynamics::CarreauViscosityProperty>(
                    carreau_parameters(Real(0.02), Real(0.002), Real(1.0), Real(0.5)));
            materials.push_back(carreau_material);

            const dynamics::MaterialPropertyTable table = build_material_property_table(materials);
            EXPECT_TRUE(table.has_viscosity_override());
            EXPECT_TRUE(table.has_dynamic_viscosity());

            EXPECT_EQ(table.viscosity(1).model, dynamics::MaterialPropertyModel::Constant);
            EXPECT_EQ(table.viscosity(1).constant, Real(0.03));
            EXPECT_EQ(table.viscosity(2).model, dynamics::MaterialPropertyModel::Carreau);
            EXPECT_EQ(table.viscosity(-1).model, dynamics::MaterialPropertyModel::None);
            EXPECT_EQ(table.viscosity(99).model, dynamics::MaterialPropertyModel::None);

            EXPECT_TRUE(materials[1].viscosity.has_value());
            EXPECT_FALSE(materials[2].viscosity.has_value());

            const std::vector<std::int16_t> uniform_ids{1, 1, 1};
            Real uniform_viscosity = 0;
            EXPECT_TRUE(table.uniform_constant_for(
                core::span<const std::int16_t>(uniform_ids.data(), uniform_ids.size()),
                uniform_viscosity));
            EXPECT_EQ(uniform_viscosity, Real(0.03));

            const std::vector<std::int16_t> mixed_ids{1, 2};
            EXPECT_FALSE(table.uniform_constant_for(
                core::span<const std::int16_t>(mixed_ids.data(), mixed_ids.size()),
                uniform_viscosity));
        }

        TEST(MaterialProperty, PdfCollisionCarreauLimitMatchesConstantBitwise)
        {
            constexpr core::Index nx = 3;
            constexpr core::Index ny = 3;
            const core::Index node_count = nx * ny;
            const Real zero_shear = Real(0.02);

            const dynamics::MaterialPropertyTable constant_properties = constant_table(zero_shear);
            const dynamics::MaterialPropertyTable carreau_properties =
                carreau_table(carreau_parameters(zero_shear, Real(0.002), Real(2.0), Real(0.5)));
            const std::vector<std::int16_t> material_ids(node_count, 0);

            domain::FieldStorage pdf_storage_constant(node_count, Lattice::Q);
            domain::FieldStorage macro_storage_constant(node_count, 4);
            domain::FieldStorage pdf_storage_carreau(node_count, Lattice::Q);
            domain::FieldStorage macro_storage_carreau(node_count, 4);
            PdfView pdf_constant(pdf_storage_constant, nx, ny, 1, true, true, false);
            MacroView macro_constant(macro_storage_constant, nx, ny, 1, true, true, false);
            PdfView pdf_carreau(pdf_storage_carreau, nx, ny, 1, true, true, false);
            MacroView macro_carreau(macro_storage_carreau, nx, ny, 1, true, true, false);

            seed_pdf(pdf_constant, {}, Real(1.0), Real(0), Real(0));
            seed_pdf(pdf_carreau, {}, Real(1.0), Real(0), Real(0));

            auto run = [&](PdfView &pdf, MacroView &macro,
                           const dynamics::MaterialPropertyTable &properties)
            {
                PdfOperator op(macro, PdfCollision(Real(1.5)));
                PdfContext context;
                context.parity = 0;
                context.backend = BackendKind::CpuSerial;
                context.material_properties = &properties;
                context.material_ids = material_ids.data();
                std::vector<core::Index> all_nodes(node_count);
                for (core::Index i = 0; i < node_count; ++i)
                    all_nodes[i] = i;
                op.relax(pdf, core::span<const core::Index>(all_nodes.data(), all_nodes.size()),
                         context);
            };

            run(pdf_constant, macro_constant, constant_properties);
            run(pdf_carreau, macro_carreau, carreau_properties);

            const std::size_t pdf_bytes =
                static_cast<std::size_t>(node_count) * Lattice::Q * sizeof(Real);
            EXPECT_EQ(
                std::memcmp(pdf_storage_constant.data(), pdf_storage_carreau.data(), pdf_bytes), 0);
            const std::size_t macro_bytes = static_cast<std::size_t>(node_count) * 4 * sizeof(Real);
            EXPECT_EQ(std::memcmp(macro_storage_constant.data(), macro_storage_carreau.data(),
                                  macro_bytes),
                      0);
        }

        TEST(MaterialProperty, PdfCollisionCarreauEvaluatesNonzeroShear)
        {
            constexpr core::Index nx = 2;
            constexpr core::Index ny = 2;
            const core::Index node_count = nx * ny;
            const std::vector<Real> perturbation = make_perturbation(node_count);
            const std::vector<std::int16_t> material_ids(node_count, 0);

            const dynamics::MaterialPropertyTable constant_properties = constant_table(Real(0.02));
            const dynamics::MaterialPropertyTable carreau_properties =
                carreau_table(carreau_parameters(Real(0.02), Real(0.002), Real(5.0), Real(0.5)));

            domain::FieldStorage pdf_storage_constant(node_count, Lattice::Q);
            domain::FieldStorage macro_storage_constant(node_count, 4);
            domain::FieldStorage pdf_storage_carreau(node_count, Lattice::Q);
            domain::FieldStorage macro_storage_carreau(node_count, 4);
            PdfView pdf_constant(pdf_storage_constant, nx, ny, 1, true, true, false);
            MacroView macro_constant(macro_storage_constant, nx, ny, 1, true, true, false);
            PdfView pdf_carreau(pdf_storage_carreau, nx, ny, 1, true, true, false);
            MacroView macro_carreau(macro_storage_carreau, nx, ny, 1, true, true, false);

            seed_pdf(pdf_constant, perturbation, Real(1.0), Real(0.02), Real(0.0));
            seed_pdf(pdf_carreau, perturbation, Real(1.0), Real(0.02), Real(0.0));

            std::vector<core::Index> all_nodes(node_count);
            for (core::Index i = 0; i < node_count; ++i)
                all_nodes[i] = i;
            const core::span<const core::Index> nodes(all_nodes.data(), all_nodes.size());

            auto run = [&](PdfView &pdf, MacroView &macro,
                           const dynamics::MaterialPropertyTable &properties)
            {
                PdfOperator op(macro, PdfCollision(Real(1.5)));
                PdfContext context;
                context.parity = 0;
                context.backend = BackendKind::CpuSerial;
                context.material_properties = &properties;
                context.material_ids = material_ids.data();
                op.relax(pdf, nodes, context);
            };
            run(pdf_constant, macro_constant, constant_properties);
            run(pdf_carreau, macro_carreau, carreau_properties);

            const std::size_t pdf_bytes =
                static_cast<std::size_t>(node_count) * Lattice::Q * sizeof(Real);
            EXPECT_NE(
                std::memcmp(pdf_storage_constant.data(), pdf_storage_carreau.data(), pdf_bytes), 0);
        }

        TEST(MaterialProperty, MomentRelaxationCarreauLimitMatchesConstant)
        {
            using MomentStorage = opencal::representation::moment::MomentStorage<2, Real, Real>;
            using MomentView = opencal::representation::moment::MomentView<2, Real, Real>;
            using Layout = opencal::representation::moment::MomentLayout<2>;

            constexpr core::Index node_count = 4;
            const std::vector<std::int16_t> material_ids(node_count, 0);
            MomentStorage storage(node_count);
            MomentView view(storage.current());
            for (core::Index node = 0; node < node_count; ++node)
            {
                view.set_rho(node, Real(1.0));
                for (int component = 0; component < 2; ++component)
                    view.set_u(node, component, Real(0));
                for (int entry = 0; entry < Layout::n_pi; ++entry)
                    view.set_pi(node, entry, Real(0));
            }
            const std::vector<std::uint8_t> solid(node_count, 0);
            const core::span<const std::uint8_t> solid_span(solid.data(), solid.size());

            const dynamics::MaterialPropertyTable constant_properties = constant_table(Real(0.02));
            const dynamics::MaterialPropertyTable carreau_properties =
                carreau_table(carreau_parameters(Real(0.02), Real(0.002), Real(2.0), Real(0.5)));
            dynamics::relaxation::NoSgs sgs;

            std::vector<Real> omega_constant(node_count, Real(0));
            std::vector<Real> omega_carreau(node_count, Real(0));
            std::vector<Real> omega_base(node_count, Real(0));
            dynamics::moment::detail::fill_relaxation_rates<false, Lattice>(
                view, solid_span, Real(1.5), sgs, omega_base.data(), BackendKind::CpuSerial);
            dynamics::moment::detail::fill_relaxation_rates<false, Lattice>(
                view, solid_span, Real(1.5), sgs, omega_constant.data(), BackendKind::CpuSerial,
                &constant_properties, material_ids.data());
            dynamics::moment::detail::fill_relaxation_rates<false, Lattice>(
                view, solid_span, Real(1.5), sgs, omega_carreau.data(), BackendKind::CpuSerial,
                &carreau_properties, material_ids.data());

            const Real expected_omega = dynamics::omega_from_viscosity(Real(0.02));
            for (core::Index node = 0; node < node_count; ++node)
            {
                EXPECT_EQ(omega_base[node], Real(1.5));
                EXPECT_EQ(double_bits(omega_constant[node]), double_bits(expected_omega));
                EXPECT_EQ(double_bits(omega_carreau[node]), double_bits(expected_omega));
                EXPECT_EQ(double_bits(omega_constant[node]), double_bits(omega_carreau[node]));
            }
        }

        TEST(MaterialProperty, YamlCarreauBlockIsOptionalAndResolved)
        {
            if (communication::MpiGuard::instance().enabled())
                GTEST_SKIP() << "the configuration cases run a single-rank simulation";

            const SimulationInitOutcome with_model =
                run_simulation_init(material_config(true), "with_model");
            EXPECT_TRUE(with_model.ok) << with_model.error;
            EXPECT_TRUE(with_model.has_override);
            EXPECT_TRUE(with_model.has_dynamic_viscosity);

            const SimulationInitOutcome without_model =
                run_simulation_init(material_config(false), "without_model");
            EXPECT_TRUE(without_model.ok) << without_model.error;
            EXPECT_TRUE(without_model.has_override);
            EXPECT_FALSE(without_model.has_dynamic_viscosity);
        }

    } // namespace
} // namespace opencal
