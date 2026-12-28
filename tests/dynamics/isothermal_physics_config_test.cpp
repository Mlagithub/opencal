// ============================================================================
//  isothermal_physics_config_test.cpp â€” the model exposes the Physics subtree
// ============================================================================
//
//  The collision policy reads body force and LES constants from the view the
//  model returns during cold-path configuration.  These tests pin down that
//  the view is the Physics subtree itself (not an empty or root view), and
//  that a PDF collision operator consumes it.

#include <OpenCAL/core/config_utils.hpp>
#include <OpenCAL/dynamics/pdf_collision_config.hpp>
#include <OpenCAL/dynamics/registered_models.hpp>
#include <OpenCAL/physics/isothermal_flow.hpp>

#include <configweave/configweave.h>
#include <paramweave/parameter.h>

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace
{
    /// Round-off budget of the build's compute precision.  The values on this
    /// path travel through core::real_t, so an exact comparison only holds in
    /// a double-precision build.
    constexpr double kRealTol = std::is_same_v<opencal::core::real_t, float> ? 1e-6 : 1e-12;

    template <class A, class B> void expect_close(A a, B b)
    {
        EXPECT_NEAR(a, b, kRealTol);
    }
} // namespace

namespace opencal
{
    namespace
    {

        namespace fs = std::filesystem;

        /// A temporary YAML file that keeps the parsed view alive for one test.
        class ParamsFile
        {
          public:
            ParamsFile(std::string name, const std::string &yaml)
                : path_(fs::temp_directory_path() / ("opencal_s0_" + name + ".yaml"))
            {
                std::ofstream out(path_);
                out << yaml;
            }

            ~ParamsFile()
            {
                std::error_code ec;
                fs::remove(path_, ec);
            }

            cfg::View view()
            {
                // Parse without the schema validators: the snippet only carries the
                // Physics keys the model reads, not a complete simulation config.
                cfg::ConfigWeave weave;
                weave.from_file(path_.string());
                auto result = weave.run();
                if (!result.root)
                    throw std::runtime_error("test config produced no root");
                params_ = std::make_unique<paramweave::Parameter>(result.root);
                return params_->view();
            }

          private:
            fs::path path_;
            std::unique_ptr<paramweave::Parameter> params_;
        };

        const char *kPhysicsYaml = R"(
Physics:
  Re: 100.0
  LatticeVelocity: 0.05
  BodyForce: [1.0e-6, 2.0e-6, 0.0]
  SmagorinskyCs: 0.17
  WaleCw: 0.37
)";

        TEST(IsothermalPhysicsConfig, ExposesThePhysicsSubtree)
        {
            ParamsFile file("physics_subtree", kPhysicsYaml);

            IsothermalFlowModel<core::lattice::D2Q9> model;
            model.configure(file.view());

            const cfg::View physics = model.physics_config();
            EXPECT_TRUE(physics.value_type().has_value());
            EXPECT_EQ(physics.path(), (std::vector<std::string>{"Physics"}));
            EXPECT_FALSE(physics.subobj("Physics"));

            expect_close(core::get_val_or<double>(physics, "Re", -1.0), 100.0);
            expect_close(core::get_val_or<double>(physics, "SmagorinskyCs", -1.0), 0.17);
            expect_close(core::get_val_or<double>(physics, "WaleCw", -1.0), 0.37);

            const auto force = core::get_vec_or<core::real_t, 3>(physics, "BodyForce",
                                                                 core::Vector<core::real_t, 3>{});
            expect_close(static_cast<double>(force[0]), 1.0e-6);
            expect_close(static_cast<double>(force[1]), 2.0e-6);
            expect_close(static_cast<double>(force[2]), 0.0);
        }

        TEST(IsothermalPhysicsConfig, CollisionOperatorReadsBodyForceFromTheView)
        {
            ParamsFile file("collision_config", kPhysicsYaml);

            IsothermalFlowModel<core::lattice::D2Q9> model;
            model.configure(file.view());

            core::real_t rho = 1;
            core::real_t ux = 0;
            core::real_t uy = 0;
            core::real_t uz = 0;
            representation::pdf::MacroView macro(&rho, &ux, &uy, &uz, 1);

            auto op = dynamics::pdf_collision_registry<core::lattice::D2Q9>().create(
                std::string("BGK"), macro, core::real_t(1.0));
            auto *configurable = dynamic_cast<dynamics::IPdfCollisionConfig *>(op.get());
            EXPECT_NE(configurable, nullptr);
            if (configurable == nullptr)
                return;

            configurable->configure(model.physics_config());

            const auto force = configurable->body_force();
            expect_close(static_cast<double>(force[0]), 1.0e-6);
            expect_close(static_cast<double>(force[1]), 2.0e-6);
            expect_close(static_cast<double>(force[2]), 0.0);
        }

        TEST(IsothermalPhysicsConfig, SgsConstantsReachTheComposedCollision)
        {
            ParamsFile file("sgs_config", kPhysicsYaml);

            IsothermalFlowModel<core::lattice::D2Q9> model;
            model.configure(file.view());

            using Lattice = core::lattice::D2Q9;
            using Base = dynamics::BgkSource<Lattice>;
            using SmagorinskyOp = dynamics::AddSGS<Base, dynamics::SmagorinskySgs, Lattice>;
            using WaleOp = dynamics::AddSGS<Base, dynamics::WaleSgs, Lattice>;

            dynamics::ComposedCollision<Lattice, SmagorinskyOp> smagorinsky(1.0);
            smagorinsky.configure(model.physics_config());
            expect_close(static_cast<double>(smagorinsky.collision().sgs_model.Cs()), 0.17);

            dynamics::ComposedCollision<Lattice, WaleOp> wale(1.0);
            wale.configure(model.physics_config());
            expect_close(static_cast<double>(wale.collision().sgs_model.Cw()), 0.37);
        }

        TEST(IsothermalPhysicsConfig, UnconfiguredModelReturnsAnInvalidView)
        {
            IsothermalFlowModel<core::lattice::D2Q9> model;
            EXPECT_FALSE(model.physics_config().value_type().has_value());
        }

        TEST(IsothermalPhysicsConfig, SgsDoesNotOverrideDynamics)
        {
            ParamsFile file("sgs_orthogonal", R"(
Physics:
  Re: 100.0
  LatticeVelocity: 0.05
  Dynamics: "MRT"
  Sgs: "Smagorinsky"
)");

            IsothermalFlowModel<core::lattice::D2Q9> model;
            model.configure(file.view());

            const auto definition = model.definition();
            EXPECT_EQ(definition.blocks.size(), 1u);
            if (definition.blocks.empty())
                return;
            EXPECT_EQ(definition.blocks[0].dynamics, "MRT");
        }

        // ============================================================================
        //  Unit system — one Palabos-style scaling for both representations
        // ============================================================================

        TEST(UnitSystem, ConfigSetupDerivesPalabosScaling)
        {
            ParamsFile file("units_palabos", R"(
Domain:
  Resolution: 20
  Size: [1.0, 1.0, 0.0]
Physics:
  Model: "IsothermalFlow"
  Re: 150.0
  L0: 1.0
  LatticeVelocity: 0.08
)");

            const Config spec = Config::setup(file.view(), "units_palabos");
            const auto &units = spec.units;

            EXPECT_TRUE(units.has_re);
            expect_close(units.dx, 0.05);
            expect_close(units.u_lb, 0.08);
            // nu_lat = u_lb * (ReLength/dx) / Re = 0.08 * 20 / 150
            expect_close(units.L_re_lat(), 20.0);
            expect_close(units.nu_lat, 0.08 * 20.0 / 150.0);
            expect_close(units.tau(), 3.0 * units.nu_lat + 0.5);
            EXPECT_TRUE(units.resolved());
        }

        TEST(UnitSystem, BothRepresentationsConsumeTheSameLatticeViscosity)
        {
            Config spec;
            spec.grid.dx = {core::real_t(0.05), core::real_t(0.05), core::real_t(0.05)};
            spec.units.dx = 0.05;
            spec.units.has_re = true;
            spec.units.Re = 1.0;
            spec.units.ReLength = 0.001;
            spec.units.u_lb = 0.01;
            spec.units.nu_lat = 0.01;

            IsothermalFlowModel<core::lattice::D2Q9> model;
            const auto coefficients = model.transport(spec);
            ASSERT_TRUE(coefficients.has_value());
            expect_close(static_cast<double>(coefficients->nu), 0.01);
            expect_close(static_cast<double>(coefficients->tau()), 0.53);
        }

        TEST(UnitSystem, MissingReIsRejected)
        {
            Config spec;
            spec.units.dx = 0.05;

            IsothermalFlowModel<core::lattice::D2Q9> model;
            EXPECT_THROW(model.transport(spec), std::exception);
        }

    } // namespace
} // namespace opencal
