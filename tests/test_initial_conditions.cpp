// ============================================================================
//  test_initial_conditions.cpp â€” InitialCondition registry and projection
// ============================================================================

#include <OpenCAL/core/constants.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/initialization/conditions/model_default.hpp>
#include <OpenCAL/initialization/conditions/rest.hpp>
#include <OpenCAL/initialization/conditions/taylor_green_vortex.hpp>
#include <OpenCAL/initialization/conditions/uniform_flow.hpp>
#include <OpenCAL/initialization/initial_condition_registry.hpp>
#include <OpenCAL/initialization/projector.hpp>
#include <OpenCAL/physics/model_definition.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/pipeline/state_factory.hpp>
#include <OpenCAL/representation/moment/view.hpp>

#include <configweave/configweave.h>
#include <paramweave/parameter.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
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

namespace opencal::initialization
{
    namespace
    {

        namespace fs = std::filesystem;

        constexpr double kPi = 3.14159265358979323846;

        /// A temporary YAML file that keeps the parsed view alive for one test.
        class ParamsFile
        {
          public:
            ParamsFile(std::string name, const std::string &yaml)
                : path_(fs::temp_directory_path() / ("opencal_ic_" + name + ".yaml"))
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
                // Parse without the schema validators: these snippets only carry the
                // keys a single condition reads, not a complete simulation config.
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

        TEST(InitialConditionRegistryTest, BuiltinsAreRegistered)
        {
            auto &registry = opencal::initialization::InitialConditionRegistry::instance();
            for (const char *name :
                 {"ModelDefault", "Equilibrium", "Rest", "UniformFlow", "TaylorGreenVortex"})
                EXPECT_TRUE(registry.contains(std::string(name))) << name;

            EXPECT_FALSE(registry.try_create(std::string("DoesNotExist")));
        }

        TEST(InitialConditionTest, RestWritesConfiguredParameters)
        {
            ParamsFile file("rest", "rho: 2.0\nux: 0.3\nuy: -0.2\nuz: 0.1\n");

            InitialFieldSet fields;
            fields.reset(6, /*write_all=*/0);
            InitContext ctx;
            ctx.nx = 3;
            ctx.ny = 2;
            ctx.nz = 1;
            ctx.dim = 2;
            ctx.params = file.view();

            Rest{}.apply(ctx, fields);

            for (core::Index i = 0; i < fields.n; ++i)
            {
                expect_close(fields.rho[i], 2.0);
                expect_close(fields.u[0][i], 0.3);
                expect_close(fields.u[1][i], -0.2);
                expect_close(fields.u[2][i], 0.1);
                EXPECT_EQ(fields.written[i], 1u);
            }
        }

        TEST(InitialConditionTest, ModelDefaultIsNoOp)
        {
            InitialFieldSet fields;
            fields.reset(4, /*write_all=*/1);
            std::fill(fields.rho.begin(), fields.rho.end(), core::real_t(3));

            InitContext ctx;
            ctx.nx = 4;
            ctx.ny = 1;
            ModelDefault{}.apply(ctx, fields);

            for (core::Index i = 0; i < fields.n; ++i)
            {
                expect_close(fields.rho[i], 3.0);
                EXPECT_EQ(fields.written[i], 1u);
            }
        }

        TEST(InitialConditionTest, MaskLeavesSolidNodesUntouched)
        {
            ParamsFile file("mask", "rho: 2.0\n");

            InitialFieldSet fields;
            fields.reset(4, /*write_all=*/0);
            const std::vector<std::uint8_t> mask{1, 0, 1, 1};

            InitContext ctx;
            ctx.nx = 2;
            ctx.ny = 2;
            ctx.mask = &mask;
            ctx.params = file.view();

            Rest{}.apply(ctx, fields);

            EXPECT_EQ(fields.written[1], 0u);
            expect_close(fields.rho[1], core::RHO_0);
            for (core::Index i : {0u, 2u, 3u})
            {
                EXPECT_EQ(fields.written[i], 1u);
                expect_close(fields.rho[i], 2.0);
            }
        }

        TEST(InitialConditionTest, LaterConditionOverridesEarlierOne)
        {
            ParamsFile rest_file("order_rest", "rho: 2.0\nux: 0.3\n");
            ParamsFile flow_file("order_flow", "velocity: [0.7, 0.1, 0.0]\n");

            InitContext rest_ctx;
            rest_ctx.nx = 2;
            rest_ctx.ny = 2;
            rest_ctx.params = rest_file.view();

            InitContext flow_ctx = rest_ctx;
            flow_ctx.params = flow_file.view();

            {
                InitialFieldSet fields;
                fields.reset(4, /*write_all=*/0);
                Rest{}.apply(rest_ctx, fields);
                UniformFlow{}.apply(flow_ctx, fields);

                expect_close(fields.rho[0], core::RHO_0);
                expect_close(fields.u[0][0], 0.7);
                expect_close(fields.u[1][0], 0.1);
            }

            {
                InitialFieldSet fields;
                fields.reset(4, /*write_all=*/0);
                UniformFlow{}.apply(flow_ctx, fields);
                Rest{}.apply(rest_ctx, fields);

                expect_close(fields.rho[0], 2.0);
                expect_close(fields.u[0][0], 0.3);
                expect_close(fields.u[1][0], 0.0);
            }
        }

        TEST(InitialConditionTest, TaylorGreenVortexSamplesCellCentresIn2D)
        {
            ParamsFile file("tgv2d", "u0: 0.1\n");

            constexpr core::Index nx = 16, ny = 16;
            InitialFieldSet fields;
            fields.reset(nx * ny, /*write_all=*/0);

            InitContext ctx;
            ctx.nx = nx;
            ctx.ny = ny;
            ctx.nz = 1;
            ctx.dim = 2;
            ctx.params = file.view();

            TaylorGreenVortex{}.apply(ctx, fields);

            const double kx = 2.0 * kPi / static_cast<double>(nx);
            const double ky = 2.0 * kPi / static_cast<double>(ny);
            const double xc = 0.5;
            const double yc = 0.5;

            const core::Index i = ctx.index(0, 0);
            EXPECT_NEAR(fields.u[0][i], 0.1 * std::sin(kx * xc) * std::cos(ky * yc), kRealTol);
            EXPECT_NEAR(fields.u[1][i], -0.1 * std::cos(kx * xc) * std::sin(ky * yc), kRealTol);
            expect_close(fields.u[2][i], 0.0);
        }

        TEST(InitialConditionTest, TaylorGreenVortexIsDivergenceFreeIn3D)
        {
            ParamsFile file("tgv3d", "u0: 0.12\n");

            constexpr core::Index nx = 8, ny = 8, nz = 8;
            InitialFieldSet fields;
            fields.reset(nx * ny * nz, /*write_all=*/0);

            InitContext ctx;
            ctx.nx = nx;
            ctx.ny = ny;
            ctx.nz = nz;
            ctx.dim = 3;
            ctx.params = file.view();

            TaylorGreenVortex{}.apply(ctx, fields);

            core::real_t max_uz = core::real_t(0);
            core::real_t max_div = core::real_t(0);
            for (core::Index z = 0; z < nz; ++z)
                for (core::Index y = 0; y < ny; ++y)
                    for (core::Index x = 0; x < nx; ++x)
                    {
                        const auto xp = ctx.index((x + 1) % nx, y, z);
                        const auto xm = ctx.index((x + nx - 1) % nx, y, z);
                        const auto yp = ctx.index(x, (y + 1) % ny, z);
                        const auto ym = ctx.index(x, (y + ny - 1) % ny, z);
                        const auto zp = ctx.index(x, y, (z + 1) % nz);
                        const auto zm = ctx.index(x, y, (z + nz - 1) % nz);

                        const core::real_t div =
                            core::real_t(0.5) * (fields.u[0][xp] - fields.u[0][xm]) +
                            core::real_t(0.5) * (fields.u[1][yp] - fields.u[1][ym]) +
                            core::real_t(0.5) * (fields.u[2][zp] - fields.u[2][zm]);
                        max_div = std::max(max_div, std::abs(div));
                        max_uz = std::max(max_uz, std::abs(fields.u[2][ctx.index(x, y, z)]));
                    }

            // The discrete divergence of the analytic field cancels exactly, so only
            // the round-off of the build's compute precision is left.
            constexpr core::real_t kRoundoff =
                std::is_same_v<core::real_t, float> ? core::real_t(1e-5) : core::real_t(1e-12);
            EXPECT_GT(max_uz, core::real_t(0));
            EXPECT_LT(max_div, kRoundoff);
        }

        TEST(InitialConditionProjectorTest, PdfAndMomentRecoverTheSameMacroState)
        {
            constexpr core::Index nx = 8, ny = 8;
            constexpr core::Index n = nx * ny;

            SimulationAssembly sim;
            sim.blocks.emplace_back();
            sim.block().nx = nx;
            sim.block().ny = ny;
            sim.block().nz = 1;

            BlockDefinition pdf_block{"pdf", BlockKind::Fluid, LatticeTag::D2Q9, {}, false, true,
                                      ""};
            BlockDefinition moment_block{
                "moment", BlockKind::Fluid, LatticeTag::D2Q9, {}, false, true, ""};
            moment_block.representation = RepresentationKind::Moment;
            const ModelDefinition definition{"ic_test", {pdf_block, moment_block}};

            pipeline::StateFactory::create(sim.block(), definition);

            ParamsFile file("project", "rho: 1.2\nvelocity: [0.3, -0.1, 0.0]\n");
            InitialFieldSet fields;
            fields.reset(n, /*write_all=*/0);

            InitContext ctx;
            ctx.nx = nx;
            ctx.ny = ny;
            ctx.nz = 1;
            ctx.dim = 2;
            ctx.params = file.view();
            UniformFlow{}.apply(ctx, fields);

            project_initial_fields(sim.block(), fields, definition);

            using Lattice = core::lattice::D2Q9;

            auto *pdf_block_ptr = sim.find("pdf");
            ASSERT_TRUE(pdf_block_ptr != nullptr);
            auto &pdf = pdf_block_ptr->pdf_view<Lattice>();

            auto *moment_block_ptr = sim.find("moment");
            ASSERT_TRUE(moment_block_ptr != nullptr);
            auto &state = moment_block_ptr->moment_state<2>();
            representation::moment::MomentView<2> moment{state.storage().current(),
                                                         state.storage().macro_params(),
                                                         state.storage().pi_params()};

            const double tol = std::is_same_v<core::real_t, float> ? 1e-5 : 1e-12;
            for (core::Index i = 0; i < n; ++i)
            {
                double rho = 0.0, ux = 0.0, uy = 0.0;
                for (int q = 0; q < Lattice::Q; ++q)
                {
                    const double f = pdf.f(i, q, 0);
                    rho += f;
                    ux += f * Lattice::c_at(q, 0);
                    uy += f * Lattice::c_at(q, 1);
                }

                EXPECT_NEAR(rho, 1.2, tol);
                EXPECT_NEAR(ux / rho, 0.3, tol);
                EXPECT_NEAR(uy / rho, -0.1, tol);

                EXPECT_NEAR(moment.rho(i), rho, tol);
                EXPECT_NEAR(moment.u(i, 0), ux / rho, tol);
                EXPECT_NEAR(moment.u(i, 1), uy / rho, tol);
            }
        }

    } // namespace
} // namespace opencal::initialization
