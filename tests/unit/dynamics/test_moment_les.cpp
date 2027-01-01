// ============================================================================
//  test_moment_les.cpp — Moment LES wrapper CPU/GPU validation
// ============================================================================
//
//  The subgrid model is a wrapper around the collision policy: it derives the
//  strain rate from the current Pi and replaces the relaxation rate with the
//  effective one for both the Pi relaxation and the force source.  These cases
//  pin the analytic rate computation, the policy dispatch, the zero-viscosity
//  degeneration and the CPU/device parity on periodic blocks and halo-padded
//  decompositions.

#include <OpenCAL/communication/halo_topology_builder.hpp>
#include <OpenCAL/communication/halo_transport.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/domain/block_geometry.hpp>
#include <OpenCAL/domain/domain_decomposer.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/dynamics/collision/moment/common.hpp>
#include <OpenCAL/dynamics/moment_collision_operator.hpp>
#include <OpenCAL/dynamics/rules/bgk_rule.hpp>
#include <OpenCAL/dynamics/rules/central_moment_rule.hpp>
#include <OpenCAL/dynamics/rules/cumulant_rule.hpp>
#include <OpenCAL/dynamics/sgs/smagorinsky_sgs.hpp>
#include <OpenCAL/dynamics/sgs/wale_sgs.hpp>
#include <OpenCAL/pipeline/moment/moment_halo_exchange.hpp>
#include <OpenCAL/pipeline/moment_block.hpp>
#include <OpenCAL/representation/moment/storage.hpp>
#include <OpenCAL/representation/moment/view.hpp>
#include <OpenCAL/scheme/moment_scheme.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "test_tolerances.hpp"

namespace opencal
{
    namespace
    {

        constexpr core::real_t kOmega = 1.9;
        constexpr double kPi = 3.14159265358979323846;

        using dynamics::SmagorinskySgs;
        using dynamics::WaleSgs;
        using dynamics::relaxation::NoSgs;

        core::real_t expected_omega(core::real_t omega, core::real_t nu_t)
        {
            if (nu_t == core::real_t(0))
                return omega;
            const core::real_t tau0 = core::real_t(1) / omega;
            core::real_t tau_eff = tau0 + core::real_t(3) * nu_t;
            tau_eff = std::clamp(tau_eff, core::real_t(0.5001), core::real_t(100));
            return core::real_t(1) / tau_eff;
        }

        template <class Lattice>
        core::Tensor2<Lattice::D, core::real_t> strain_from_pi(
            const opencal::representation::moment::MomentView<Lattice::D, core::real_t,
                                                              core::real_t> &view,
            core::Index node, core::real_t rho, core::real_t omega)
        {
            using real_t = core::real_t;
            constexpr int D = Lattice::D;
            using layout = opencal::representation::moment::MomentLayout<D>;
            core::Tensor2<D, real_t> Pi;
            for (int a = 0; a < D; ++a)
                for (int b = 0; b < D; ++b)
                    Pi(a, b) = view.pi(node, layout::pi_index(a, b));
            const real_t tau0 = real_t(1) / omega;
            const real_t factor = -real_t(1) / (real_t(2) * rho * Lattice::cs_sq * tau0);
            return Pi * factor;
        }

        /// Fill one node with a generic non-equilibrium stress that activates both
        /// subgrid models: diagonal anisotropy plus several shear components.
        template <int D, class View>
        void set_generic_pi(View view, core::Index node, core::real_t scale)
        {
            using real_t = core::real_t;
            using layout = opencal::representation::moment::MomentLayout<D>;
            for (int a = 0; a < D; ++a)
                for (int b = a; b < D; ++b)
                {
                    const real_t factor = (a == b) ? ((a == 0) ? real_t(1.0) : real_t(-0.6))
                                                   : real_t(0.75) * (a + b + 1) / real_t(3);
                    view.set_pi(node, layout::pi_index(a, b), scale * factor);
                }
        }

        template <class SgsModel> void check_analytic_rates(SgsModel sgs, const char *label)
        {
            using Lattice = core::lattice::D3Q19;
            using real_t = core::real_t;
            constexpr int D = Lattice::D;
            using Storage = opencal::representation::moment::MomentStorage<D, real_t, real_t>;
            using View = opencal::representation::moment::MomentView<D, real_t, real_t>;

            constexpr core::Index nodes = 4;
            std::vector<std::uint8_t> solid(nodes, 0);
            solid[2] = 1;
            Storage storage(nodes);
            View view(storage.current());
            for (core::Index n = 0; n < nodes; ++n)
            {
                view.set_rho(n, n == 3 ? real_t(0) : real_t(1.0 + 0.1 * n));
                for (int d = 0; d < D; ++d)
                    view.set_u(n, d, real_t(0));
                set_generic_pi<D>(view, n, real_t(0.01) * (n + 1));
            }

            const real_t omega = real_t(1.5);
            std::vector<real_t> omega_eff(nodes, real_t(0));
            dynamics::moment::detail::fill_relaxation_rates<true, Lattice>(
                view, core::span<const std::uint8_t>(solid.data(), solid.size()), omega, sgs,
                omega_eff.data(), BackendKind::CpuSerial);

            for (const core::Index n : {core::Index(0), core::Index(1)})
            {
                const real_t rho = view.rho(n);
                const auto S = strain_from_pi<Lattice>(view, n, rho, omega);
                const real_t nu_t = sgs.compute_nu_t(S);
                const real_t expected = expected_omega(omega, nu_t);
                EXPECT_NEAR(static_cast<double>(omega_eff[n]), static_cast<double>(expected),
                            kTestToleranceExact)
                    << label << " node " << n;
                EXPECT_GT(std::abs(omega_eff[n] - omega), real_t(1e-8))
                    << label << " should change the relaxation rate";
                EXPECT_GE(omega_eff[n], real_t(1) / real_t(100));
                EXPECT_LE(omega_eff[n], real_t(1) / real_t(0.5001));
            }
            EXPECT_EQ(omega_eff[2], omega);
            EXPECT_EQ(omega_eff[3], omega);

            std::vector<real_t> plain(nodes, real_t(-1));
            SgsModel unused = sgs;
            dynamics::moment::detail::fill_relaxation_rates<false, Lattice>(
                view, core::span<const std::uint8_t>(solid.data(), solid.size()), omega, unused,
                plain.data(), BackendKind::CpuSerial);
            for (core::Index n = 0; n < nodes; ++n)
                EXPECT_EQ(plain[n], omega);
        }

        template <class SgsModel> void check_policy_rates(SgsModel sgs, const char *label)
        {
            using Lattice = core::lattice::D3Q27;
            using real_t = core::real_t;
            constexpr int D = Lattice::D;
            constexpr int n_pi = opencal::representation::moment::MomentLayout<D>::n_pi;
            using Storage = opencal::representation::moment::MomentStorage<D, real_t, real_t>;
            using View = opencal::representation::moment::MomentView<D, real_t, real_t>;
            using Context = dynamics::MomentCollisionContext<D, real_t, real_t>;

            constexpr core::Index nodes = 3;
            std::vector<std::uint8_t> solid(nodes, 0);
            Storage storage(nodes);
            View view(storage.current());
            for (core::Index n = 0; n < nodes; ++n)
            {
                view.set_rho(n, real_t(1.0));
                for (int d = 0; d < D; ++d)
                    view.set_u(n, d, real_t(0));
                set_generic_pi<D>(view, n, real_t(0.01) * (n + 1));
            }

            const real_t omega = real_t(1.5);
            std::array<real_t, nodes> expected{};
            for (core::Index n = 0; n < nodes; ++n)
            {
                const auto S = strain_from_pi<Lattice>(view, n, view.rho(n), omega);
                expected[n] = expected_omega(omega, sgs.compute_nu_t(S));
                EXPECT_GT(std::abs(expected[n] - omega), real_t(1e-8)) << label;
            }

            for (const char *rule : {"BGK", "CentralMoment", "Cumulant"})
            {
                std::vector<real_t> pi_post(nodes * n_pi, real_t(-99));
                std::vector<real_t> omega_eff(nodes, real_t(-99));
                const Context context{pi_post.data(), nodes, omega_eff.data(),
                                      BackendKind::CpuSerial};
                auto op = dynamics::make_moment_collision<Lattice, real_t, real_t, SgsModel, true>(
                    rule, omega, sgs, core::span<const std::uint8_t>(solid.data(), solid.size()));
                op->relax(view, core::span<const core::Index>{}, context);

                for (core::Index n = 0; n < nodes; ++n)
                {
                    EXPECT_NEAR(static_cast<double>(omega_eff[n]), static_cast<double>(expected[n]),
                                kTestToleranceExact)
                        << label << " " << rule << " node " << n;

                    real_t pi[n_pi];
                    for (int c = 0; c < n_pi; ++c)
                        pi[c] = view.pi(n, c);
                    real_t ref[n_pi];
                    if (std::string(rule) == "BGK")
                        dynamics::rules::relax_pi<Lattice>(pi, expected[n], ref);
                    else if (std::string(rule) == "CentralMoment")
                        dynamics::rules::central_moment::relax_pi<Lattice>(pi, expected[n], ref);
                    else
                        dynamics::rules::cumulant::relax_pi<Lattice>(pi, expected[n], ref);
                    for (int c = 0; c < n_pi; ++c)
                        EXPECT_NEAR(static_cast<double>(pi_post[c * nodes + n]),
                                    static_cast<double>(ref[c]), kTestToleranceExact)
                            << label << " " << rule << " pi component " << c;
                }
            }
        }

        TEST(MomentLes, SmagorinskyRelaxationRateMatchesAnalytic)
        {
            using real_t = core::real_t;
            check_analytic_rates(SmagorinskySgs(real_t(0.17)), "Smagorinsky");
        }

        TEST(MomentLes, WaleRelaxationRateMatchesAnalytic)
        {
            using real_t = core::real_t;
            check_analytic_rates(WaleSgs(real_t(0.5)), "Wale");
        }

        TEST(MomentLes, RelaxationRateIsClampedToBounds)
        {
            using Lattice = core::lattice::D2Q9;
            using real_t = core::real_t;
            constexpr int D = Lattice::D;
            using Storage = opencal::representation::moment::MomentStorage<D, real_t, real_t>;
            using View = opencal::representation::moment::MomentView<D, real_t, real_t>;
            constexpr core::Index nodes = 2;
            std::vector<std::uint8_t> solid(nodes, 0);
            Storage storage(nodes);
            View view(storage.current());
            for (core::Index n = 0; n < nodes; ++n)
            {
                view.set_rho(n, real_t(1));
                for (int d = 0; d < D; ++d)
                    view.set_u(n, d, real_t(0));
                for (int c = 0; c < 3; ++c)
                    view.set_pi(n, c, real_t(0));
            }
            view.set_pi(0, 0, real_t(1e-6));
            view.set_pi(0, 1, real_t(0.5e-6));

            // Molecular tau below the clamp floor, and the eddy viscosity from this
            // small Pi is small enough that tau_eff still lands on the lower bound.
            // A tiny omega sets tau0 above the upper bound.
            std::vector<real_t> low(nodes, 0), high(nodes, 0);
            auto smag = SmagorinskySgs(real_t(0.1));
            dynamics::moment::detail::fill_relaxation_rates<true, Lattice>(
                view, core::span<const std::uint8_t>(solid.data(), solid.size()), real_t(2.5), smag,
                low.data(), BackendKind::CpuSerial);
            EXPECT_NEAR(static_cast<double>(low[0]),
                        static_cast<double>(real_t(1) / real_t(0.5001)), kTestToleranceExact);
            EXPECT_GT(low[0], real_t(1) / real_t(0.5001) - real_t(kTestTolerance));

            dynamics::moment::detail::fill_relaxation_rates<true, Lattice>(
                view, core::span<const std::uint8_t>(solid.data(), solid.size()), real_t(0.005),
                smag, high.data(), BackendKind::CpuSerial);
            EXPECT_NEAR(static_cast<double>(high[0]), static_cast<double>(real_t(1) / real_t(100)),
                        kTestToleranceExact);
            EXPECT_GE(high[0], real_t(1) / real_t(100));
        }

        TEST(MomentLes, SmagorinskyPoliciesUseEffectiveRate)
        {
            using real_t = core::real_t;
            check_policy_rates(SmagorinskySgs(real_t(0.17)), "Smagorinsky");
        }

        TEST(MomentLes, WalePoliciesUseEffectiveRate)
        {
            using real_t = core::real_t;
            check_policy_rates(WaleSgs(real_t(0.5)), "Wale");
        }

        TEST(MomentLes, NoSgsPoliciesKeepMolecularRate)
        {
            using Lattice = core::lattice::D3Q27;
            using real_t = core::real_t;
            constexpr int D = Lattice::D;
            constexpr int n_pi = opencal::representation::moment::MomentLayout<D>::n_pi;
            using Storage = opencal::representation::moment::MomentStorage<D, real_t, real_t>;
            using View = opencal::representation::moment::MomentView<D, real_t, real_t>;
            using Context = dynamics::MomentCollisionContext<D, real_t, real_t>;

            constexpr core::Index nodes = 2;
            std::vector<std::uint8_t> solid(nodes, 0);
            Storage storage(nodes);
            View view(storage.current());
            for (core::Index n = 0; n < nodes; ++n)
            {
                view.set_rho(n, real_t(1));
                for (int d = 0; d < D; ++d)
                    view.set_u(n, d, real_t(0));
                set_generic_pi<D>(view, n, real_t(0.02));
            }

            const real_t omega = real_t(1.5);
            for (const char *rule : {"BGK", "CentralMoment", "Cumulant"})
            {
                std::vector<real_t> pi_post(nodes * n_pi, real_t(-1));
                std::vector<real_t> omega_eff(nodes, real_t(-1));
                const Context context{pi_post.data(), nodes, omega_eff.data(),
                                      BackendKind::CpuSerial};
                auto op = dynamics::make_moment_collision<Lattice, real_t, real_t, NoSgs, false>(
                    rule, omega, NoSgs{},
                    core::span<const std::uint8_t>(solid.data(), solid.size()));
                op->relax(view, core::span<const core::Index>{}, context);
                for (core::Index n = 0; n < nodes; ++n)
                {
                    EXPECT_EQ(omega_eff[n], omega) << rule;
                    real_t pi[n_pi];
                    for (int c = 0; c < n_pi; ++c)
                        pi[c] = view.pi(n, c);
                    real_t ref[n_pi];
                    if (std::string(rule) == "BGK")
                        dynamics::rules::relax_pi<Lattice>(pi, omega, ref);
                    else if (std::string(rule) == "CentralMoment")
                        dynamics::rules::central_moment::relax_pi<Lattice>(pi, omega, ref);
                    else
                        dynamics::rules::cumulant::relax_pi<Lattice>(pi, omega, ref);
                    for (int c = 0; c < n_pi; ++c)
                        EXPECT_EQ(pi_post[c * nodes + n], ref[c]) << rule;
                }
            }
        }

        // ============================================================================
        //  Engine-level checks: zero-viscosity degeneration, variant sensitivity and
        //  CPU/device parity for single blocks and halo-padded decompositions.
        // ============================================================================

        template <class Lattice, class SgsModel>
        using LesEngine = scheme::HOMEEngine<Lattice, core::real_t, core::real_t, SgsModel>;

        template <class Lattice> struct TgvInit
        {
            int nx = 0;
            int ny = 0;
            int nz = 0;
            double amp = 0.1;

            template <class View>
            void operator()(int global_x, int global_y, int global_z, View view,
                            core::Index idx) const
            {
                constexpr int dim = Lattice::D;
                const double x = 2.0 * kPi * (global_x + 0.5) / nx;
                const double y = 2.0 * kPi * (global_y + 0.5) / ny;
                const double z = 2.0 * kPi * (global_z + 0.5) / nz;
                view.set_rho(idx, 1.0);
                if constexpr (dim == 2)
                {
                    view.set_u(idx, 0, amp * std::sin(x) * std::cos(y));
                    view.set_u(idx, 1, -amp * std::cos(x) * std::sin(y));
                }
                else
                {
                    view.set_u(idx, 0, amp * std::sin(x) * std::cos(y) * std::cos(z));
                    view.set_u(idx, 1, -amp * std::cos(x) * std::sin(y) * std::cos(z));
                    view.set_u(idx, 2, 0.0);
                }
                for (int c = 0; c < opencal::representation::moment::MomentLayout<dim>::n_pi; ++c)
                    view.set_pi(idx, c, 0.0);
            }
        };

        template <class Lattice, class SgsModel, class Init>
        std::unique_ptr<LesEngine<Lattice, SgsModel>> make_les_engine(
            int nx, int ny, int nz, bool per_x, bool per_y, bool per_z, int order, bool use_simd,
            SgsModel sgs, const std::string &collision, Init init)
        {
            using Engine = LesEngine<Lattice, SgsModel>;
            constexpr int dim = Lattice::D;
            using grid_t = typename Engine::grid_t;
            grid_t grid;
            grid.nx = nx;
            grid.ny = ny;
            grid.nz = nz;
            grid.periodic = {per_x, per_y, per_z};

            const core::Index nodes = static_cast<core::Index>(nx) * ny * nz;
            std::vector<std::uint8_t> solid(nodes, 0);
            std::vector<core::SurfaceData> links;
            auto engine = std::make_unique<Engine>(grid, solid, links, kOmega,
                                                   domain::ForceReference<dim>{}, sgs);
            auto &blk = engine->block(0);
            blk.kernel->set_reconstruction_order(order);
            blk.kernel->set_use_simd(use_simd);
            if (collision != "BGK")
            {
                auto op =
                    dynamics::make_moment_collision<Lattice, core::real_t, core::real_t, SgsModel,
                                                    !std::is_same_v<SgsModel, NoSgs>>(
                        collision, kOmega, sgs,
                        core::span<const std::uint8_t>(blk.solid.data(), blk.solid.size()));
                blk.kernel->set_collision(std::move(op), collision);
            }
            engine->initialize(init);
            return engine;
        }

        template <class Engine> void run_les_steps(Engine &engine, int steps)
        {
            for (int s = 0; s < steps; ++s)
            {
                engine.begin_step();
                engine.collide_emit_pass();
                engine.exchange_begin();
                engine.exchange_end();
                engine.stream_commit_pass();
                engine.commit_force();
                engine.swap_stage();
            }
        }

        template <class E1, class E2> double max_single_block_diff(E1 &lhs, E2 &rhs)
        {
            lhs.sync_to_host();
            rhs.sync_to_host();
            auto a = lhs.current_view();
            auto b = rhs.current_view();
            const core::Index n = std::min(a.num_nodes(), b.num_nodes());
            EXPECT_EQ(a.num_nodes(), b.num_nodes());
            double max_abs = 0.0;
            for (core::Index i = 0; i < n; ++i)
            {
                max_abs = std::max<double>(max_abs, std::fabs(a.rho(i) - b.rho(i)));
                for (int d = 0; d < E1::dim; ++d)
                    max_abs = std::max<double>(max_abs, std::fabs(a.u(i, d) - b.u(i, d)));
                for (int c = 0; c < opencal::representation::moment::MomentLayout<E1::dim>::n_pi;
                     ++c)
                    max_abs = std::max<double>(max_abs, std::fabs(a.pi(i, c) - b.pi(i, c)));
            }
            return max_abs;
        }

        template <class E1, class E2> bool single_block_bitwise_equal(E1 &lhs, E2 &rhs)
        {
            lhs.sync_to_host();
            rhs.sync_to_host();
            auto a = lhs.current_view();
            auto b = rhs.current_view();
            if (a.num_nodes() != b.num_nodes())
                return false;
            const core::Index n = a.num_nodes();
            for (core::Index i = 0; i < n; ++i)
            {
                if (!(a.rho(i) == b.rho(i)))
                    return false;
                for (int d = 0; d < E1::dim; ++d)
                    if (!(a.u(i, d) == b.u(i, d)))
                        return false;
                for (int c = 0; c < opencal::representation::moment::MomentLayout<E1::dim>::n_pi;
                     ++c)
                    if (!(a.pi(i, c) == b.pi(i, c)))
                        return false;
            }
            return true;
        }

        template <class Lattice, class SgsModel> struct LesDecomposedFixture
        {
            using Engine = LesEngine<Lattice, SgsModel>;
            std::unique_ptr<Engine> engine;
            std::vector<communication::MpiBlockInfo> infos;
        };

        template <class Lattice, class SgsModel, class Init>
        LesDecomposedFixture<Lattice, SgsModel> make_les_decomposed(
            core::Index nx, core::Index ny, core::Index nz, std::array<int, 3> block_counts,
            std::array<bool, 3> periodic, int order, bool use_simd, SgsModel sgs,
            const std::string &collision, Init init)
        {
            using Fixture = LesDecomposedFixture<Lattice, SgsModel>;
            using Engine = typename Fixture::Engine;
            using block_t = typename Engine::block_t;
            constexpr int dim = Lattice::D;

            GridSpec global;
            global.Nx = nx;
            global.Ny = ny;
            global.Nz = nz;
            global.per_x = periodic[0];
            global.per_y = periodic[1];
            global.per_z = periodic[2];

            domain::BlockDecompositionSpec dspec;
            dspec.blocks = block_counts;
            dspec.halo_radius = 1;
            dspec.per_x = periodic[0];
            dspec.per_y = periodic[1];
            dspec.per_z = periodic[2];
            auto forest = domain::DomainDecomposer::generate_uniform(nx, ny, nz, dspec);
            const std::size_t n_blocks = static_cast<std::size_t>(block_counts[0]) *
                                         static_cast<std::size_t>(block_counts[1]) *
                                         static_cast<std::size_t>(block_counts[2]);
            std::vector<std::vector<core::Index>> ranks(1);
            for (std::size_t local_block_index = 0; local_block_index < n_blocks;
                 ++local_block_index)
                ranks[0].push_back(static_cast<core::Index>(local_block_index));
            LatticeTag tag = LatticeTag::D3Q19;
            if constexpr (dim == 2)
                tag = LatticeTag::D2Q9;
            else if constexpr (Lattice::Q == 27)
                tag = LatticeTag::D3Q27;
            auto infos = communication::HaloTopologyBuilder::build(forest, ranks, tag);
            EXPECT_EQ(infos.size(), n_blocks);
            const domain::GridGeometry global_geometry(global);

            std::vector<std::unique_ptr<block_t>> blocks;
            blocks.reserve(n_blocks);
            for (std::size_t local_block_index = 0; local_block_index < n_blocks;
                 ++local_block_index)
            {
                const auto &block_domain = infos[local_block_index].block;
                const core::Index total = block_domain.total_nodes();
                const domain::GridGeometry local_geometry(block_domain.nx(), block_domain.ny(),
                                                          block_domain.nz());
                const domain::BlockGeometry block_geometry(block_domain, global_geometry);
                std::vector<std::uint8_t> local_solid(static_cast<std::size_t>(total), 0);
                for (core::Index n = 0; n < total; ++n)
                {
                    const core::LatticeIndex global_cell =
                        block_geometry.to_global(local_geometry.coords(n));
                    if (!global_geometry.box().contains(global_cell))
                        local_solid[static_cast<std::size_t>(n)] = 1;
                }

                std::vector<std::uint8_t> owned(static_cast<std::size_t>(total), 0);
                for (core::Index n = 0; n < total; ++n)
                {
                    if (local_solid[static_cast<std::size_t>(n)] != 0)
                        continue;
                    const core::LatticeIndex memory_cell = local_geometry.coords(n);
                    const int lx = memory_cell.x;
                    const int ly = memory_cell.y;
                    const int lz = memory_cell.z;
                    if (lx < static_cast<int>(block_domain.inner_x_begin()) ||
                        lx >= static_cast<int>(block_domain.inner_x_end()) ||
                        ly < static_cast<int>(block_domain.inner_y_begin()) ||
                        ly >= static_cast<int>(block_domain.inner_y_end()) ||
                        lz < static_cast<int>(block_domain.inner_z_begin()) ||
                        lz >= static_cast<int>(block_domain.inner_z_end()))
                        continue;
                    const core::LatticeIndex global_cell = block_geometry.to_global(memory_cell);
                    const int global_x = global_cell.x;
                    const int global_y = global_cell.y;
                    const int global_z = global_cell.z;
                    if (global_x < 0 || global_x >= static_cast<int>(nx) || global_y < 0 ||
                        global_y >= static_cast<int>(ny) || global_z < 0 ||
                        global_z >= static_cast<int>(nz))
                        continue;
                    if (!periodic[0] && (global_x == 0 || global_x == static_cast<int>(nx) - 1))
                        continue;
                    if (!periodic[1] && (global_y == 0 || global_y == static_cast<int>(ny) - 1))
                        continue;
                    if constexpr (dim >= 3)
                    {
                        if (!periodic[2] && (global_z == 0 || global_z == static_cast<int>(nz) - 1))
                            continue;
                    }
                    owned[static_cast<std::size_t>(n)] = 1;
                }

                typename block_t::grid_t grid;
                grid.nx = static_cast<int>(block_domain.nx());
                grid.ny = static_cast<int>(block_domain.ny());
                grid.nz = static_cast<int>(block_domain.nz());
                grid.periodic = {block_domain.halo_x() > 0 ? false : periodic[0],
                                 block_domain.halo_y() > 0 ? false : periodic[1],
                                 dim == 3 ? (block_domain.halo_z() > 0 ? false : periodic[2])
                                          : false};
                auto block =
                    std::make_unique<block_t>(block_domain, grid, std::move(local_solid),
                                              std::vector<core::SurfaceData>{}, kOmega, sgs);
                block->kernel->set_reconstruction_order(order);
                block->kernel->set_use_simd(use_simd);
                if (collision != "BGK")
                {
                    auto op =
                        dynamics::make_moment_collision<Lattice, core::real_t, core::real_t,
                                                        SgsModel, !std::is_same_v<SgsModel, NoSgs>>(
                            collision, kOmega, sgs,
                            core::span<const std::uint8_t>(block->solid.data(),
                                                           block->solid.size()));
                    block->kernel->set_collision(std::move(op), collision);
                }
                block->kernel->set_owned_mask(std::move(owned));
                block->refresh_update_nodes();
                blocks.push_back(std::move(block));
            }

            std::vector<block_t *> ptrs;
            ptrs.reserve(blocks.size());
            for (auto &block : blocks)
                ptrs.push_back(block.get());
            using Halo =
                pipeline::moment::MomentMpiHalo<Lattice, core::real_t, core::real_t, SgsModel>;
            auto halo = std::make_unique<Halo>();
            halo->init(ptrs, infos, std::make_unique<communication::IntraRankTransport>());

            Fixture fixture;
            fixture.infos = infos;
            fixture.engine =
                std::make_unique<Engine>(global, std::move(blocks), std::move(halo), kOmega);
            fixture.engine->initialize(init);
            return fixture;
        }

        template <class Engine> double max_inner_state_diff(Engine &lhs, Engine &rhs)
        {
            lhs.sync_to_host();
            rhs.sync_to_host();
            EXPECT_EQ(lhs.num_local_blocks(), rhs.num_local_blocks());
            double max_abs = 0.0;
            const std::size_t n_blocks = std::min(lhs.num_local_blocks(), rhs.num_local_blocks());
            for (std::size_t local_block_index = 0; local_block_index < n_blocks;
                 ++local_block_index)
            {
                const auto &block_domain =
                    lhs.block(static_cast<int>(local_block_index)).block_domain;
                EXPECT_EQ(block_domain.nx(),
                          rhs.block(static_cast<int>(local_block_index)).block_domain.nx());
                const domain::GridGeometry local_geometry(block_domain.nx(), block_domain.ny(),
                                                          block_domain.nz());
                auto a = lhs.block(static_cast<int>(local_block_index)).current_view();
                auto b = rhs.block(static_cast<int>(local_block_index)).current_view();
                for (core::Index iz = block_domain.inner_z_begin(); iz < block_domain.inner_z_end();
                     ++iz)
                    for (core::Index iy = block_domain.inner_y_begin();
                         iy < block_domain.inner_y_end(); ++iy)
                        for (core::Index ix = block_domain.inner_x_begin();
                             ix < block_domain.inner_x_end(); ++ix)
                        {
                            const core::Index n = local_geometry.flat_index(core::LatticeIndex{
                                static_cast<int>(ix), static_cast<int>(iy), static_cast<int>(iz)});
                            max_abs = std::max<double>(max_abs, std::fabs(a.rho(n) - b.rho(n)));
                            for (int d = 0; d < Engine::dim; ++d)
                                max_abs =
                                    std::max<double>(max_abs, std::fabs(a.u(n, d) - b.u(n, d)));
                            for (int c = 0;
                                 c <
                                 opencal::representation::moment::MomentLayout<Engine::dim>::n_pi;
                                 ++c)
                                max_abs =
                                    std::max<double>(max_abs, std::fabs(a.pi(n, c) - b.pi(n, c)));
                        }
            }
            return max_abs;
        }

        template <class Lattice, class SgsModel>
        void expect_single_block_parity(const char *label, int n, const std::string &collision,
                                        SgsModel sgs, int steps,
                                        std::array<double, 3> force = {0.0, 0.0, 0.0})
        {
            constexpr int dim = Lattice::D;
            const int nz = dim == 3 ? n : 1;
            TgvInit<Lattice> init{n, n, nz, 0.1};
            auto cpu = make_les_engine<Lattice>(n, n, nz, true, true, dim == 3, 3, false, sgs,
                                                collision, init);
            auto gpu = make_les_engine<Lattice>(n, n, nz, true, true, dim == 3, 3, true, sgs,
                                                collision, init);

            const bool has_force = force[0] != 0.0 || force[1] != 0.0 || force[2] != 0.0;
            if (has_force)
            {
                std::array<core::real_t, dim> f{};
                for (int d = 0; d < dim; ++d)
                    f[static_cast<std::size_t>(d)] =
                        static_cast<core::real_t>(force[static_cast<std::size_t>(d)]);
                cpu->set_body_force(f);
                gpu->set_body_force(f);
            }

            std::string error;
            if (!gpu->enable_gpu(error))
                GTEST_SKIP() << error;

            run_les_steps(*cpu, steps);
            run_les_steps(*gpu, steps);
            const double diff = max_single_block_diff(*cpu, *gpu);
            std::printf("[les parity] %s: max|delta| = %.3e\n", label, diff);
            EXPECT_LT(diff, kTestTolerance) << label;
        }

        TEST(MomentLes, ZeroViscositySmagorinskyMatchesNoSgsOnCpu)
        {
            using Lattice = core::lattice::D3Q19;
            TgvInit<Lattice> init{8, 8, 8, 0.1};
            auto base =
                make_les_engine<Lattice>(8, 8, 8, true, true, true, 3, false, NoSgs{}, "BGK", init);
            auto smag = make_les_engine<Lattice>(8, 8, 8, true, true, true, 3, false,
                                                 SmagorinskySgs(0.0), "BGK", init);
            auto wale = make_les_engine<Lattice>(8, 8, 8, true, true, true, 3, false, WaleSgs(0.0),
                                                 "BGK", init);
            run_les_steps(*base, 10);
            run_les_steps(*smag, 10);
            run_les_steps(*wale, 10);
            EXPECT_TRUE(single_block_bitwise_equal(*base, *smag));
            EXPECT_TRUE(single_block_bitwise_equal(*base, *wale));
        }

        TEST(MomentLes, SgsVariantChangesTheField)
        {
            using Lattice = core::lattice::D3Q19;
            TgvInit<Lattice> init{8, 8, 8, 0.1};
            auto base =
                make_les_engine<Lattice>(8, 8, 8, true, true, true, 3, false, NoSgs{}, "BGK", init);
            auto smag = make_les_engine<Lattice>(8, 8, 8, true, true, true, 3, false,
                                                 SmagorinskySgs(0.1), "BGK", init);
            auto wale = make_les_engine<Lattice>(8, 8, 8, true, true, true, 3, false, WaleSgs(0.5),
                                                 "BGK", init);
            run_les_steps(*base, 8);
            run_les_steps(*smag, 8);
            run_les_steps(*wale, 8);
            const double d_smag = max_single_block_diff(*base, *smag);
            const double d_wale = max_single_block_diff(*base, *wale);
            const double d_both = max_single_block_diff(*smag, *wale);
            std::printf("[les variant] NoSgs-Smag=%.3e NoSgs-Wale=%.3e Smag-Wale=%.3e\n", d_smag,
                        d_wale, d_both);
            EXPECT_GT(d_smag, 1e-9);
            EXPECT_GT(d_wale, 1e-10);
            EXPECT_GT(d_both, 1e-10);
        }

#ifdef OPENCAL_ENABLE_CUDA
        TEST(MomentLes, BgkSmagorinskyD3Q19MatchesCpu)
        {
            expect_single_block_parity<core::lattice::D3Q19>("D3Q19 BGK Smagorinsky order3", 8,
                                                             "BGK", SmagorinskySgs(0.17), 5);
        }
#endif

#ifdef OPENCAL_ENABLE_CUDA
        TEST(MomentLes, BgkWaleD3Q19MatchesCpu)
        {
            expect_single_block_parity<core::lattice::D3Q19>("D3Q19 BGK Wale order3", 8, "BGK",
                                                             WaleSgs(0.5), 5);
        }
#endif

#ifdef OPENCAL_ENABLE_CUDA
        TEST(MomentLes, CentralMomentSmagorinskyD3Q19MatchesCpu)
        {
            expect_single_block_parity<core::lattice::D3Q19>(
                "D3Q19 CentralMoment Smagorinsky order3", 8, "CentralMoment", SmagorinskySgs(0.17),
                5);
        }
#endif

#ifdef OPENCAL_ENABLE_CUDA
        TEST(MomentLes, CentralMomentWaleD3Q19MatchesCpu)
        {
            expect_single_block_parity<core::lattice::D3Q19>("D3Q19 CentralMoment Wale order3", 8,
                                                             "CentralMoment", WaleSgs(0.5), 5);
        }
#endif

#ifdef OPENCAL_ENABLE_CUDA
        TEST(MomentLes, SmagorinskyD2Q9MatchesCpu)
        {
            expect_single_block_parity<core::lattice::D2Q9>("D2Q9 BGK Smagorinsky order3", 16,
                                                            "BGK", SmagorinskySgs(0.17), 5);
        }
#endif

#ifdef OPENCAL_ENABLE_CUDA
        TEST(MomentLes, WaleD3Q27CentralMomentMatchesCpu)
        {
            expect_single_block_parity<core::lattice::D3Q27>("D3Q27 CentralMoment Wale order3", 8,
                                                             "CentralMoment", WaleSgs(0.5), 5);
        }
#endif

#ifdef OPENCAL_ENABLE_CUDA
        TEST(MomentLes, BodyForceWithSgsMatchesCpu)
        {
            expect_single_block_parity<core::lattice::D3Q19>(
                "D3Q19 BGK Smagorinsky order3 + body force", 8, "BGK", SmagorinskySgs(0.2), 5,
                {0.002, 0.0, 0.0});
        }
#endif

#ifdef OPENCAL_ENABLE_CUDA
        TEST(MomentLes, MultiBlockSmagorinskyD3Q19MatchesCpu)
        {
            using Lattice = core::lattice::D3Q19;
            const core::Index nx = 8, ny = 4, nz = 4;
            TgvInit<Lattice> init{8, 4, 4, 0.1};
            auto cpu = make_les_decomposed<Lattice>(nx, ny, nz, {2, 1, 1}, {true, true, true}, 3,
                                                    false, SmagorinskySgs(0.17), "BGK", init);
            auto gpu = make_les_decomposed<Lattice>(nx, ny, nz, {2, 1, 1}, {true, true, true}, 3,
                                                    true, SmagorinskySgs(0.17), "BGK", init);
            EXPECT_EQ(gpu.engine->num_local_blocks(), 2u);
            std::string error;
            if (!gpu.engine->enable_gpu(error))
                GTEST_SKIP() << error;
            run_les_steps(*cpu.engine, 5);
            run_les_steps(*gpu.engine, 5);
            const double diff = max_inner_state_diff(*cpu.engine, *gpu.engine);
            std::printf("[les parity] D3Q19 [2,1,1] Smagorinsky: max|delta| = %.3e\n", diff);
            EXPECT_LT(diff, kTestTolerance);
        }
#endif

#ifdef OPENCAL_ENABLE_CUDA
        TEST(MomentLes, MultiBlockWaleD3Q27CentralMomentMatchesCpu)
        {
            using Lattice = core::lattice::D3Q27;
            const core::Index n = 8;
            TgvInit<Lattice> init{n, n, n, 0.1};
            auto cpu = make_les_decomposed<Lattice>(n, n, n, {2, 2, 2}, {true, true, true}, 3,
                                                    false, WaleSgs(0.5), "CentralMoment", init);
            auto gpu = make_les_decomposed<Lattice>(n, n, n, {2, 2, 2}, {true, true, true}, 3, true,
                                                    WaleSgs(0.5), "CentralMoment", init);
            EXPECT_EQ(gpu.engine->num_local_blocks(), 8u);
            std::string error;
            if (!gpu.engine->enable_gpu(error))
                GTEST_SKIP() << error;
            run_les_steps(*cpu.engine, 4);
            run_les_steps(*gpu.engine, 4);
            const double diff = max_inner_state_diff(*cpu.engine, *gpu.engine);
            std::printf("[les parity] D3Q27 [2,2,2] Wale: max|delta| = %.3e\n", diff);
            EXPECT_LT(diff, kTestTolerance);
        }
#endif

#ifdef OPENCAL_ENABLE_CUDA
        TEST(MomentLes, MultiBlockSmagorinskyD2Q9MatchesCpu)
        {
            using Lattice = core::lattice::D2Q9;
            const core::Index nx = 16, ny = 8, nz = 1;
            TgvInit<Lattice> init{nx, ny, nz, 0.1};
            auto cpu = make_les_decomposed<Lattice>(nx, ny, nz, {2, 2, 1}, {true, true, false}, 3,
                                                    false, SmagorinskySgs(0.17), "BGK", init);
            auto gpu = make_les_decomposed<Lattice>(nx, ny, nz, {2, 2, 1}, {true, true, false}, 3,
                                                    true, SmagorinskySgs(0.17), "BGK", init);
            EXPECT_EQ(gpu.engine->num_local_blocks(), 4u);
            std::string error;
            if (!gpu.engine->enable_gpu(error))
                GTEST_SKIP() << error;
            run_les_steps(*cpu.engine, 4);
            run_les_steps(*gpu.engine, 4);
            const double diff = max_inner_state_diff(*cpu.engine, *gpu.engine);
            std::printf("[les parity] D2Q9 [2,2,1] Smagorinsky: max|delta| = %.3e\n", diff);
            EXPECT_LT(diff, kTestTolerance);
        }
#endif

#ifdef OPENCAL_ENABLE_CUDA
        TEST(MomentLes, ZeroViscositySgsMatchesNoSgsOnDevice)
        {
            using Lattice = core::lattice::D3Q19;
            TgvInit<Lattice> init{8, 8, 8, 0.1};
            auto gpu_base =
                make_les_engine<Lattice>(8, 8, 8, true, true, true, 3, true, NoSgs{}, "BGK", init);
            auto gpu_smag = make_les_engine<Lattice>(8, 8, 8, true, true, true, 3, true,
                                                     SmagorinskySgs(0.0), "BGK", init);
            auto gpu_wale = make_les_engine<Lattice>(8, 8, 8, true, true, true, 3, true,
                                                     WaleSgs(0.0), "BGK", init);
            std::string error;
            if (!gpu_base->enable_gpu(error))
                GTEST_SKIP() << error;
            if (!gpu_smag->enable_gpu(error))
                GTEST_SKIP() << error;
            if (!gpu_wale->enable_gpu(error))
                GTEST_SKIP() << error;
            run_les_steps(*gpu_base, 5);
            run_les_steps(*gpu_smag, 5);
            run_les_steps(*gpu_wale, 5);
            EXPECT_TRUE(single_block_bitwise_equal(*gpu_base, *gpu_smag));
            EXPECT_TRUE(single_block_bitwise_equal(*gpu_base, *gpu_wale));
        }
#endif

    } // namespace
} // namespace opencal
