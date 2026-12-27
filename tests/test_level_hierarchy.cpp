#include <gtest/gtest.h>

#include <OpenCAL/communication/grid_transfer_operator.hpp>
#include <OpenCAL/communication/halo_topology_builder.hpp>
#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/domain/block_forest.hpp>
#include <OpenCAL/domain/block_geometry.hpp>
#include <OpenCAL/domain/domain_decomposer.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/dynamics/relaxation/moment_relaxation_kernel.hpp>
#include <OpenCAL/io/state_codec.hpp>
#include <OpenCAL/pipeline/checkpoint.hpp>
#include <OpenCAL/pipeline/driver.hpp>
#include <OpenCAL/pipeline/level_transfer.hpp>
#include <OpenCAL/pipeline/moment/moment_halo_exchange.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/representation/moment/storage.hpp>
#include <OpenCAL/representation/moment/view.hpp>
#include <OpenCAL/scheme/moment_scheme.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace opencal
{
    namespace
    {
        namespace core = opencal::core;
        namespace communication = opencal::communication;
        namespace domain = opencal::domain;
        namespace dynamics = opencal::dynamics;
        namespace moment = opencal::representation::moment;
        namespace pipeline = opencal::pipeline;

        using core::Index;
        using core::real_t;
        using Lattice = core::lattice::D2Q9;
        using Engine = scheme::HOMEEngine<Lattice, real_t, real_t, dynamics::relaxation::NoSgs>;
        using Scheme = scheme::MomentScheme<Lattice, real_t, real_t, dynamics::relaxation::NoSgs>;
        using Block = pipeline::MomentBlock<Lattice, real_t, real_t, dynamics::relaxation::NoSgs>;
        using Storage = moment::MomentStorage<2, real_t, real_t>;
        using View = moment::MomentView<2, real_t, real_t>;
        using Sync = pipeline::MomentLevelSynchronizer<Engine>;
        using Halo =
            pipeline::moment::MomentMpiHalo<Lattice, real_t, real_t, dynamics::relaxation::NoSgs>;

        constexpr real_t kOmegaCoarse = real_t(1) / real_t(0.8);
        constexpr real_t kOmegaFine = real_t(1) / real_t(0.7);
        constexpr int kNp = moment::MomentLayout<2>::n_pi;

        struct FakeLevelScheme final : core::IStepScheme
        {
            std::string name;
            std::vector<std::string> *events = nullptr;
            core::StepSchedule schedule_{StepStage::Update, StepStage::Swap};
            core::Index index = 0;
            int parity = 0;

            const core::StepSchedule &schedule() const override
            {
                return schedule_;
            }
            void execute(StepStage stage, core::span<const core::Index> /*nodes*/,
                         int /*parity_value*/) override
            {
                if (stage == StepStage::Update && events != nullptr)
                    events->push_back(name);
                if (stage == StepStage::Swap)
                {
                    ++index;
                    parity = 1 - parity;
                }
            }
            core::Index step_index() const override
            {
                return index;
            }
            int current_parity() const override
            {
                return parity;
            }
            void set_clock(core::Index step, int restored_parity) override
            {
                index = step;
                parity = restored_parity;
            }
        };

        struct CountingObserver final : core::IObserver
        {
            core::Index interval_ = 1;
            std::vector<std::string> *events = nullptr;
            mutable int processed = 0;
            mutable core::Index last_step = 0;
            mutable int last_parity = 0;

            core::Index interval() const override
            {
                return interval_;
            }
            void set_interval(core::Index value) override
            {
                interval_ = value;
            }
            bool should_execute(core::Index step) const override
            {
                return interval_ > 0 && step % interval_ == 0;
            }
            void process(core::Index step, int parity) const override
            {
                ++processed;
                last_step = step;
                last_parity = parity;
                if (events != nullptr)
                    events->push_back("observer");
            }
            bool needs_host_macro() const override
            {
                return false;
            }
        };

        domain::BlockForest make_two_level_forest()
        {
            domain::BlockForest forest;
            forest.add_block(std::make_shared<domain::BlockDomain>(0, 4, 4, 1, 0, 0, 0, 0, 0, 0, 0,
                                                                   true, true, false));
            forest.add_block(std::make_shared<domain::BlockDomain>(1, 8, 8, 1, 0, 0, 0, 0, 0, 0, 1,
                                                                   true, true, false));
            return forest;
        }

        TEST(LevelHierarchy, AdvancesCoarseOnceAndFineTwiceAtSyncPoints)
        {
            std::vector<std::string> events;
            FakeLevelScheme coarse;
            coarse.name = "coarse";
            coarse.events = &events;
            FakeLevelScheme fine;
            fine.name = "fine";
            fine.events = &events;

            domain::BlockForest forest = make_two_level_forest();
            pipeline::Driver driver;
            driver.configure_levels(forest, {{0, &coarse}, {1, &fine}},
                                    [&] { events.push_back("sync"); });
            auto observer = std::make_shared<CountingObserver>();
            observer->events = &events;
            driver.add_observer(observer, 1);

            const pipeline::StepOutcome first = driver.execute_step(coarse);
            EXPECT_TRUE(first.advanced);
            const std::vector<std::string> expected_first{"sync", "coarse", "fine",
                                                          "fine", "sync",   "observer"};
            EXPECT_EQ(events, expected_first);
            EXPECT_EQ(driver.current_step(), 1u);
            EXPECT_EQ(driver.current_parity(), 1);
            EXPECT_EQ(coarse.index, 1u);
            EXPECT_EQ(fine.index, 2u);
            ASSERT_EQ(driver.level_clocks().size(), 2u);
            EXPECT_EQ(driver.level_clocks()[0].level, 0);
            EXPECT_EQ(driver.level_clocks()[0].step, 1u);
            EXPECT_EQ(driver.level_clocks()[0].parity, 1);
            EXPECT_EQ(driver.level_clocks()[1].level, 1);
            EXPECT_EQ(driver.level_clocks()[1].step, 2u);
            EXPECT_EQ(driver.level_clocks()[1].parity, 0);

            events.clear();
            EXPECT_TRUE(driver.execute_step(coarse).advanced);
            const std::vector<std::string> expected_later{"coarse", "fine", "fine", "sync",
                                                          "observer"};
            EXPECT_EQ(events, expected_later);

            events.clear();
            EXPECT_TRUE(driver.execute_step(coarse).advanced);
            EXPECT_EQ(driver.current_step(), 3u);
            EXPECT_EQ(driver.current_parity(), 1);
            EXPECT_EQ(coarse.index, 3u);
            EXPECT_EQ(fine.index, 6u);
            EXPECT_EQ(observer->processed, 3);
            EXPECT_EQ(observer->last_step, 3u);
            EXPECT_EQ(observer->last_parity, 1);
            EXPECT_EQ(driver.level_clocks()[1].step, 6u);
            EXPECT_EQ(driver.level_clocks()[1].parity, 0);
        }

        TEST(LevelHierarchy, RejectsMissingAndNonContiguousLevels)
        {
            FakeLevelScheme coarse;
            FakeLevelScheme fine;
            domain::BlockForest two_levels = make_two_level_forest();
            pipeline::Driver missing;
            EXPECT_THROW(missing.configure_levels(two_levels, {{0, &coarse}}),
                         ConfigValidationFailed);
            EXPECT_THROW(missing.configure_levels(two_levels, {{0, &coarse}, {1, nullptr}}),
                         ConfigValidationFailed);

            domain::BlockForest gap;
            gap.add_block(std::make_shared<domain::BlockDomain>(0, 4, 4, 1, 0, 0, 0, 0, 0, 0, 0,
                                                                true, true, false));
            gap.add_block(std::make_shared<domain::BlockDomain>(2, 16, 16, 1, 0, 0, 0, 0, 0, 0, 2,
                                                                true, true, false));
            pipeline::Driver driver;
            EXPECT_THROW(driver.configure_levels(gap, {{0, &coarse}, {1, &fine}}),
                         ConfigValidationFailed);
        }

        TEST(LevelHierarchy, RestoresPerLevelClocks)
        {
            FakeLevelScheme coarse;
            FakeLevelScheme fine;
            domain::BlockForest forest = make_two_level_forest();
            pipeline::Driver driver;
            driver.configure_levels(forest, {{0, &coarse}, {1, &fine}});
            driver.set_level_clocks({{0, 5, 1}, {1, 10, 0}});
            EXPECT_EQ(coarse.index, 5u);
            EXPECT_EQ(coarse.parity, 1);
            EXPECT_EQ(fine.index, 10u);
            EXPECT_EQ(fine.parity, 0);
            EXPECT_EQ(driver.current_step(), 5u);
            EXPECT_EQ(driver.current_parity(), 1);

            EXPECT_TRUE(driver.execute_step(coarse).advanced);
            EXPECT_EQ(driver.current_step(), 6u);
            EXPECT_EQ(driver.current_parity(), 0);
            EXPECT_EQ(fine.index, 12u);
            EXPECT_EQ(driver.level_clocks()[0].step, 6u);
            EXPECT_EQ(driver.level_clocks()[1].step, 12u);
        }

        domain::BlockDomain single_block_domain(Index block_id, int level, Index nx, Index ny)
        {
            return domain::BlockDomain(block_id, nx, ny, 1, 0, 0, 0, 0, 0, 0, level, true, true,
                                       false);
        }

        std::vector<std::uint8_t> owned_mask_for(const domain::BlockDomain &block_domain,
                                                 const GridSpec &global_grid)
        {
            const domain::GridGeometry global_geometry(global_grid);
            const domain::BlockGeometry geometry(block_domain, global_geometry);
            std::vector<std::uint8_t> owned(static_cast<std::size_t>(block_domain.total_nodes()),
                                            0);
            geometry.for_each_memory_cell(
                [&](const core::LatticeIndex &memory_cell, const core::LatticeIndex &,
                    core::Index node)
                {
                    if (geometry.contains_inner_memory(memory_cell))
                        owned[static_cast<std::size_t>(node)] = 1;
                });
            return owned;
        }

        std::unique_ptr<Block> make_block(const domain::BlockDomain &block_domain,
                                          const GridSpec &global_grid, real_t omega,
                                          std::shared_ptr<Storage> storage)
        {
            typename Engine::grid_t grid;
            grid.nx = static_cast<int>(block_domain.nx());
            grid.ny = static_cast<int>(block_domain.ny());
            grid.nz = static_cast<int>(block_domain.nz());
            grid.periodic = {block_domain.per_x(), block_domain.per_y(), block_domain.per_z()};
            const domain::GridGeometry global_geometry(global_grid);
            grid.transform = domain::BlockGeometry(block_domain, global_geometry).transform();

            std::vector<std::uint8_t> solid(static_cast<std::size_t>(block_domain.total_nodes()),
                                            0);
            std::vector<core::SurfaceData> links;
            auto block = std::make_unique<Block>(block_domain, grid, std::move(solid),
                                                 std::move(links), std::move(storage), omega);
            block->kernel->set_owned_mask(owned_mask_for(block_domain, global_grid));
            block->update_nodes = block->kernel->interior_nodes();
            return block;
        }

        std::unique_ptr<Engine> make_engine(
            const GridSpec &global_grid, const std::vector<communication::MpiBlockInfo> &infos,
            real_t omega, std::unique_ptr<communication::IHaloTransport> transport, bool use_halo)
        {
            std::vector<std::unique_ptr<Block>> blocks;
            std::vector<Block *> pointers;
            blocks.reserve(infos.size());
            pointers.reserve(infos.size());
            for (const communication::MpiBlockInfo &info : infos)
            {
                auto storage = std::make_shared<Storage>(info.block.total_nodes());
                blocks.push_back(make_block(info.block, global_grid, omega, std::move(storage)));
                pointers.push_back(blocks.back().get());
            }
            std::unique_ptr<typename Engine::halo_t> halo;
            if (use_halo)
            {
                auto moment_halo = std::make_unique<Halo>();
                moment_halo->init(pointers, infos, std::move(transport));
                halo = std::move(moment_halo);
            }
            return std::make_unique<Engine>(global_grid, std::move(blocks), std::move(halo), omega);
        }

        GridSpec make_grid(Index nx, Index ny)
        {
            GridSpec grid;
            grid.Nx = nx;
            grid.Ny = ny;
            grid.Nz = 1;
            grid.per_x = true;
            grid.per_y = true;
            grid.per_z = false;
            return grid;
        }

        void fill_smooth(Index global_x, Index global_y, Index nx, Index ny, View &view, Index node)
        {
            const double pi = 3.14159265358979323846;
            const double x = (static_cast<double>(global_x) + 0.5) / static_cast<double>(nx);
            const double y = (static_cast<double>(global_y) + 0.5) / static_cast<double>(ny);
            view.set_rho(node, static_cast<real_t>(
                                   1.0 + 0.1 * std::sin(2.0 * pi * x) * std::sin(2.0 * pi * y) +
                                   0.05 * std::cos(2.0 * pi * x) * std::cos(2.0 * pi * x)));
            view.set_u(node, 0,
                       static_cast<real_t>(0.05 * std::cos(2.0 * pi * x) * std::cos(2.0 * pi * y)));
            view.set_u(node, 1,
                       static_cast<real_t>(0.03 * std::sin(2.0 * pi * x) * std::cos(2.0 * pi * y)));
            for (int component = 0; component < kNp; ++component)
                view.set_pi(node, component, real_t(0));
        }

        void fill_uniform(View &view, real_t rho, real_t ux, real_t uy)
        {
            for (Index node = 0; node < view.num_nodes(); ++node)
            {
                view.set_rho(node, rho);
                view.set_u(node, 0, ux);
                view.set_u(node, 1, uy);
                for (int component = 0; component < kNp; ++component)
                    view.set_pi(node, component, real_t(0));
            }
        }

        struct SingleBlockFixture
        {
            SimulationAssembly assembly;
            std::unique_ptr<Scheme> coarse_scheme;
            std::unique_ptr<Scheme> fine_scheme;
            std::unique_ptr<Sync> sync;

            pipeline::Driver &driver()
            {
                return *assembly.driver;
            }

            explicit SingleBlockFixture(bool smooth_initial)
            {
                assembly.driver = std::make_unique<pipeline::Driver>();
                const GridSpec coarse_grid = make_grid(4, 4);
                const GridSpec fine_grid = make_grid(8, 8);
                assembly.global_domain = coarse_grid;
                assembly.use_mpi = false;

                const domain::BlockDomain coarse_domain = single_block_domain(0, 0, 4, 4);
                const domain::BlockDomain fine_domain = single_block_domain(1, 1, 8, 8);

                auto add_block_state = [&](const domain::BlockDomain &block_domain)
                {
                    auto &state = assembly.blocks.emplace_back();
                    state.nx = block_domain.nx();
                    state.ny = block_domain.ny();
                    state.nz = block_domain.nz();
                    state.per_x = block_domain.per_x();
                    state.per_y = block_domain.per_y();
                    state.per_z = block_domain.per_z();
                    state.distributed = true;
                    state.info.block = block_domain;
                    state.info.owner_rank = 0;
                    state.add_moment_distribution("fluid", LatticeTag::D2Q9, false);
                };
                add_block_state(coarse_domain);
                add_block_state(fine_domain);

                auto make_level_engine = [&](std::size_t block_index,
                                             const domain::BlockDomain &block_domain,
                                             const GridSpec &grid, real_t omega)
                {
                    auto *distribution = assembly.blocks[block_index].find("fluid");
                    auto storage = distribution->moment_state<2>().shared_storage();
                    std::vector<std::unique_ptr<Block>> blocks;
                    blocks.push_back(make_block(block_domain, grid, omega, std::move(storage)));
                    return std::make_unique<Engine>(grid, std::move(blocks), nullptr, omega);
                };

                auto coarse_engine = make_level_engine(0, coarse_domain, coarse_grid, kOmegaCoarse);
                auto fine_engine = make_level_engine(1, fine_domain, fine_grid, kOmegaFine);
                coarse_scheme = std::make_unique<Scheme>(std::move(coarse_engine),
                                                         assembly.driver->perf_registry());
                fine_scheme = std::make_unique<Scheme>(std::move(fine_engine),
                                                       assembly.driver->perf_registry());
                coarse_scheme->set_mpi_enabled(false);
                fine_scheme->set_mpi_enabled(false);

                sync = std::make_unique<Sync>(coarse_scheme->engine(), fine_scheme->engine(),
                                              real_t(0.8), real_t(0.7), false);

                if (smooth_initial)
                {
                    coarse_scheme->engine().initialize(
                        [&](int x, int y, int, View view, Index node)
                        {
                            fill_smooth(static_cast<Index>(x), static_cast<Index>(y), 4, 4, view,
                                        node);
                        });
                    fine_scheme->engine().initialize(
                        [&](int x, int y, int, View view, Index node)
                        {
                            fill_smooth(static_cast<Index>(x), static_cast<Index>(y), 8, 8, view,
                                        node);
                        });
                }
                else
                {
                    coarse_scheme->engine().initialize(
                        [&](int, int, int, View view, Index node)
                        { fill_uniform(view, real_t(1), real_t(0.05), real_t(-0.02)); });
                    fine_scheme->engine().initialize(
                        [&](int, int, int, View view, Index node)
                        { fill_uniform(view, real_t(1), real_t(0.05), real_t(-0.02)); });
                }

                domain::BlockForest forest;
                forest.add_block(std::make_shared<domain::BlockDomain>(coarse_domain));
                forest.add_block(std::make_shared<domain::BlockDomain>(fine_domain));
                assembly.driver->configure_levels(
                    forest, {{0, coarse_scheme.get()}, {1, fine_scheme.get()}},
                    [&] { sync->synchronize(); });
            }
        };

        TEST(TwoLevelStatic, PreservesUniformFlow)
        {
            SingleBlockFixture fixture(false);
            for (int step = 0; step < 4; ++step)
            {
                const pipeline::StepOutcome outcome =
                    fixture.driver().execute_step(*fixture.coarse_scheme);
                ASSERT_TRUE(outcome.advanced);
            }

            auto check = [](Engine &engine, const char *label)
            {
                for (std::size_t block_index = 0; block_index < engine.num_local_blocks();
                     ++block_index)
                {
                    View view = engine.block(static_cast<int>(block_index)).current_view();
                    for (Index node = 0; node < view.num_nodes(); ++node)
                    {
                        EXPECT_NEAR(view.rho(node), 1.0, 1e-12) << label << " node " << node;
                        EXPECT_NEAR(view.u(node, 0), 0.05, 1e-12) << label << " node " << node;
                        EXPECT_NEAR(view.u(node, 1), -0.02, 1e-12) << label << " node " << node;
                        for (int component = 0; component < kNp; ++component)
                            EXPECT_NEAR(view.pi(node, component), 0.0, 1e-12)
                                << label << " node " << node << " component " << component;
                    }
                }
            };
            check(fixture.coarse_scheme->engine(), "coarse");
            check(fixture.fine_scheme->engine(), "fine");
        }

        struct Totals
        {
            double mass = 0;
            std::array<double, 3> momentum{0, 0, 0};
        };

        Totals fine_totals(const Engine &engine)
        {
            Totals totals;
            View view = const_cast<Engine &>(engine).block(0).current_view();
            const double weight = 0.25;
            for (Index node = 0; node < view.num_nodes(); ++node)
            {
                const double rho = static_cast<double>(view.rho(node));
                totals.mass += rho * weight;
                for (int axis = 0; axis < 2; ++axis)
                    totals.momentum[static_cast<std::size_t>(axis)] +=
                        rho * static_cast<double>(view.u(node, axis)) * weight;
            }
            return totals;
        }

        TEST(TwoLevelStatic, ConservesMassAndMomentum)
        {
            SingleBlockFixture fixture(true);
            const Totals before = fine_totals(fixture.fine_scheme->engine());
            for (int step = 0; step < 4; ++step)
            {
                const pipeline::StepOutcome outcome =
                    fixture.driver().execute_step(*fixture.coarse_scheme);
                ASSERT_TRUE(outcome.advanced);
            }
            const Totals after = fine_totals(fixture.fine_scheme->engine());
            EXPECT_NEAR(after.mass, before.mass, 1e-11);
            EXPECT_NEAR(after.momentum[0], before.momentum[0], 1e-11);
            EXPECT_NEAR(after.momentum[1], before.momentum[1], 1e-11);
            EXPECT_GT(std::abs(before.mass - 16.0), 0.0);
        }

        void expect_views_equal(const View &actual, const View &expected, const char *label)
        {
            ASSERT_EQ(actual.num_nodes(), expected.num_nodes()) << label;
            for (Index node = 0; node < expected.num_nodes(); ++node)
            {
                EXPECT_EQ(actual.rho(node), expected.rho(node)) << label << " node " << node;
                for (int axis = 0; axis < 2; ++axis)
                    EXPECT_EQ(actual.u(node, axis), expected.u(node, axis))
                        << label << " node " << node << " axis " << axis;
                for (int component = 0; component < kNp; ++component)
                    EXPECT_EQ(actual.pi(node, component), expected.pi(node, component))
                        << label << " node " << node << " component " << component;
            }
        }

        TEST(TwoLevelStatic, MidRunRestartMatchesUninterrupted)
        {
            SingleBlockFixture reference(true);
            for (int step = 0; step < 4; ++step)
                ASSERT_TRUE(reference.driver().execute_step(*reference.coarse_scheme).advanced);

            SingleBlockFixture writer(true);
            for (int step = 0; step < 2; ++step)
                ASSERT_TRUE(writer.driver().execute_step(*writer.coarse_scheme).advanced);

            std::ostringstream snapshot;
            pipeline::AssemblyCheckpointCodec codec(writer.assembly, writer.driver().current_step(),
                                                    writer.driver().current_parity());
            codec.write(snapshot);
            ASSERT_TRUE(snapshot.good());

            SingleBlockFixture restored(true);
            std::istringstream input(snapshot.str());
            pipeline::AssemblyCheckpointCodec reader(restored.assembly, 0, 0);
            reader.read(input);
            ASSERT_EQ(reader.summary().level_clocks.size(), 2u);
            pipeline::publish_restored_state(restored.assembly, reader.summary());
            EXPECT_EQ(restored.driver().current_step(), 2u);
            ASSERT_EQ(restored.driver().level_clocks().size(), 2u);
            EXPECT_EQ(restored.driver().level_clocks()[0].step, 2u);
            EXPECT_EQ(restored.driver().level_clocks()[1].step, 4u);

            for (int step = 0; step < 2; ++step)
                ASSERT_TRUE(restored.driver().execute_step(*restored.coarse_scheme).advanced);

            expect_views_equal(restored.coarse_scheme->engine().block(0).current_view(),
                               reference.coarse_scheme->engine().block(0).current_view(), "coarse");
            expect_views_equal(restored.fine_scheme->engine().block(0).current_view(),
                               reference.fine_scheme->engine().block(0).current_view(), "fine");
            ASSERT_EQ(restored.driver().level_clocks().size(), 2u);
            EXPECT_EQ(restored.driver().level_clocks()[0].step, 4u);
            EXPECT_EQ(restored.driver().level_clocks()[1].step, 8u);
        }

#ifdef OPENCAL_ENABLE_MPI

        const communication::MpiGuard &ensure_mpi_environment()
        {
            static communication::MpiEnvironment environment;
            return communication::MpiGuard::instance();
        }

        std::vector<communication::MpiBlockInfo> select_local_infos(
            const std::vector<communication::MpiBlockInfo> &all,
            const std::vector<std::vector<Index>> &rank_to_blocks, int rank)
        {
            std::vector<communication::MpiBlockInfo> local;
            for (const Index block_id : rank_to_blocks[static_cast<std::size_t>(rank)])
            {
                for (const auto &info : all)
                {
                    if (info.block.block_id() == block_id)
                    {
                        local.push_back(info);
                        break;
                    }
                }
            }
            return local;
        }

        struct SplitFixture
        {
            GridSpec coarse_grid = make_grid(4, 4);
            GridSpec fine_grid = make_grid(8, 8);
            std::unique_ptr<Engine> coarse_engine;
            std::unique_ptr<Engine> fine_engine;
            std::unique_ptr<Scheme> coarse_scheme;
            std::unique_ptr<Scheme> fine_scheme;
            std::unique_ptr<Sync> sync;
            pipeline::Driver driver;

            SplitFixture(bool distributed, int rank)
            {
                domain::BlockDecompositionSpec coarse_spec;
                coarse_spec.blocks = {1, 2, 1};
                coarse_spec.halo_radius = 1;
                coarse_spec.per_x = true;
                coarse_spec.per_y = true;
                coarse_spec.per_z = false;
                auto coarse_forest =
                    domain::DomainDecomposer::generate_uniform(4, 4, 1, coarse_spec);

                domain::BlockDecompositionSpec fine_spec = coarse_spec;
                auto fine_forest = domain::DomainDecomposer::generate_uniform(8, 8, 1, fine_spec);
                for (const auto &block : fine_forest.blocks())
                    block->set_level(1);

                std::vector<std::vector<Index>> rank_to_blocks;
                if (distributed)
                    rank_to_blocks = {{0}, {1}};
                else
                    rank_to_blocks = {{0, 1}};

                const int local_rank = distributed ? rank : 0;
                const auto all_coarse_infos = communication::HaloTopologyBuilder::build(
                    coarse_forest, rank_to_blocks, LatticeTag::D2Q9);
                const auto all_fine_infos = communication::HaloTopologyBuilder::build(
                    fine_forest, rank_to_blocks, LatticeTag::D2Q9);
                const auto local_coarse_infos =
                    select_local_infos(all_coarse_infos, rank_to_blocks, local_rank);
                const auto local_fine_infos =
                    select_local_infos(all_fine_infos, rank_to_blocks, local_rank);

                std::unique_ptr<communication::IHaloTransport> coarse_transport;
                std::unique_ptr<communication::IHaloTransport> fine_transport;
                if (distributed)
                {
                    coarse_transport = communication::create_transport(local_coarse_infos);
                    fine_transport = communication::create_transport(local_fine_infos);
                }
                else
                {
                    coarse_transport = std::make_unique<communication::IntraRankTransport>();
                    fine_transport = std::make_unique<communication::IntraRankTransport>();
                }
                coarse_engine = make_engine(coarse_grid, local_coarse_infos, kOmegaCoarse,
                                            std::move(coarse_transport), true);
                fine_engine = make_engine(fine_grid, local_fine_infos, kOmegaFine,
                                          std::move(fine_transport), true);

                coarse_scheme =
                    std::make_unique<Scheme>(std::move(coarse_engine), driver.perf_registry());
                fine_scheme =
                    std::make_unique<Scheme>(std::move(fine_engine), driver.perf_registry());
                const bool mpi_enabled =
                    distributed && communication::MpiGuard::instance().enabled();
                coarse_scheme->set_mpi_enabled(mpi_enabled);
                fine_scheme->set_mpi_enabled(mpi_enabled);

                sync = std::make_unique<Sync>(coarse_scheme->engine(), fine_scheme->engine(),
                                              real_t(0.8), real_t(0.7), distributed);

                coarse_scheme->engine().initialize(
                    [&](int x, int y, int, View view, Index node)
                    {
                        fill_smooth(static_cast<Index>(x), static_cast<Index>(y), 4, 4, view, node);
                    });
                fine_scheme->engine().initialize(
                    [&](int x, int y, int, View view, Index node)
                    {
                        fill_smooth(static_cast<Index>(x), static_cast<Index>(y), 8, 8, view, node);
                    });

                domain::BlockForest forest;
                for (const auto &block : coarse_forest.blocks())
                    forest.add_block(std::make_shared<domain::BlockDomain>(*block));
                for (const auto &block : fine_forest.blocks())
                    forest.add_block(std::make_shared<domain::BlockDomain>(*block));
                driver.configure_levels(forest, {{0, coarse_scheme.get()}, {1, fine_scheme.get()}},
                                        [&] { sync->synchronize(); });
            }
        };

        TEST(MpiAmr, TwoLevelMultiRankMatchesLocalReference)
        {
            const auto &mpi = ensure_mpi_environment();
            if (mpi.size() != 2)
                GTEST_SKIP() << "run through mpiexec -n 2";

            SplitFixture distributed(true, mpi.rank());
            SplitFixture reference(false, 0);

            for (int step = 0; step < 4; ++step)
            {
                ASSERT_TRUE(distributed.driver.execute_step(*distributed.coarse_scheme).advanced);
                ASSERT_TRUE(reference.driver.execute_step(*reference.coarse_scheme).advanced);
            }

            auto compare_level =
                [&](Engine &distributed_engine, Engine &reference_engine, const char *label)
            {
                ASSERT_EQ(distributed_engine.num_local_blocks(), 1u);
                Block &distributed_block = distributed_engine.block(0);
                const Index block_id = distributed_block.domain().block_id();
                bool found = false;
                for (std::size_t index = 0; index < reference_engine.num_local_blocks(); ++index)
                {
                    Block &reference_block = reference_engine.block(static_cast<int>(index));
                    if (reference_block.domain().block_id() != block_id)
                        continue;
                    found = true;
                    expect_views_equal(distributed_block.current_view(),
                                       reference_block.current_view(), label);
                }
                EXPECT_TRUE(found) << label << " block " << block_id;
            };
            compare_level(distributed.coarse_scheme->engine(), reference.coarse_scheme->engine(),
                          "coarse");
            compare_level(distributed.fine_scheme->engine(), reference.fine_scheme->engine(),
                          "fine");
            ASSERT_EQ(distributed.driver.level_clocks().size(), 2u);
            EXPECT_EQ(distributed.driver.level_clocks()[0].step, 4u);
            EXPECT_EQ(distributed.driver.level_clocks()[1].step, 8u);
        }

#endif

    } // namespace
} // namespace opencal
