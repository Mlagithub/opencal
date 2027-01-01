#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/domain/field_storage.hpp>
#include <OpenCAL/domain/force_field.hpp>
#include <OpenCAL/domain/index_lists.hpp>
#include <OpenCAL/dynamics/capability_table.hpp>
#include <OpenCAL/dynamics/multi_distribution/thermal/boussinesq_coupling.hpp>
#include <OpenCAL/pipeline/driver.hpp>
#include <OpenCAL/pipeline/interaction_registry.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/representation/pdf/view.hpp>
#include <OpenCAL/scheme/moment_scheme.hpp>

#include <gtest/gtest.h>

#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace opencal
{
    namespace
    {

        using Lattice = core::lattice::D2Q9;

        std::unique_ptr<scheme::HOMEEngine<Lattice>> make_periodic_sim()
        {
            typename scheme::HOMEEngine<Lattice>::grid_t grid{4, 4, 1, {true, true, false}};
            std::vector<std::uint8_t> solid(16, 0);
            std::vector<core::SurfaceData> links;
            auto sim = std::make_unique<scheme::HOMEEngine<Lattice>>(grid, solid, links,
                                                                     core::real_t(1.5));
            sim->initialize(
                [](int, int, int, auto view, core::Index idx)
                {
                    view.set_rho(idx, 1.0);
                    view.set_u(idx, 0, 0.0);
                    view.set_u(idx, 1, 0.0);
                    for (int c = 0; c < opencal::representation::moment::MomentLayout<2>::n_pi; ++c)
                        view.set_pi(idx, c, 0.0);
                });
            return sim;
        }

        TEST(MomentScheme, Schedule)
        {
            typename scheme::HOMEEngine<Lattice>::grid_t grid{2, 1, 1, {false, false, false}};
            std::vector<std::uint8_t> solid(2, 0);
            std::vector<core::SurfaceData> links;

            auto simulation =
                std::make_unique<scheme::HOMEEngine<Lattice>>(grid, solid, links, core::real_t(1));
            pipeline::PerformanceRegistry perf;
            scheme::MomentScheme<Lattice> scheme(std::move(simulation), perf);

            const auto stages = scheme.schedule().stages();
            EXPECT_EQ(stages.size(), 9u);
            if (stages.size() == 9u)
            {
                EXPECT_EQ(stages[0], StepStage::Reconstruct);
                EXPECT_EQ(stages[1], StepStage::Collide);
                EXPECT_EQ(stages[2], StepStage::BeginHalo);
                EXPECT_EQ(stages[3], StepStage::StreamInterior);
                EXPECT_EQ(stages[4], StepStage::EndHalo);
                EXPECT_EQ(stages[5], StepStage::Stream);
                EXPECT_EQ(stages[6], StepStage::ApplyBoundary);
                EXPECT_EQ(stages[7], StepStage::EvaluateMoments);
                EXPECT_EQ(stages[8], StepStage::Swap);
            }
        }

        TEST(MomentScheme, AdvancesParityAndRejectsNonFiniteSwap)
        {
            pipeline::PerformanceRegistry perf;
            scheme::MomentScheme<Lattice> scheme(make_periodic_sim(), perf);
            EXPECT_EQ(scheme.step_index(), 0u);
            EXPECT_EQ(scheme.current_parity(), 0);
            EXPECT_TRUE(scheme.step_completed());

            pipeline::Driver driver;
            driver.execute_step(scheme);
            EXPECT_TRUE(scheme.step_completed());
            EXPECT_EQ(scheme.step_index(), 1u);
            EXPECT_EQ(scheme.current_parity(), 1);

            // Corrupt next layer before Swap and confirm the step is rejected without
            // advancing step_index() or flipping the buffer parity.
            scheme.execute(StepStage::Reconstruct, core::StepContext{1, scheme.step_index()});
            scheme.engine().next_view().set_rho(0, std::numeric_limits<core::real_t>::quiet_NaN());
            scheme.execute(StepStage::Swap, core::StepContext{1, scheme.step_index()});

            EXPECT_FALSE(scheme.step_completed());
            EXPECT_EQ(scheme.step_index(), 1u);
            EXPECT_EQ(scheme.current_parity(), 1);
            EXPECT_EQ(scheme.last_error_mask(), dynamics::relaxation::ERR_NAN_DENSITY);
        }

        namespace
        {

            /// Sweep that records when it runs; optionally observes engine state.
            struct RecordingSweep final : core::ISweep
            {
                std::string label;
                std::vector<std::string> *order = nullptr;
                std::function<void()> on_execute;

                void execute(const core::StepContext & /*context*/) override
                {
                    if (order)
                        order->push_back(label);
                    if (on_execute)
                        on_execute();
                }
            };

        } // namespace

        TEST(MomentScheme, SweepHostMapsWrappedPhasesInOrder)
        {
            auto sim = make_periodic_sim();
            pipeline::PerformanceRegistry perf;
            // A non-equilibrium Pi makes the fused collision pass observable, so the
            // test can prove the core update ran between the pre and boundary buckets.
            for (auto view : {sim->current_view(), sim->next_view()})
            {
                for (core::Index n = 0; n < 16; ++n)
                    for (int c = 0; c < 3; ++c)
                        view.set_pi(n, c, 0.1);
            }
            scheme::MomentScheme<Lattice> scheme(std::move(sim), perf);

            std::vector<std::string> order;
            core::real_t pre_pi = 0;
            core::real_t boundary_pi = 0;

            auto pre = std::make_shared<RecordingSweep>();
            pre->label = "pre";
            pre->order = &order;
            pre->on_execute = [&] { pre_pi = scheme.engine().next_view().pi(0, 0); };

            auto boundary = std::make_shared<RecordingSweep>();
            boundary->label = "boundary";
            boundary->order = &order;
            boundary->on_execute = [&] { boundary_pi = scheme.engine().next_view().pi(0, 0); };

            auto inner = std::make_shared<RecordingSweep>();
            inner->label = "inner";
            inner->order = &order;

            auto outer = std::make_shared<RecordingSweep>();
            outer->label = "outer";
            outer->order = &order;

            auto post = std::make_shared<RecordingSweep>();
            post->label = "post";
            post->order = &order;

            EXPECT_TRUE(scheme.add_sweep(SweepPhase::PreCollision, pre, "pre"));
            EXPECT_TRUE(scheme.add_sweep(SweepPhase::InnerCollision, inner, "inner"));
            EXPECT_TRUE(scheme.add_sweep(SweepPhase::OuterCollision, outer, "outer"));
            EXPECT_TRUE(scheme.add_sweep(SweepPhase::Boundary, boundary, "boundary"));
            EXPECT_TRUE(scheme.add_sweep(SweepPhase::PostCollision, post, "post"));
            EXPECT_FALSE(scheme.add_sweep(SweepPhase::PreCollision, nullptr));
            EXPECT_FALSE(
                scheme.add_sweep(static_cast<SweepPhase>(99), std::make_shared<RecordingSweep>()));

            auto has_label = [](const auto &sweeps, const std::string &label)
            {
                for (const auto &entry : sweeps)
                    if (entry.label == label)
                        return true;
                return false;
            };
            EXPECT_TRUE(has_label(scheme.sweeps_for(SweepPhase::InnerCollision), "moment:collide"));
            EXPECT_TRUE(
                has_label(scheme.sweeps_for(SweepPhase::InteriorStream), "moment:gather_interior"));
            EXPECT_TRUE(has_label(scheme.sweeps_for(SweepPhase::OuterCollision), "moment:gather"));
            EXPECT_TRUE(has_label(scheme.sweeps_for(SweepPhase::Boundary), "moment:cut_link_wall"));
            EXPECT_TRUE(
                has_label(scheme.sweeps_for(SweepPhase::PostCollision), "moment:state_finite"));

            pipeline::Driver driver;
            driver.execute_step(scheme);

            const std::vector<std::string> expected{"pre", "inner", "outer", "boundary", "post"};
            EXPECT_EQ(order, expected);

            // Collision/gather rewrote the next layer between the first two buckets.
            EXPECT_NE(pre_pi, boundary_pi);
            EXPECT_EQ(scheme.step_index(), 1u);
        }

        TEST(MomentScheme, BoussinesqCouplingDrivesTwoDimensionalFlow)
        {
            constexpr int nx = 8;
            constexpr int ny = 6;
            const core::Index nodes = static_cast<core::Index>(nx) * ny;
            typename scheme::HOMEEngine<Lattice>::grid_t grid{nx, ny, 1, {true, true, false}};
            std::vector<std::uint8_t> solid(nodes, 0);
            std::vector<core::SurfaceData> links;
            auto engine = std::make_unique<scheme::HOMEEngine<Lattice>>(grid, solid, links,
                                                                        core::real_t(1.5));
            engine->initialize(
                [](int, int, int, auto view, core::Index idx)
                {
                    view.set_rho(idx, 1.0);
                    view.set_u(idx, 0, 0.0);
                    view.set_u(idx, 1, 0.0);
                    for (int c = 0; c < opencal::representation::moment::MomentLayout<2>::n_pi; ++c)
                        view.set_pi(idx, c, 0.0);
                });

            auto force_storage = std::make_shared<domain::FieldStorage>(nodes, 3);
            domain::ForceView force_view(*force_storage, nx, ny, 1, true, true, false);
            engine->set_force_field(0, force_view);

            auto temperature_storage = std::make_shared<domain::FieldStorage>(nodes, 1);
            representation::pdf::ScalarView temperature(*temperature_storage, nx, ny, 1, true, true,
                                                        false);
            for (core::Index node = 0; node < nodes; ++node)
            {
                const int row = static_cast<int>(node) / nx;
                temperature(node) = core::real_t(0.5) + core::real_t(0.1) * row;
            }

            SimulationAssembly assembly;
            assembly.blocks.emplace_back();
            auto &block = assembly.blocks.back();
            block.nx = nx;
            block.ny = ny;
            block.nz = 1;
            block.per_x = true;
            block.per_y = true;
            block.per_z = false;

            auto &target = block.distributions.emplace_back();
            target.name = "fluid";
            target.lattice_tag = LatticeTag::D2Q9;
            target.representation = RepresentationKind::Moment;
            target.has_macro_fields = true;
            target.has_force_field = true;
            target.force_storage = force_storage;
            target.force_view.emplace(force_view);

            auto &source = block.distributions.emplace_back();
            source.name = "temperature";
            source.lattice_tag = LatticeTag::D2Q9;
            source.representation = RepresentationKind::Pdf;
            source.has_macro_fields = false;
            source.has_force_field = false;
            source.scalar_storages.push_back(temperature_storage);
            source.scalar_views.emplace("temperature", temperature);

            auto index_lists = std::make_shared<domain::IndexLists>();
            for (core::Index node = 0; node < nodes; ++node)
                index_lists->add_node(node, NodeFlag::FLUID);
            block.index_lists = index_lists;

            pipeline::PerformanceRegistry perf;
            auto moment_scheme =
                std::make_shared<scheme::MomentScheme<Lattice>>(std::move(engine), perf);
            const CouplingSpec coupling = BoussinesqCoupling{1, 0, 0.02, 0.5, 1};
            apply_interactions(assembly, *moment_scheme, {coupling}, BackendKind::CpuSerial);

            pipeline::Driver driver;
            for (int step = 0; step < 5; ++step)
            {
                const auto outcome = driver.execute_step(*moment_scheme);
                ASSERT_TRUE(outcome.advanced);
            }

            auto view = moment_scheme->engine().current_view();
            double max_vertical_speed = 0.0;
            for (core::Index node = 0; node < nodes; ++node)
                max_vertical_speed =
                    std::max(max_vertical_speed, std::abs(static_cast<double>(view.u(node, 1))));
            EXPECT_GT(max_vertical_speed, 0.0);
            EXPECT_EQ(moment_scheme->step_index(), 5u);
            EXPECT_EQ(moment_scheme->last_error_mask(), 0u);
        }

        TEST(MomentScheme, RejectsUnsupportedCouplingCombinations)
        {
            using dynamics::CouplingKind;
            using dynamics::validate_coupling;

            EXPECT_NO_THROW(validate_coupling(RepresentationKind::Moment, CouplingKind::Boussinesq,
                                              BackendKind::CpuSerial));

            auto rejection =
                [](RepresentationKind representation, CouplingKind kind, BackendKind backend)
            {
                try
                {
                    validate_coupling(representation, kind, backend);
                }
                catch (const std::invalid_argument &error)
                {
                    return std::string(error.what());
                }
                return std::string();
            };

            const std::string pseudo = rejection(
                RepresentationKind::Moment, CouplingKind::Pseudopotential, BackendKind::CpuSerial);
            EXPECT_NE(pseudo.find("Physics.Coupling"), std::string::npos) << pseudo;
            EXPECT_NE(pseudo.find("Moment"), std::string::npos) << pseudo;
            EXPECT_NE(pseudo.find("Shan-Chen"), std::string::npos) << pseudo;

            const std::string phase = rejection(RepresentationKind::Moment,
                                                CouplingKind::PhaseField, BackendKind::CpuSerial);
            EXPECT_NE(phase.find("Physics.Coupling"), std::string::npos) << phase;
            EXPECT_NE(phase.find("Moment"), std::string::npos) << phase;
            EXPECT_NE(phase.find("phase-field"), std::string::npos) << phase;

            const std::string device =
                rejection(RepresentationKind::Moment, CouplingKind::Boussinesq, BackendKind::Cuda);
            EXPECT_NE(device.find("Physics.Coupling"), std::string::npos) << device;
            EXPECT_NE(device.find("Cuda"), std::string::npos) << device;
            EXPECT_NE(device.find("body force"), std::string::npos) << device;
        }

    } // namespace
} // namespace opencal
