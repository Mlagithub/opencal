#include <OpenCAL/boundaries/boundary_constraint.hpp>
#include <OpenCAL/boundaries/boundary_kind.hpp>
#include <OpenCAL/boundaries/moment/moment_boundary_condition.hpp>
#include <OpenCAL/boundaries/pdf/pdf_boundary_projector.hpp>
#include <OpenCAL/boundaries/zone_boundary.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/domain/field_storage.hpp>
#include <OpenCAL/interfaces/IBoundaryCondition.hpp>
#include <OpenCAL/pipeline/sweeps.hpp>
#include <OpenCAL/representation/moment/storage.hpp>
#include <OpenCAL/representation/pdf/view.hpp>

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

#include "test_tolerances.hpp"

namespace opencal
{
    namespace
    {

        struct CountingCondition final : core::IBoundaryCondition<core::BoundaryContext>
        {
            int calls = 0;
            int parity = -1;
            StepStage last = StepStage::Update;

            void apply(StepStage stage, const core::BoundaryContext &context) override
            {
                if (stage != StepStage::ApplyBoundary)
                    return;
                ++calls;
                parity = context.parity;
                last = stage;
            }
        };

        TEST(BoundaryCondition, NameCatalogueResolvesAliasesToTheSameKind)
        {
            // A zone name has exactly one meaning: an alternate spelling must land on
            // the canonical kind, otherwise two code paths can interpret one name
            // differently.
            using namespace opencal::boundaries;

            EXPECT_EQ(parse_boundary_kind("ConvectiveOutlet"), BoundaryKind::ConvectiveOutlet);
            EXPECT_EQ(parse_boundary_kind("ConvectiveOutflow"), BoundaryKind::ConvectiveOutlet);

            EXPECT_EQ(parse_boundary_kind("PressureOutlet"), BoundaryKind::PressureOutlet);
            EXPECT_EQ(parse_boundary_kind("Pressure_AntiBB"), BoundaryKind::PressureOutlet);

            EXPECT_EQ(parse_boundary_kind("VelocityInlet"), BoundaryKind::VelocityInlet);
            EXPECT_EQ(parse_boundary_kind("VelocityInlet_NEE"), BoundaryKind::NeeVelocityInlet);

            EXPECT_STREQ(boundary_kind_name(BoundaryKind::ConvectiveOutlet), "ConvectiveOutlet");

            // No implementation exists for this spelling, so it must be rejected rather
            // than silently mapped onto an outlet.
            EXPECT_THROW(parse_boundary_kind("PressureInlet"), std::invalid_argument);
        }

        TEST(BoundaryCondition, DistributionSweepUsesGenericCondition)
        {
            auto condition = std::make_unique<CountingCondition>();
            auto *raw = condition.get();
            pipeline::BoundarySweep sweep(std::move(condition));

            sweep.execute(core::StepContext{1, 0});

            EXPECT_EQ(raw->calls, 1);
            EXPECT_EQ(raw->parity, 1);
            EXPECT_EQ(raw->last, StepStage::ApplyBoundary);
        }

        TEST(BoundaryCondition, DistributionConditionOnlyFiresOnApplyStage)
        {
            CountingCondition condition;

            condition.apply(StepStage::Reconstruct, core::BoundaryContext{1});
            EXPECT_EQ(condition.calls, 0);

            condition.apply(StepStage::ApplyBoundary, core::BoundaryContext{1});
            EXPECT_EQ(condition.calls, 1);
            EXPECT_EQ(condition.parity, 1);
        }

        TEST(BoundaryCondition, ZeroGradientOutletStepsInward)
        {
            using L = core::lattice::D2Q9;
            const core::Index nx = 4, ny = 2;
            const core::Index nodes = nx * ny;
            domain::FieldStorage storage(nodes, L::Q);
            representation::pdf::PdfView<L> pdfs(storage, nx, ny, 1);
            domain::FlagField flags(nodes);

            const core::Index wall = 0;  // x = 0
            const core::Index donor = 1; // x = 1, the interior neighbour
            for (core::Index idx = 0; idx < nodes; ++idx)
                for (int i = 0; i < L::Q; ++i)
                    pdfs.f(idx, i, 0) = 0.0;
            for (int i = 0; i < L::Q; ++i)
                pdfs.f(donor, i, 0) = 100.0 + i;

            boundaries::BoundarySpec spec;
            spec.kind = BoundaryKind::ZeroGradientOutlet;
            spec.axis = 0;
            spec.wall_dir = 1;
            spec.patch.push_back({wall, 0, false});
            const boundaries::BoundaryConstraint constraint =
                boundaries::make_boundary_constraint(spec);
            std::vector<core::real_t> rho(nodes), ux(nodes), uy(nodes), uz(nodes);
            representation::pdf::MacroView macro(rho.data(), ux.data(), uy.data(), uz.data(), nodes,
                                                 nx, ny, 1, false, false, false);
            boundaries::pdf::PdfBoundaryContext<L> ctx{representation::pdf::PdfStateLayer<L>(pdfs),
                                                       macro,
                                                       flags,
                                                       nx,
                                                       ny,
                                                       1,
                                                       0,
                                                       0,
                                                       nullptr};
            boundaries::pdf::project_pdf_boundary(constraint, ctx);

            for (int i = 0; i < L::Q; ++i)
                EXPECT_DOUBLE_EQ(pdfs.f(wall, i, 0), pdfs.f(donor, i, 0));
        }

        TEST(BoundaryCondition, MomentConditionMapsStagesToHooks)
        {
            using D = opencal::representation::moment::MomentStorage<2, opencal::core::real_t,
                                                                     opencal::core::real_t>;
            using Context = boundaries::moment::BoundaryContext<2, opencal::core::real_t,
                                                                opencal::core::real_t>;
            using Adapter = boundaries::moment::MomentBoundaryCondition<2, opencal::core::real_t,
                                                                        opencal::core::real_t>;
            using Base = core::IBoundaryCondition<Context>;

            static_assert(std::is_base_of_v<Base, Adapter>);

            D storage(4);
            auto cur = opencal::representation::moment::MomentView<2, opencal::core::real_t,
                                                                   opencal::core::real_t>(
                storage.current());
            auto nxt =
                opencal::representation::moment::MomentView<2, opencal::core::real_t,
                                                            opencal::core::real_t>(storage.next());
            for (core::Index node = 0; node < 4; ++node)
            {
                cur.set_rho(node, 1.0);
                cur.set_u(node, 0, 0.0);
                cur.set_u(node, 1, 0.0);
                nxt.set_rho(node, 1.0);
                nxt.set_u(node, 0, 0.0);
                nxt.set_u(node, 1, 0.0);
                for (int c = 0; c < 3; ++c)
                    nxt.set_pi(node, c, 0.0);
            }
            Context context{cur, nxt, core::real_t(1), core::real_t(1.9), 0};

            boundaries::BoundarySpec spec;
            spec.kind = BoundaryKind::VelocityInlet;
            spec.rho = 1.2;
            spec.velocity = {0.3, -0.2, 0.0};
            spec.patch.push_back({1, 0, false});
            Adapter condition(boundaries::make_boundary_constraint(spec));
            Base &base = condition;

            auto read_next = [&]()
            {
                return opencal::representation::moment::MomentView<2, opencal::core::real_t,
                                                                   opencal::core::real_t>(
                    storage.next());
            };
            base.apply(StepStage::Reconstruct, context);
            EXPECT_EQ(read_next().rho(1), core::real_t(1.0));
            base.apply(StepStage::ApplyBoundary, context);
            EXPECT_EQ(read_next().rho(1), core::real_t(1.2));
            base.apply(StepStage::Update, context);
            EXPECT_EQ(read_next().rho(1), core::real_t(1.2));
        }

        TEST(BoundaryCondition, ZonePatchSharesDonorRules)
        {
            // The shared builder fills a donor only when the step stays in the grid,
            // so both representations get the same patch geometry.
            preprocessing::ZoneDescriptor zone;
            zone.wall_axis = 0;
            zone.wall_dir = 1;

            const std::vector<core::Index> nodes{0, 3, 5};
            const auto patch = boundaries::patch_from_zone(
                zone, core::span<const core::Index>(nodes.data(), nodes.size()), 4, 2, 1, 2);

            EXPECT_EQ(patch.size(), 3u);
            EXPECT_TRUE(patch[0].has_donor);
            EXPECT_EQ(patch[0].donor, 1u);
            EXPECT_FALSE(patch[1].has_donor); // x == nx-1, no interior step
            EXPECT_TRUE(patch[2].has_donor);
            EXPECT_EQ(patch[2].donor, 6u); // x == 1

            zone.wall_dir = 0; // invalid direction
            const auto clamped = boundaries::patch_from_zone(
                zone, core::span<const core::Index>(nodes.data(), nodes.size()), 4, 2, 1, 2);
            for (const auto &node : clamped)
                EXPECT_FALSE(node.has_donor);

            const auto spec = boundaries::make_boundary_spec(
                zone, core::span<const core::Index>(nodes.data(), nodes.size()), 4, 2, 1, 2, 7);
            EXPECT_EQ(spec.zone_id, 7);
            EXPECT_EQ(spec.patch.size(), 3u);
        }

        TEST(BoundaryCondition, InletProfileSpansPatchAndKeepsMean)
        {
            // 剖面范围取 patch 在剖面轴上的跨度：两端接近 0、中心 1.5 倍，
            // 平均系数回到 1，这样 zone 里的 velocity 仍然是平均入口速度。
            preprocessing::InletProfile profile;
            profile.kind = "parabolic";
            profile.axis = 1;

            const core::Index nx = 4, ny = 9;
            std::vector<core::Index> nodes;
            for (core::Index y = 0; y < ny; ++y)
                nodes.push_back(y * nx); // x = 0 的整条入口

            const core::span<const core::Index> span(nodes.data(), nodes.size());
            const auto factors = boundaries::inlet_profile_factors(profile, span, nx, ny, 1, 2);
            EXPECT_EQ(factors.size(), nodes.size());
            if (factors.size() != nodes.size())
                return;

            const core::real_t expected_end = 6.0 * (0.5 / 9.0) * (1.0 - 0.5 / 9.0);
            EXPECT_NEAR(factors.front(), expected_end, kTestTolerance);
            EXPECT_NEAR(factors.back(), expected_end, kTestTolerance);
            EXPECT_NEAR(factors[4], 1.5, kTestTolerance);

            core::real_t sum = 0;
            for (const auto factor : factors)
                sum += factor;
            EXPECT_NEAR(sum / static_cast<core::real_t>(factors.size()), 1.0, 0.01);

            // 均匀入口：没有系数，条件继续用 zone 的单一速度。
            preprocessing::InletProfile uniform;
            EXPECT_TRUE(boundaries::inlet_profile_factors(uniform, span, nx, ny, 1, 2).empty());

            // make_boundary_spec 把系数展开成逐节点速度，与 patch 同序。
            preprocessing::ZoneDescriptor zone;
            zone.velocity = {0.05, 0.0, 0.0};
            zone.profile = profile;
            const auto spec = boundaries::make_boundary_spec(zone, span, nx, ny, 1, 2, 3);
            EXPECT_EQ(spec.node_velocity.size(), spec.patch.size());
            if (spec.node_velocity.size() != spec.patch.size())
                return;
            EXPECT_NEAR(spec.node_velocity[4][0], 0.075, kTestTolerance);
            EXPECT_NEAR(spec.node_velocity[0][0], 0.05 * expected_end, kTestTolerance);
        }

    } // namespace
} // namespace opencal
