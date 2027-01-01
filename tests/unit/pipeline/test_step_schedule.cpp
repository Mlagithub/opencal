#include <OpenCAL/interfaces/IStepScheme.hpp>
#include <OpenCAL/assembly/driver.hpp>
#include <OpenCAL/pipeline/tile_scheduler.hpp>
#include <OpenCAL/scheme/pdf_scheme.hpp>

#include <gtest/gtest.h>

#include <atomic>
#include <memory>
#include <string>
#include <vector>

namespace opencal
{
    namespace
    {

        struct RecordingScheme : core::IStepScheme
        {
            core::StepSchedule schedule_{StepStage::Reconstruct, StepStage::Update,
                                         StepStage::Swap};
            std::vector<StepStage> seen;
            core::Index index = 0;
            int parity = 0;
            bool committed = true;

            const core::StepSchedule &schedule() const override
            {
                return schedule_;
            }
            void execute(StepStage stage, const core::StepContext & /*context*/) override
            {
                seen.push_back(stage);
                if (stage == StepStage::Swap)
                {
                    ++index;
                    parity = 1 - parity;
                }
            }
            bool step_completed() const override
            {
                return committed;
            }
            core::Index step_index() const override
            {
                return index;
            }
            int current_parity() const override
            {
                return parity;
            }
        };

        struct RecordingSweep final : core::ISweep
        {
            std::vector<std::string> *order = nullptr;
            const char *name = "";

            void execute(const core::StepContext & /*context*/) override
            {
                if (order)
                    order->push_back(name);
            }
        };

        TEST(StepSchedule, PdfSchemeDefaultOrder)
        {
            pipeline::PerformanceRegistry registry;
            scheme::PdfScheme pdf(registry);
            const auto stages = pdf.schedule().stages();

            EXPECT_EQ(stages.size(), 8u);
            if (stages.size() == 8u)
            {
                EXPECT_EQ(stages[0], StepStage::Reconstruct);
                EXPECT_EQ(stages[1], StepStage::BeginHalo);
                EXPECT_EQ(stages[2], StepStage::InnerCollision);
                EXPECT_EQ(stages[3], StepStage::EndHalo);
                EXPECT_EQ(stages[4], StepStage::ApplyBoundary);
                EXPECT_EQ(stages[5], StepStage::OuterCollision);
                EXPECT_EQ(stages[6], StepStage::EvaluateMoments);
                EXPECT_EQ(stages[7], StepStage::Swap);
            }
        }

        TEST(StepSchedule, PdfSchemeOverlapsInnerCollisionWithHalo)
        {
            pipeline::PerformanceRegistry registry;
            scheme::PdfScheme pdf(registry);

            std::vector<std::string> order;
            int begin_parity = -1;
            pdf.set_halo_exchange(
                [&](int parity)
                {
                    begin_parity = parity;
                    order.push_back("begin");
                },
                [&]() { order.push_back("end"); });

            auto add = [&](SweepPhase phase, const char *name)
            {
                auto sweep = std::make_shared<RecordingSweep>();
                sweep->order = &order;
                sweep->name = name;
                ASSERT_TRUE(pdf.add_sweep(phase, sweep, name));
            };
            add(SweepPhase::InnerCollision, "inner");
            add(SweepPhase::Boundary, "boundary");
            add(SweepPhase::OuterCollision, "outer");
            add(SweepPhase::PostCollision, "post");

            pipeline::Driver driver;
            driver.execute_step(pdf);

            const std::vector<std::string> expected{"begin",    "inner", "end",
                                                    "boundary", "outer", "post"};
            EXPECT_EQ(order, expected);
            EXPECT_EQ(begin_parity, 0);
        }

        TEST(StepSchedule, PdfSchemeHaloStagesAreNoOpsWithoutCallbacks)
        {
            pipeline::PerformanceRegistry registry;
            scheme::PdfScheme pdf(registry);

            pipeline::Driver driver;
            auto outcome = driver.execute_step(pdf);
            EXPECT_TRUE(outcome.advanced);
            EXPECT_EQ(driver.current_step(), 1u);
            EXPECT_EQ(driver.current_parity(), 1);
        }

        TEST(StepSchedule, CanOverride)
        {
            pipeline::PerformanceRegistry registry;
            scheme::PdfScheme pdf(registry);
            pdf.set_schedule({StepStage::Update, StepStage::Swap});

            const auto stages = pdf.schedule().stages();
            EXPECT_EQ(stages.size(), 2u);
            if (stages.size() == 2u)
            {
                EXPECT_EQ(stages[0], StepStage::Update);
                EXPECT_EQ(stages[1], StepStage::Swap);
            }
        }

        TEST(StepSchedule, DriverExecutesDeclaredOrder)
        {
            // The driver must obtain the order from the scheme, not from a local list.
            RecordingScheme scheme;
            pipeline::Driver driver;
            driver.execute_step(scheme);

            EXPECT_EQ(scheme.seen.size(), 3u);
            if (scheme.seen.size() == 3u)
            {
                EXPECT_EQ(scheme.seen[0], StepStage::Reconstruct);
                EXPECT_EQ(scheme.seen[1], StepStage::Update);
                EXPECT_EQ(scheme.seen[2], StepStage::Swap);
            }
        }

        TEST(StepSchedule, DriverMirrorsSchemeCounter)
        {
            RecordingScheme scheme;
            pipeline::Driver driver;

            auto first = driver.execute_step(scheme);
            EXPECT_TRUE(first.advanced);
            EXPECT_EQ(first.reason, StopReason::None);
            EXPECT_FALSE(first.terminal());
            EXPECT_EQ(first.status, RunStatus::Completed);
            EXPECT_EQ(driver.current_step(), 1u);
            EXPECT_EQ(driver.current_parity(), 1);

            // A scheme that rejects the Swap must not publish a step.
            scheme.committed = false;
            auto rejected = driver.execute_step(scheme);
            EXPECT_FALSE(rejected.advanced);
            EXPECT_TRUE(rejected.terminal());
            EXPECT_EQ(rejected.status, RunStatus::StepRejected);
            EXPECT_EQ(driver.current_step(), 1u);
        }

        TEST(StepSchedule, DriverEvaluatesStopConditions)
        {
            RecordingScheme scheme;
            pipeline::Driver driver;

            bool converged = false;
            driver.set_stop_conditions([&] { return converged; }, [] { return false; });

            EXPECT_EQ(driver.execute_step(scheme).reason, StopReason::None);

            converged = true;
            auto outcome = driver.execute_step(scheme);
            EXPECT_TRUE(outcome.advanced);
            EXPECT_EQ(outcome.reason, StopReason::Converged);
            EXPECT_TRUE(outcome.terminal());
            EXPECT_EQ(outcome.status, RunStatus::Converged);

            // The stop reason and the terminal status must agree; the driver is
            // the single source both the facade and the CLI read.
            bool diverged = false;
            driver.set_stop_conditions([] { return false; }, [&] { return diverged; });
            diverged = true;
            auto diverged_outcome = driver.execute_step(scheme);
            EXPECT_EQ(diverged_outcome.reason, StopReason::Diverged);
            EXPECT_EQ(diverged_outcome.status, RunStatus::Diverged);
        }

        TEST(StepSchedule, PdfSchemeIsAStepScheme)
        {
            pipeline::PerformanceRegistry registry;
            scheme::PdfScheme pdf(registry);
            core::IStepScheme &scheme = pdf;
            EXPECT_EQ(scheme.schedule().size(), pdf.schedule().size());
        }

        TEST(StepSchedule, TileSchedulerPartitionsFullRangeWithTail)
        {
            pipeline::TileScheduler scheduler(4);
            EXPECT_EQ(scheduler.tile_count(0), 0u);
            EXPECT_EQ(scheduler.tile_count(10), 3u);

            std::vector<std::pair<core::Index, core::Index>> tiles;
            scheduler.for_each_tile(10, [&](const core::TileRange &tile)
                                    { tiles.emplace_back(tile.begin, tile.end); });
            ASSERT_EQ(tiles.size(), 3u);
            EXPECT_EQ(tiles[0], (std::pair<core::Index, core::Index>{0, 4}));
            EXPECT_EQ(tiles[1], (std::pair<core::Index, core::Index>{4, 8}));
            EXPECT_EQ(tiles[2], (std::pair<core::Index, core::Index>{8, 10}));

            const std::vector<core::Index> nodes{10, 20, 30, 40, 50};
            const core::span<const core::Index> all(nodes.data(), nodes.size());
            EXPECT_EQ(core::TileRange{}.slice(all).size(), 5u);
            const auto sliced = core::TileRange{1, 4}.slice(all);
            ASSERT_EQ(sliced.size(), 3u);
            EXPECT_EQ(sliced[0], 20u);
            EXPECT_EQ(sliced[2], 40u);
        }

        TEST(StepSchedule, SweepSchedulerForwardsStepContextAndRespectsDependencyGroups)
        {
            struct ContextSweep final : core::ISweep
            {
                std::atomic<int> *counter = nullptr;
                int *recorded_value = nullptr;
                core::StepContext last{};

                void execute(const core::StepContext &context) override
                {
                    last = context;
                    if (counter && recorded_value)
                        *recorded_value = counter->fetch_add(1, std::memory_order_relaxed);
                }
            };

            pipeline::PerformanceRegistry registry;
            pipeline::SweepScheduler scheduler(registry);

            std::atomic<int> counter{0};
            int first_order = -1;
            int group_a_order = -1;
            int group_b_order = -1;
            int final_order = -1;

            auto first = std::make_shared<ContextSweep>();
            first->counter = &counter;
            first->recorded_value = &first_order;
            auto group_a = std::make_shared<ContextSweep>();
            group_a->counter = &counter;
            group_a->recorded_value = &group_a_order;
            auto group_b = std::make_shared<ContextSweep>();
            group_b->counter = &counter;
            group_b->recorded_value = &group_b_order;
            auto final = std::make_shared<ContextSweep>();
            final->counter = &counter;
            final->recorded_value = &final_order;

            ASSERT_TRUE(scheduler.add_sweep(SweepPhase::InnerCollision, first, "first", 0));
            ASSERT_TRUE(scheduler.add_sweep(SweepPhase::InnerCollision, group_a, "group_a", 1));
            ASSERT_TRUE(scheduler.add_sweep(SweepPhase::InnerCollision, group_b, "group_b", 1));
            ASSERT_TRUE(scheduler.add_sweep(SweepPhase::InnerCollision, final, "final", 0));

            const core::StepContext expected{1, 42, 2, core::TileRange{8, 16}};
            scheduler.execute(StepStage::InnerCollision, expected);

            EXPECT_EQ(first_order, 0);
            EXPECT_EQ(group_a_order + group_b_order, 1 + 2);
            EXPECT_EQ(final_order, 3);
            EXPECT_EQ(group_a->last.parity, 1);
            EXPECT_EQ(group_a->last.step, 42u);
            EXPECT_EQ(group_a->last.level, 2);
            EXPECT_EQ(group_a->last.tile.begin, 8u);
            EXPECT_EQ(group_a->last.tile.end, 16u);
            EXPECT_EQ(registry.sweeps().size(), 4u);
        }

    } // namespace
} // namespace opencal
