#include <OpenCAL/interfaces/IStepScheme.hpp>
#include <OpenCAL/pipeline/driver.hpp>
#include <OpenCAL/scheme/pdf_scheme.hpp>

#include <gtest/gtest.h>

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
            void execute(StepStage stage, core::span<const core::Index> /*nodes*/,
                         int /*p*/) override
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

            void execute(int /*parity*/, core::Index /*step*/) override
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

    } // namespace
} // namespace opencal
