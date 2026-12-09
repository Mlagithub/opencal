#include <gtest/gtest.h>

#include <OpenCAL/interfaces/IStepScheme.hpp>
#include <OpenCAL/pipeline/driver.hpp>
#include <OpenCAL/scheme/pdf_scheme.hpp>

#include <vector>

namespace opencal {
namespace {

struct RecordingScheme : core::IStepScheme {
    core::StepSchedule schedule_{
        StepStage::Reconstruct,
        StepStage::Update,
        StepStage::Swap};
    std::vector<StepStage> seen;
    core::Index index = 0;
    int parity = 0;
    bool committed = true;

    const core::StepSchedule& schedule() const override { return schedule_; }
    void execute(StepStage stage,
                 core::span<const core::Index> /*nodes*/,
                 int /*p*/) override {
        seen.push_back(stage);
        if (stage == StepStage::Swap) {
            ++index;
            parity = 1 - parity;
        }
    }
    bool step_completed() const override { return committed; }
    core::Index step_index() const override { return index; }
    int current_parity() const override { return parity; }
};

TEST(StepSchedule, PdfSchemeDefaultOrder) {
    pipeline::PerformanceRegistry registry;
    scheme::PdfScheme pdf(registry);
    const auto stages = pdf.schedule().stages();

    EXPECT_EQ(stages.size(), 6u);
    if (stages.size() == 6u) {
        EXPECT_EQ(stages[0], StepStage::Reconstruct);
        EXPECT_EQ(stages[1], StepStage::ExchangeHalo);
        EXPECT_EQ(stages[2], StepStage::ApplyBoundary);
        EXPECT_EQ(stages[3], StepStage::Update);
        EXPECT_EQ(stages[4], StepStage::EvaluateMoments);
        EXPECT_EQ(stages[5], StepStage::Swap);
    }
}

TEST(StepSchedule, CanOverride) {
    pipeline::PerformanceRegistry registry;
    scheme::PdfScheme pdf(registry);
    pdf.set_schedule({StepStage::Update, StepStage::Swap});

    const auto stages = pdf.schedule().stages();
    EXPECT_EQ(stages.size(), 2u);
    if (stages.size() == 2u) {
        EXPECT_EQ(stages[0], StepStage::Update);
        EXPECT_EQ(stages[1], StepStage::Swap);
    }
}

TEST(StepSchedule, DriverExecutesDeclaredOrder) {
    // The driver must obtain the order from the scheme, not from a local list.
    RecordingScheme scheme;
    pipeline::Driver driver;
    driver.execute_step(scheme);

    EXPECT_EQ(scheme.seen.size(), 3u);
    if (scheme.seen.size() == 3u) {
        EXPECT_EQ(scheme.seen[0], StepStage::Reconstruct);
        EXPECT_EQ(scheme.seen[1], StepStage::Update);
        EXPECT_EQ(scheme.seen[2], StepStage::Swap);
    }
}

TEST(StepSchedule, DriverMirrorsSchemeCounter) {
    RecordingScheme scheme;
    pipeline::Driver driver;

    auto first = driver.execute_step(scheme);
    EXPECT_TRUE(first.advanced);
    EXPECT_EQ(first.reason, StopReason::None);
    EXPECT_EQ(driver.current_step(), 1u);
    EXPECT_EQ(driver.current_parity(), 1);

    // A scheme that rejects the Swap must not publish a step.
    scheme.committed = false;
    EXPECT_FALSE(driver.execute_step(scheme).advanced);
    EXPECT_EQ(driver.current_step(), 1u);
}

TEST(StepSchedule, DriverEvaluatesStopConditions) {
    RecordingScheme scheme;
    pipeline::Driver driver;

    bool converged = false;
    driver.set_stop_conditions([&] { return converged; },
                               [] { return false; });

    EXPECT_EQ(driver.execute_step(scheme).reason, StopReason::None);

    converged = true;
    auto outcome = driver.execute_step(scheme);
    EXPECT_TRUE(outcome.advanced);
    EXPECT_EQ(outcome.reason, StopReason::Converged);
}

TEST(StepSchedule, PdfSchemeIsAStepScheme) {
    pipeline::PerformanceRegistry registry;
    scheme::PdfScheme pdf(registry);
    core::IStepScheme& scheme = pdf;
    EXPECT_EQ(scheme.schedule().size(), pdf.schedule().size());
}

} // namespace
} // namespace opencal
