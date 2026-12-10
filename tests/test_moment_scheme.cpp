#include <gtest/gtest.h>

#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/pipeline/driver.hpp>
#include <OpenCAL/scheme/moment_scheme.hpp>

#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace opencal {
namespace {

using Lattice = core::lattice::D2Q9;

std::unique_ptr<scheme::HOMEEngine<Lattice>> make_periodic_sim() {
    typename scheme::HOMEEngine<Lattice>::grid_t grid{
        4, 4, 1, {true, true, false}};
    std::vector<std::uint8_t> solid(16, 0);
    std::vector<core::SurfaceData> links;
    auto sim = std::make_unique<scheme::HOMEEngine<Lattice>>(
        grid, solid, links, core::real_t(1.5));
    sim->initialize([](int, int, int, auto view, core::Index idx) {
        view.set_rho(idx, 1.0);
        view.set_u(idx, 0, 0.0);
        view.set_u(idx, 1, 0.0);
        for (int c = 0; c < opencal::representation::moment::MomentLayout<2>::n_pi; ++c)
            view.set_pi(idx, c, 0.0);
    });
    return sim;
}

TEST(MomentScheme, Schedule) {
    typename scheme::HOMEEngine<Lattice>::grid_t grid{2, 1, 1,
                                                              {false, false, false}};
    std::vector<std::uint8_t> solid(2, 0);
    std::vector<core::SurfaceData> links;

    auto simulation = std::make_unique<scheme::HOMEEngine<Lattice>>(
        grid, solid, links, core::real_t(1));
    pipeline::PerformanceRegistry perf;
    scheme::MomentScheme<Lattice> scheme(std::move(simulation), perf);

    const auto stages = scheme.schedule().stages();
    EXPECT_EQ(stages.size(), 7u);
    if (stages.size() == 7u) {
        EXPECT_EQ(stages[0], StepStage::Reconstruct);
        EXPECT_EQ(stages[1], StepStage::Collide);
        EXPECT_EQ(stages[2], StepStage::ExchangeHalo);
        EXPECT_EQ(stages[3], StepStage::Stream);
        EXPECT_EQ(stages[4], StepStage::ApplyBoundary);
        EXPECT_EQ(stages[5], StepStage::EvaluateMoments);
        EXPECT_EQ(stages[6], StepStage::Swap);
    }
}

TEST(MomentScheme, AdvancesParityAndRejectsNonFiniteSwap) {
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
    scheme.execute(StepStage::Reconstruct, core::span<const core::Index>{}, 1);
    scheme.engine().next_view().set_rho(
        0, std::numeric_limits<core::real_t>::quiet_NaN());
    scheme.execute(StepStage::Swap, core::span<const core::Index>{}, 1);

    EXPECT_FALSE(scheme.step_completed());
    EXPECT_EQ(scheme.step_index(), 1u);
    EXPECT_EQ(scheme.current_parity(), 1);
}

namespace {

/// Sweep that records when it runs; optionally observes engine state.
struct RecordingSweep final : core::ISweep {
    std::string label;
    std::vector<std::string>* order = nullptr;
    std::function<void()> on_execute;

    void execute(int /*parity*/, core::Index /*step*/) override {
        if (order)
            order->push_back(label);
        if (on_execute)
            on_execute();
    }
};

} // namespace

TEST(MomentScheme, SweepHostMapsWrappedPhasesInOrder) {
    auto sim = make_periodic_sim();
    pipeline::PerformanceRegistry perf;
    // A non-equilibrium Pi makes the fused collision pass observable, so the
    // test can prove the core update ran between the pre and boundary buckets.
    for (auto view : {sim->current_view(), sim->next_view()}) {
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
    boundary->on_execute = [&] {
        boundary_pi = scheme.engine().next_view().pi(0, 0);
    };

    auto post = std::make_shared<RecordingSweep>();
    post->label = "post";
    post->order = &order;

    EXPECT_TRUE(scheme.add_sweep(SweepPhase::PreCollision, pre, "pre"));
    EXPECT_TRUE(scheme.add_sweep(SweepPhase::Boundary, boundary, "boundary"));
    EXPECT_TRUE(scheme.add_sweep(SweepPhase::PostCollision, post, "post"));

    // The fused core stages are not open for assembly.
    EXPECT_FALSE(scheme.add_sweep(SweepPhase::InnerCollision,
                                  std::make_shared<RecordingSweep>()));
    EXPECT_FALSE(scheme.add_sweep(SweepPhase::OuterCollision,
                                  std::make_shared<RecordingSweep>()));
    EXPECT_FALSE(scheme.add_sweep(SweepPhase::PreCollision, nullptr));

    pipeline::Driver driver;
    driver.execute_step(scheme);

    const std::vector<std::string> expected{"pre", "boundary", "post"};
    EXPECT_EQ(order, expected);

    // Collision/gather rewrote the next layer between the first two buckets.
    EXPECT_NE(pre_pi, boundary_pi);
    EXPECT_EQ(scheme.step_index(), 1u);
}

} // namespace
} // namespace opencal
