#include <gtest/gtest.h>

#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/pipeline/driver.hpp>
#include <OpenCAL/scheme/moment_scheme.hpp>

#include <cstdint>
#include <limits>
#include <memory>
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
    scheme::MomentScheme<Lattice> scheme(std::move(simulation));

    const auto stages = scheme.schedule().stages();
    EXPECT_EQ(stages.size(), 7u);
    if (stages.size() == 7u) {
        EXPECT_EQ(stages[0], core::StepStage::Reconstruct);
        EXPECT_EQ(stages[1], core::StepStage::Collide);
        EXPECT_EQ(stages[2], core::StepStage::ExchangeHalo);
        EXPECT_EQ(stages[3], core::StepStage::Stream);
        EXPECT_EQ(stages[4], core::StepStage::ApplyBoundary);
        EXPECT_EQ(stages[5], core::StepStage::EvaluateMoments);
        EXPECT_EQ(stages[6], core::StepStage::Swap);
    }
}

TEST(MomentScheme, AdvancesParityAndRejectsNonFiniteSwap) {
    scheme::MomentScheme<Lattice> scheme(make_periodic_sim());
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
    scheme.execute(core::StepStage::Reconstruct, core::span<const core::Index>{}, 1);
    scheme.engine().next_view().set_rho(
        0, std::numeric_limits<core::real_t>::quiet_NaN());
    scheme.execute(core::StepStage::Swap, core::span<const core::Index>{}, 1);

    EXPECT_FALSE(scheme.step_completed());
    EXPECT_EQ(scheme.step_index(), 1u);
    EXPECT_EQ(scheme.current_parity(), 1);
}

} // namespace
} // namespace opencal
