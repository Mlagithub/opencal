#include <gtest/gtest.h>

#include <OpenCAL/interfaces/ICollisionOperator.hpp>
#include <OpenCAL/interfaces/IStepScheme.hpp>
#include <OpenCAL/core/lattice/D2Q5.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/domain/field_storage.hpp>
#include <OpenCAL/representation/pdf/view.hpp>
#include <OpenCAL/domain/force_field.hpp>
#include <OpenCAL/dynamics/collision/pdf/bgk_collision.hpp>
#include <OpenCAL/dynamics/composed_collision.hpp>
#include <OpenCAL/dynamics/multi_distribution/thermal/thermal_bgk.hpp>
#include <OpenCAL/dynamics/pdf_collision_operator.hpp>
#include <OpenCAL/scheme/pdf_scheme.hpp>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace opencal {
namespace {

using Lattice = core::lattice::D2Q9;
using PdfView = opencal::representation::pdf::PdfView<Lattice>;
using Context = dynamics::PdfCollisionContext<Lattice>;
using Collision =
    dynamics::ComposedCollision<Lattice, dynamics::BgkCollision<Lattice>>;

// The batch operator is the only implementation of the collision interface on
// the PDF path; a compile-time check pins that contract.
static_assert(std::is_base_of_v<core::ICollisionOperator<PdfView, Context>,
                                dynamics::PdfCollisionOperator<Lattice,
                                                               Collision>>);

struct CountingOperator final : core::ICollisionOperator<PdfView, Context> {
    int calls = 0;
    core::Index nodes = 0;
    int parity = -1;
    std::uint64_t mask = 0x5u;

    void relax(PdfView, core::span<const core::Index> batch,
               const Context& context) override {
        ++calls;
        nodes = batch.size();
        parity = context.parity;
    }

    std::uint64_t last_error_mask() const override { return mask; }
};

TEST(PdfCollisionOperator, SchemeUsesInjectedOperator) {
    const core::Index n = 8;
    domain::FieldStorage pdf_storage(n, 2 * Lattice::Q);
    domain::FieldStorage macro_storage(n, 4);
    PdfView pdfs(pdf_storage, 4, 2, 1);
    opencal::representation::pdf::MacroView macro(macro_storage, 4, 2, 1);

    scheme::PullEngine<Lattice> pull(
        pdfs,
        std::make_unique<dynamics::PdfCollisionOperator<Lattice, Collision>>(
            macro, Collision(1.9)));

    auto op = std::make_unique<CountingOperator>();
    auto* raw = op.get();
    pull.set_collision_operator(std::move(op));

    const std::vector<core::Index> batch{0, 1, 2};
    pull.collide_and_stream_batch(batch, 1);

    EXPECT_EQ(raw->calls, 1);
    EXPECT_EQ(raw->nodes, 3u);
    EXPECT_EQ(raw->parity, 1);
    EXPECT_EQ(pull.last_error_mask(), 0x5u);
    EXPECT_FALSE(pull.step_completed());

    // 一个 step 会跑 inner、outer 两批：批次之间是累计，后一批不能抹掉
    // 前一批发现的失败。清零只发生在每步开始时。
    raw->mask = 0x2u;
    pull.collide_and_stream_batch(batch, 0);
    EXPECT_EQ(pull.last_error_mask(), 0x7u);
    raw->mask = 0x4u;
    pull.collide_and_stream_batch(batch, 0);
    EXPECT_EQ(pull.last_error_mask(), 0x7u);

    pull.reset_error_mask();
    EXPECT_TRUE(pull.step_completed());

    raw->mask = 0u;
    pull.execute(StepStage::Update, batch, 0);
    EXPECT_TRUE(pull.step_completed());
    EXPECT_THROW(pull.execute(StepStage::Reconstruct, batch, 0),
                 std::invalid_argument);
}

TEST(ThermalBgkOperator, UniformTemperatureStaysUniform) {
    using TL = core::lattice::D2Q5;
    using ThermalView = opencal::representation::pdf::PdfView<TL>;
    using ThermalDynamics = scheme::PullEngine<TL>;

    static_assert(std::is_base_of_v<core::IStepScheme, ThermalDynamics>);

    const core::Index nx = 2, ny = 2, n = nx * ny;
    domain::FieldStorage g_storage(n, 2 * TL::Q);
    domain::FieldStorage t_storage(n, 1);
    domain::FieldStorage macro_storage(n, 4);
    ThermalView g(g_storage, nx, ny, 1);
    opencal::representation::pdf::ScalarView temperature(t_storage, nx, ny, 1);
    opencal::representation::pdf::MacroView macro(macro_storage, nx, ny, 1);

    core::Vector<core::real_t, TL::D> u_zero{};
    for (core::Index idx = 0; idx < n; ++idx) {
        macro.ux(idx) = 0.0;
        macro.uy(idx) = 0.0;
        for (int q = 0; q < TL::Q; ++q) {
            const core::real_t geq =
                dynamics::thermal::compute_geq<TL>(q, 1.0, u_zero);
            g.f(idx, q, 0) = geq;
            g.f(idx, q, 1) = geq;
        }
    }

    ThermalDynamics dyn(
        g, std::make_unique<dynamics::thermal::ThermalBgkOperator<TL>>(
               temperature, macro, 1.0));
    EXPECT_EQ(dyn.schedule().size(), 1u);

    const std::vector<core::Index> all{0, 1, 2, 3};
    dyn.collide_and_stream_batch(all, 0);

    for (core::Index idx = 0; idx < n; ++idx)
        EXPECT_NEAR(temperature(idx), 1.0, 1e-12);
}

} // namespace
} // namespace opencal
