#include <gtest/gtest.h>

#include <OpenCAL/interfaces/ICollisionOperator.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/representation/moment/storage.hpp>
#include <OpenCAL/dynamics/moment_collision_operator.hpp>
#include <OpenCAL/dynamics/relaxation/moment_relaxation_kernel.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace opencal {
namespace {

using Lattice = core::lattice::D2Q9;
using Kernel = opencal::dynamics::relaxation::MomentRelaxationKernel<Lattice, double, double>;

Kernel make_kernel(std::vector<std::uint8_t>& solid) {
    typename Kernel::Grid grid;
    grid.nx = 3;
    grid.ny = 2;
    grid.nz = 1;
    grid.periodic = {true, true, false};
    return Kernel(grid, core::span<const std::uint8_t>(solid.data(), solid.size()),
                  1.5);
}

using View2 = opencal::representation::moment::MomentView<2, double, double>;
using Context2 = dynamics::MomentCollisionContext<2, double, double>;
using BaseOp2 = core::ICollisionOperator<View2, Context2>;

class ZeroCollision final : public BaseOp2 {
public:
    void relax(View2 cur, core::span<const core::Index> /*nodes*/,
               const Context2& context) override {
        const core::Index nodes = cur.num_nodes();
        std::fill(context.omega_eff, context.omega_eff + nodes, 0.0);
        std::fill(context.pi_post,
                  context.pi_post + nodes * opencal::representation::moment::MomentLayout<2>::n_pi, 0.0);
    }
};

TEST(MomentCollision, BgkIsTheDefaultOperator) {
    std::vector<std::uint8_t> solid(6, 0);
    auto kernel = make_kernel(solid);
    EXPECT_STREQ(kernel.collision_name(), "BGK");
}

TEST(MomentCollision, CustomOperatorReplacesTheRelaxationRule) {
    std::vector<std::uint8_t> solid(6, 0);
    auto kernel = make_kernel(solid);
    kernel.set_collision(std::make_unique<ZeroCollision>(), "Zero");
    EXPECT_STREQ(kernel.collision_name(), "Zero");
}

TEST(MomentCollision, NullOperatorIsRejected) {
    std::vector<std::uint8_t> solid(6, 0);
    auto kernel = make_kernel(solid);
    EXPECT_THROW(
        kernel.set_collision(std::unique_ptr<BaseOp2>{}),
        std::invalid_argument);
}

TEST(MomentCollision, ReachesTheGenericCollisionInterface) {
    using View = opencal::representation::moment::MomentView<2, double, double>;
    using Context = dynamics::MomentCollisionContext<2, double, double>;
    using BaseOp = core::ICollisionOperator<View, Context>;

    static_assert(std::is_base_of_v<BaseOp, ZeroCollision>);

    opencal::representation::moment::MomentStorage<2, double, double> storage(6);
    View view(storage.current());

    ZeroCollision op;
    BaseOp& base = op;

    std::vector<double> pi_post(6 * opencal::representation::moment::MomentLayout<2>::n_pi, 1.0);
    std::vector<double> omega_eff(6, 1.0);
    const Context context{pi_post.data(), omega_eff.data(),
                          backend::BackendKind::CpuSerial};

    base.relax(view, core::span<const core::Index>{}, context);

    EXPECT_DOUBLE_EQ(omega_eff[0], 0.0);
    EXPECT_DOUBLE_EQ(pi_post[0], 0.0);
    EXPECT_EQ(base.last_error_mask(), 0u);
}

TEST(MomentCollision, CumulantKeepsEquilibriumAndStaysInBounds) {
    // Regression: the shear update used a flat index as a component index,
    // reading past pi() for every node except node 0.
    using Lattice3 = core::lattice::D3Q27;
    using Cumulant = dynamics::moment::CumulantCollision<
        Lattice3, double, double, opencal::dynamics::relaxation::NoSgs, false>;

    const core::Index n = 5;
    opencal::representation::moment::MomentStorage<3, double, double> storage(n);
    opencal::representation::moment::MomentView<3, double, double> view(storage.current());
    for (core::Index i = 0; i < n; ++i) {
        view.set_rho(i, 1.0);
        for (int d = 0; d < 3; ++d)
            view.set_u(i, d, 0.0);
        for (int c = 0; c < opencal::representation::moment::MomentLayout<3>::n_pi; ++c)
            view.set_pi(i, c, 0.0);
    }

    std::vector<std::uint8_t> solid(n, 0);
    Cumulant op(1.5, opencal::dynamics::relaxation::NoSgs{},
                core::span<const std::uint8_t>(solid.data(), solid.size()));

    std::vector<double> pi_post(n * opencal::representation::moment::MomentLayout<3>::n_pi, 123.0);
    std::vector<double> omega_eff(n, 0.0);
    op.prepare(view, pi_post.data(), omega_eff.data(),
               backend::BackendKind::CpuSerial);

    for (core::Index i = 0; i < n; ++i) {
        EXPECT_DOUBLE_EQ(omega_eff[i], 1.5);
        for (int c = 0; c < opencal::representation::moment::MomentLayout<3>::n_pi; ++c)
            EXPECT_DOUBLE_EQ(pi_post[i * opencal::representation::moment::MomentLayout<3>::n_pi + c], 0.0);
    }
}

} // namespace
} // namespace opencal
