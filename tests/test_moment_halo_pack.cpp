#include <gtest/gtest.h>

#include <OpenCAL/communication/halo_pack_moment.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/representation/moment/storage.hpp>
#include <OpenCAL/representation/moment/view.hpp>
#include <OpenCAL/dynamics/relaxation/moment_relaxation_kernel.hpp>

#include <array>
#include <cstdint>
#include <vector>

namespace opencal {
namespace {

using Lattice = core::lattice::D2Q9;
using Storage = opencal::representation::moment::MomentStorage<2, double, double>;
using View = opencal::representation::moment::MomentView<2, double, double>;
using Kernel = opencal::dynamics::relaxation::MomentRelaxationKernel<Lattice, double, double>;
using Pack = communication::MomentHaloPack<Lattice, double, double>;

TEST(MomentHaloPack, RoundTripPreservesRelaxedState) {
    typename Kernel::Grid grid{1, 1, 1, {false, false, false}};
    std::vector<std::uint8_t> solid(1, 0);

    Storage source(1);
    Storage target(1);
    View source_view(source.current(), source.macro_params(), source.pi_params());
    View target_view(target.current(), target.macro_params(), target.pi_params());
    Kernel source_kernel(grid, solid, 0.8);
    Kernel target_kernel(grid, solid, 0.8);

    source_view.set_rho(0, 1.25);
    source_view.set_u(0, 0, 0.1);
    source_view.set_u(0, 1, -0.2);
    for (int c = 0; c < opencal::representation::moment::MomentLayout<2>::n_pi; ++c) {
        source_kernel.set_post_pi(0, c, 0.01 * static_cast<double>(c + 1));
    }
    source_kernel.set_effective_omega(0, 0.7);

    std::array<core::Index, 1> nodes{0};
    std::vector<core::real_t> buffer;
    Pack::pack(source_view, source_kernel,
               core::span<const core::Index>(nodes.data(), nodes.size()),
               buffer);
    Pack::unpack(target_view, target_kernel,
                 core::span<const core::Index>(nodes.data(), nodes.size()),
                 buffer);

    EXPECT_DOUBLE_EQ(target_view.rho(0), 1.25);
    EXPECT_DOUBLE_EQ(target_view.u(0, 0), 0.1);
    EXPECT_DOUBLE_EQ(target_view.u(0, 1), -0.2);
    for (int c = 0; c < opencal::representation::moment::MomentLayout<2>::n_pi; ++c) {
        EXPECT_DOUBLE_EQ(target_kernel.post_pi(0, c),
                         0.01 * static_cast<double>(c + 1));
    }
    EXPECT_DOUBLE_EQ(target_kernel.effective_omega(0), 0.7);
}

} // namespace
} // namespace opencal
