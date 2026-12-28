#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/dynamics/relaxation/moment_relaxation_kernel.hpp>
#include <OpenCAL/pipeline/moment/halo_pack_moment.hpp>
#include <OpenCAL/representation/moment/storage.hpp>
#include <OpenCAL/representation/moment/view.hpp>

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace
{
    /// Round-off budget of the build's compute precision.  The values on this
    /// path travel through core::real_t, so an exact comparison only holds in
    /// a double-precision build.
    constexpr double kRealTol = std::is_same_v<opencal::core::real_t, float> ? 1e-6 : 1e-12;

    template <class A, class B> void expect_close(A a, B b)
    {
        EXPECT_NEAR(a, b, kRealTol);
    }
} // namespace

namespace opencal
{
    namespace
    {

        using Lattice = core::lattice::D2Q9;
        using Storage = opencal::representation::moment::MomentStorage<2, opencal::core::real_t,
                                                                       opencal::core::real_t>;
        using View = opencal::representation::moment::MomentView<2, opencal::core::real_t,
                                                                 opencal::core::real_t>;
        using Kernel =
            opencal::dynamics::relaxation::MomentRelaxationKernel<Lattice, opencal::core::real_t,
                                                                  opencal::core::real_t>;
        using Pack =
            pipeline::moment::MomentHaloPack<Lattice, opencal::core::real_t, opencal::core::real_t>;

        TEST(MomentHaloPack, RoundTripPreservesRelaxedState)
        {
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
            for (int c = 0; c < opencal::representation::moment::MomentLayout<2>::n_pi; ++c)
            {
                source_kernel.set_post_pi(0, c, 0.01 * static_cast<double>(c + 1));
            }
            source_kernel.set_effective_omega(0, 0.7);

            std::array<core::Index, 1> nodes{0};
            std::vector<core::real_t> buffer;
            Pack::pack(source_view, source_kernel,
                       core::span<const core::Index>(nodes.data(), nodes.size()), buffer);
            Pack::unpack(target_view, target_kernel,
                         core::span<const core::Index>(nodes.data(), nodes.size()), buffer);

            expect_close(target_view.rho(0), 1.25);
            expect_close(target_view.u(0, 0), 0.1);
            expect_close(target_view.u(0, 1), -0.2);
            for (int c = 0; c < opencal::representation::moment::MomentLayout<2>::n_pi; ++c)
            {
                expect_close(target_kernel.post_pi(0, c), 0.01 * static_cast<double>(c + 1));
            }
            expect_close(target_kernel.effective_omega(0), 0.7);
        }

    } // namespace
} // namespace opencal
