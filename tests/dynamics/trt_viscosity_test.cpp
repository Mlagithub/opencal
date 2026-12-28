#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/dynamics/collision/pdf/bgk_collision.hpp>
#include <OpenCAL/dynamics/combinator/lift_to_moment_space.hpp>
#include <OpenCAL/dynamics/transform/trt_transform.hpp>

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

namespace opencal
{
    namespace
    {

        using core::real_t;

        using TrtD2Q9 = dynamics::LiftToMomentSpace<dynamics::BgkCollision<core::lattice::D2Q9>,
                                                    dynamics::TrtTransform<core::lattice::D2Q9>>;

        constexpr int kNx = 4;
        constexpr int kNy = 32;
        constexpr int kN = kNx * kNy;
        constexpr int kQ = core::lattice::D2Q9::Q;

        /// Decay a single Fourier shear mode u_x = A cos(k y) on a periodic grid and
        /// return the measured kinematic viscosity.  The initial distribution is the
        /// local equilibrium, so the mode is a pure hydrodynamic shear wave.
        real_t measured_shear_viscosity(real_t omega)
        {
            TrtD2Q9 collision(omega);
            const real_t two_pi = real_t(2) * std::acos(real_t(-1));
            const real_t k = two_pi / real_t(kNy);
            const real_t amplitude0 = real_t(0.01);
            const real_t rho0 = real_t(1);

            std::vector<std::array<real_t, kQ>> f(kN);
            std::vector<std::array<real_t, kQ>> f_post(kN);
            std::vector<std::array<real_t, kQ>> f_next(kN);
            std::array<real_t, core::lattice::D2Q9::D> u{};

            for (int y = 0; y < kNy; ++y)
            {
                u[0] = amplitude0 * std::cos(k * real_t(y));
                u[1] = real_t(0);
                for (int x = 0; x < kNx; ++x)
                {
                    auto &node = f[y * kNx + x];
                    for (int i = 0; i < kQ; ++i)
                        node[i] = dynamics::compute_feq<core::lattice::D2Q9>(i, rho0, u.data());
                }
            }

            auto amplitude = [&](const std::vector<std::array<real_t, kQ>> &state)
            {
                real_t projection = real_t(0);
                for (int y = 0; y < kNy; ++y)
                {
                    const auto &node = state[y * kNx]; // u_x is independent of x
                    real_t ux = real_t(0);
                    for (int i = 0; i < kQ; ++i)
                        ux += node[i] * static_cast<real_t>(core::lattice::D2Q9::c_at(i, 0));
                    projection += ux * std::cos(k * real_t(y));
                }
                return real_t(2) * projection / real_t(kNy);
            };

            const int t1 = 50;
            const int t2 = 250;
            real_t amp1 = real_t(0);
            real_t amp2 = real_t(0);
            std::array<real_t, core::lattice::D2Q9::D> zero_force{};

            for (int step = 0; step <= t2; ++step)
            {
                if (step == t1)
                    amp1 = amplitude(f);
                if (step == t2)
                {
                    amp2 = amplitude(f);
                    break;
                }

                for (int n = 0; n < kN; ++n)
                {
                    const auto &node = f[n];
                    real_t rho = real_t(0);
                    std::array<real_t, core::lattice::D2Q9::D> u_node{};
                    for (int i = 0; i < kQ; ++i)
                    {
                        rho += node[i];
                        for (int d = 0; d < core::lattice::D2Q9::D; ++d)
                            u_node[d] +=
                                node[i] * static_cast<real_t>(core::lattice::D2Q9::c_at(i, d));
                    }
                    for (int d = 0; d < core::lattice::D2Q9::D; ++d)
                        u_node[d] /= rho;
                    collision(node.data(), rho, u_node.data(), zero_force.data(), nullptr,
                              f_post[n].data(), static_cast<core::Index>(n));
                }

                for (int y = 0; y < kNy; ++y)
                {
                    for (int x = 0; x < kNx; ++x)
                    {
                        const int n = y * kNx + x;
                        for (int i = 0; i < kQ; ++i)
                        {
                            const int cx = core::lattice::D2Q9::c_at(i, 0);
                            const int cy = core::lattice::D2Q9::c_at(i, 1);
                            const int x2 = (x + cx + kNx) % kNx;
                            const int y2 = (y + cy + kNy) % kNy;
                            f_next[y2 * kNx + x2][i] = f_post[n][i];
                        }
                    }
                }
                f.swap(f_next);
            }

            const real_t decay = std::log(amp1 / amp2);
            return decay / (k * k * real_t(t2 - t1));
        }

        TEST(TrtViscosity, MatchesConfiguredViscosity)
        {
            // nu = cs^2 (1/omega - 1/2) with omega carried by the symmetric/shear slots.
            const real_t cs2 = core::lattice::D2Q9::cs_sq;
            const real_t omega_a = real_t(1.25);
            const real_t omega_b = real_t(1.60);

            const real_t nu_a = measured_shear_viscosity(omega_a);
            const real_t nu_b = measured_shear_viscosity(omega_b);
            const real_t expected_a = cs2 * (real_t(1) / omega_a - real_t(0.5));
            const real_t expected_b = cs2 * (real_t(1) / omega_b - real_t(0.5));

            EXPECT_NEAR(nu_a, expected_a, real_t(0.02) * expected_a);
            EXPECT_NEAR(nu_b, expected_b, real_t(0.02) * expected_b);
            // The measured viscosity must follow omega, not a fixed hidden constant.
            EXPECT_GT(std::abs(nu_a - nu_b), real_t(0.02));
        }

    } // namespace
} // namespace opencal
