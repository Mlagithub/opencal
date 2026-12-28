#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/dynamics/rules/force_rule.hpp>
#include <OpenCAL/representation/moment/storage.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <random>

namespace opencal
{
    namespace
    {

        using core::real_t;

        constexpr real_t kTol = real_t(1024) * std::numeric_limits<real_t>::epsilon();

        template <class Lattice> void check_effective_and_post_velocity()
        {
            constexpr int D = Lattice::D;

            const real_t rho = real_t(1.2);
            std::array<real_t, D> u{};
            std::array<real_t, D> force{};
            for (int d = 0; d < D; ++d)
            {
                u[d] = real_t(0.03) * static_cast<real_t>(d + 1);
                force[d] = real_t(2.0e-4) * static_cast<real_t>(d + 1);
            }

            std::array<real_t, D> u_phys{};
            std::array<real_t, D> u_post{};
            std::array<real_t, D> macro{};
            dynamics::rules::effective_velocity<Lattice>(rho, u.data(), force.data(),
                                                         u_phys.data());
            dynamics::rules::post_velocity<Lattice>(rho, u.data(), force.data(), u_post.data());
            dynamics::rules::macro_velocity<Lattice>(rho, u.data(), force.data(), macro.data());

            for (int d = 0; d < D; ++d)
            {
                EXPECT_NEAR(u_phys[d], u[d] + force[d] / (real_t(2) * rho), kTol);
                EXPECT_NEAR(u_post[d], u[d] + force[d] / rho, kTol);
                // The observer velocity is the half-force velocity.
                EXPECT_DOUBLE_EQ(macro[d], u_phys[d]);
                // Two half steps make one full step.
                EXPECT_NEAR(u_post[d] - u_phys[d], force[d] / (real_t(2) * rho), kTol);
            }
        }

        template <class Lattice>
        void check_source_moments(real_t rho, const std::array<real_t, Lattice::D> &u,
                                  const std::array<real_t, Lattice::D> &force, real_t omega)
        {
            constexpr int D = Lattice::D;
            constexpr int Q = Lattice::Q;

            std::array<real_t, D> u_phys{};
            dynamics::rules::effective_velocity<Lattice>(rho, u.data(), force.data(),
                                                         u_phys.data());

            std::array<real_t, Q> source{};
            dynamics::rules::population_source<Lattice>(u_phys.data(), force.data(), omega,
                                                        source.data());

            real_t mass = real_t(0);
            std::array<real_t, D> momentum{};
            std::array<std::array<real_t, D>, D> second{};
            for (int i = 0; i < Q; ++i)
            {
                mass += source[i];
                for (int a = 0; a < D; ++a)
                {
                    const real_t ca = static_cast<real_t>(Lattice::c_at(i, a));
                    momentum[a] += source[i] * ca;
                    for (int b = 0; b < D; ++b)
                    {
                        const real_t cb = static_cast<real_t>(Lattice::c_at(i, b));
                        second[a][b] += source[i] * ca * cb;
                    }
                }
            }

            const real_t prefactor = real_t(1) - real_t(0.5) * omega;
            EXPECT_NEAR(mass, real_t(0), kTol);
            for (int a = 0; a < D; ++a)
                EXPECT_NEAR(momentum[a], prefactor * force[a], kTol);
            for (int a = 0; a < D; ++a)
                for (int b = 0; b < D; ++b)
                {
                    const real_t expected =
                        prefactor * (u_phys[a] * force[b] + force[a] * u_phys[b]);
                    EXPECT_NEAR(second[a][b], expected, kTol)
                        << "second moment (" << a << "," << b << ")";
                }

            // The compact tensor written by source_moments holds the same entries.
            std::array<real_t, D *(D + 1) / 2> pi_src{};
            dynamics::rules::source_moments<Lattice>(u_phys.data(), force.data(), omega,
                                                     pi_src.data());
            using layout = opencal::representation::moment::MomentLayout<D>;
            for (int a = 0; a < D; ++a)
                for (int b = a; b < D; ++b)
                    EXPECT_NEAR(pi_src[layout::pi_index(a, b)], second[a][b], kTol);
        }

        template <class Lattice> void check_source_moments_random()
        {
            constexpr int D = Lattice::D;

            std::mt19937_64 rng(0x0f0f1234u);
            std::uniform_real_distribution<real_t> rho_dist(real_t(0.7), real_t(1.4));
            std::uniform_real_distribution<real_t> u_dist(real_t(-0.06), real_t(0.06));
            std::uniform_real_distribution<real_t> force_dist(real_t(-5.0e-4), real_t(5.0e-4));
            std::uniform_real_distribution<real_t> omega_dist(real_t(0.6), real_t(1.8));

            for (int sample = 0; sample < 8; ++sample)
            {
                const real_t rho = rho_dist(rng);
                std::array<real_t, D> u{};
                std::array<real_t, D> force{};
                for (int d = 0; d < D; ++d)
                {
                    u[d] = u_dist(rng);
                    force[d] = force_dist(rng);
                }
                check_source_moments<Lattice>(rho, u, force, omega_dist(rng));
            }
        }

        template <class Lattice> void check_moment_increment_is_zero_without_force()
        {
            constexpr int D = Lattice::D;
            using layout = opencal::representation::moment::MomentLayout<D>;

            const real_t rho = real_t(1.1);
            std::array<real_t, D> u{};
            std::array<real_t, D> force{};
            for (int d = 0; d < D; ++d)
                u[d] = real_t(0.02) * static_cast<real_t>(d + 1);

            std::array<real_t, D> u_phys{};
            std::array<real_t, D> u_post{};
            dynamics::rules::effective_velocity<Lattice>(rho, u.data(), force.data(),
                                                         u_phys.data());
            dynamics::rules::post_velocity<Lattice>(rho, u.data(), force.data(), u_post.data());

            std::array<real_t, layout::n_pi> increment{};
            dynamics::rules::moment_pi_increment<Lattice>(rho, u.data(), u_phys.data(),
                                                          u_post.data(), force.data(), real_t(0.9),
                                                          increment.data());
            for (int c = 0; c < layout::n_pi; ++c)
                EXPECT_DOUBLE_EQ(increment[c], real_t(0));
        }

        TEST(ForceRule, HalfForceVelocitiesD2Q9)
        {
            check_effective_and_post_velocity<core::lattice::D2Q9>();
        }

        TEST(ForceRule, HalfForceVelocitiesD3Q19)
        {
            check_effective_and_post_velocity<core::lattice::D3Q19>();
        }

        TEST(ForceRule, SourceMomentsD2Q9)
        {
            std::array<real_t, 2> u{real_t(0.05), real_t(-0.03)};
            std::array<real_t, 2> force{real_t(3.0e-4), real_t(-1.5e-4)};
            check_source_moments<core::lattice::D2Q9>(real_t(1.15), u, force, real_t(1.1));
        }

        TEST(ForceRule, SourceMomentsD3Q19)
        {
            std::array<real_t, 3> u{real_t(0.04), real_t(-0.02), real_t(0.03)};
            std::array<real_t, 3> force{real_t(2.0e-4), real_t(-1.0e-4), real_t(4.0e-4)};
            check_source_moments<core::lattice::D3Q19>(real_t(0.95), u, force, real_t(0.8));
        }

        TEST(ForceRule, SourceMomentsRandomD2Q9)
        {
            check_source_moments_random<core::lattice::D2Q9>();
        }

        TEST(ForceRule, SourceMomentsRandomD3Q19)
        {
            check_source_moments_random<core::lattice::D3Q19>();
        }

        TEST(ForceRule, MomentIncrementVanishesWithoutForceD2Q9)
        {
            check_moment_increment_is_zero_without_force<core::lattice::D2Q9>();
        }

        TEST(ForceRule, MomentIncrementVanishesWithoutForceD3Q19)
        {
            check_moment_increment_is_zero_without_force<core::lattice::D3Q19>();
        }

    } // namespace
} // namespace opencal
