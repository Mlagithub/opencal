#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/dynamics/rules/central_moment_rule.hpp>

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

        template <class Lattice>
        using pi_array = std::array<real_t, Lattice::D *(Lattice::D + 1) / 2>;

        /// Deviatoric projection of the compact tensor, evaluated from the component
        /// definition rather than from the rule under test.
        template <class Lattice> pi_array<Lattice> deviatoric(const pi_array<Lattice> &pi)
        {
            constexpr int D = Lattice::D;
            pi_array<Lattice> dev{};
            if constexpr (D == 2)
            {
                dev[0] = real_t(0.5) * (pi[0] - pi[2]);
                dev[1] = pi[1];
                dev[2] = -dev[0];
            }
            else
            {
                const real_t third = (pi[0] + pi[3] + pi[5]) / real_t(3);
                dev[0] = pi[0] - third;
                dev[1] = pi[1];
                dev[2] = pi[2];
                dev[3] = pi[3] - third;
                dev[4] = pi[4];
                dev[5] = pi[5] - third;
            }
            return dev;
        }

        template <class Lattice> real_t trace_of(const pi_array<Lattice> &pi)
        {
            if constexpr (Lattice::D == 2)
                return pi[0] + pi[2];
            else
                return pi[0] + pi[3] + pi[5];
        }

        template <class Lattice> void check_one(const pi_array<Lattice> &pi, real_t omega)
        {
            constexpr real_t eps = std::numeric_limits<real_t>::epsilon();
            const auto dev = deviatoric<Lattice>(pi);
            const real_t scale = [&]
            {
                real_t s = real_t(1);
                for (real_t v : pi)
                    s = std::max(s, std::abs(v));
                return s;
            }();
            const real_t tol = real_t(512) * eps * scale;

            pi_array<Lattice> post{};
            dynamics::rules::central_moment::relax_pi<Lattice>(pi.data(), omega, post.data());

            EXPECT_NEAR(trace_of<Lattice>(post), real_t(0), tol);
            for (int c = 0; c < static_cast<int>(pi.size()); ++c)
                EXPECT_NEAR(post[c], (real_t(1) - omega) * dev[c], tol)
                    << "component " << c << " omega " << omega;
        }

        template <class Lattice> void check_random()
        {
            std::mt19937_64 rng(0x5eed1234u);
            std::uniform_real_distribution<real_t> pi_dist(real_t(-0.01), real_t(0.01));
            std::uniform_real_distribution<real_t> omega_dist(real_t(0.7), real_t(1.6));

            for (int sample = 0; sample < 12; ++sample)
            {
                pi_array<Lattice> pi{};
                for (auto &value : pi)
                    value = pi_dist(rng);
                check_one<Lattice>(pi, omega_dist(rng));
            }
        }

        TEST(CentralMomentRule, DeviatoricProjection2D)
        {
            check_one<core::lattice::D2Q9>({real_t(0.3), real_t(-0.2), real_t(0.15)}, real_t(1.3));
            check_random<core::lattice::D2Q9>();
        }

        TEST(CentralMomentRule, DeviatoricProjection3D)
        {
            check_one<core::lattice::D3Q19>(
                {real_t(0.3), real_t(-0.2), real_t(0.1), real_t(0.05), real_t(0.02), real_t(-0.04)},
                real_t(1.3));
            check_random<core::lattice::D3Q19>();
            check_random<core::lattice::D3Q27>();
        }

        TEST(CentralMomentRule, ShearScalesWithRelaxationRate)
        {
            using Lattice = core::lattice::D2Q9;
            const pi_array<Lattice> pi{real_t(0.2), real_t(0.07), real_t(-0.1)};
            pi_array<Lattice> post{};
            dynamics::rules::central_moment::relax_pi<Lattice>(pi.data(), real_t(0.8), post.data());
            EXPECT_NEAR(post[1], real_t(0.2) * pi[1],
                        real_t(64) * std::numeric_limits<real_t>::epsilon());
        }

    } // namespace
} // namespace opencal
