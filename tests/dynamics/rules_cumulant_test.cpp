#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/dynamics/rules/cumulant_rule.hpp>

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

        constexpr real_t kOmegaBulk = real_t(1.19);

        template <class Lattice> real_t trace_of(const pi_array<Lattice> &pi)
        {
            if constexpr (Lattice::D == 2)
                return pi[0] + pi[2];
            else
                return pi[0] + pi[3] + pi[5];
        }

        template <class Lattice> void check_one(const pi_array<Lattice> &pi, real_t omega)
        {
            constexpr int D = Lattice::D;
            constexpr real_t eps = std::numeric_limits<real_t>::epsilon();
            const real_t scale = [&]
            {
                real_t s = real_t(1);
                for (real_t v : pi)
                    s = std::max(s, std::abs(v));
                return s;
            }();
            const real_t tol = real_t(512) * eps * scale;

            pi_array<Lattice> post{};
            dynamics::rules::cumulant::relax_pi<Lattice>(pi.data(), omega, post.data());

            if constexpr (D == 2)
            {
                for (int c = 0; c < static_cast<int>(pi.size()); ++c)
                    EXPECT_NEAR(post[c], (real_t(1) - omega) * pi[c], tol) << "component " << c;
            }
            else
            {
                const real_t trace = trace_of<Lattice>(pi);
                EXPECT_NEAR(trace_of<Lattice>(post), (real_t(1) - kOmegaBulk) * trace, tol);

                const real_t dev_shift = trace / real_t(3);
                const real_t bulk_shift = (real_t(1) - kOmegaBulk) * trace / real_t(3);
                for (int c : {0, 3, 5})
                {
                    const real_t dev = pi[c] - dev_shift;
                    EXPECT_NEAR(post[c], (real_t(1) - omega) * dev + bulk_shift, tol)
                        << "diagonal " << c;
                }
                for (int c : {1, 2, 4})
                    EXPECT_NEAR(post[c], (real_t(1) - omega) * pi[c], tol) << "shear " << c;
            }
        }

        template <class Lattice> void check_random()
        {
            std::mt19937_64 rng(0xc0def00du);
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

        TEST(CumulantRule, WholeTensorRelaxesIn2D)
        {
            check_one<core::lattice::D2Q9>({real_t(0.3), real_t(-0.2), real_t(0.15)}, real_t(1.3));
            check_random<core::lattice::D2Q9>();
        }

        TEST(CumulantRule, TraceAndDeviatorSplit3D)
        {
            check_one<core::lattice::D3Q19>(
                {real_t(0.3), real_t(-0.2), real_t(0.1), real_t(0.05), real_t(0.02), real_t(-0.04)},
                real_t(1.3));
            check_random<core::lattice::D3Q19>();
            check_random<core::lattice::D3Q27>();
        }

    } // namespace
} // namespace opencal
