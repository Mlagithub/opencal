#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/dynamics/rules/bgk_rule.hpp>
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

        constexpr real_t kMomentTol = real_t(512) * std::numeric_limits<real_t>::epsilon();

        template <class Lattice>
        std::array<real_t, Lattice::Q> sample_equilibrium(real_t rho,
                                                          const std::array<real_t, Lattice::D> &u)
        {
            std::array<real_t, Lattice::Q> feq{};
            dynamics::rules::equilibrium<Lattice>(rho, u.data(), feq.data());
            return feq;
        }

        /// Mass, momentum, second and third moment of the second-order equilibrium.
        ///
        /// The third-moment reference is built from the lattice weight tensor alone:
        /// the rank-3 weight moment and the rank-5 term of the expansion vanish under
        /// central symmetry, so M3[a][b][c] = (rho / cs^2) * u[d] * T4[d][a][b][c]
        /// with T4[d][a][b][c] = sum_i w_i c_d c_a c_b c_c.  That keeps the check
        /// independent of how the equilibrium polynomial is evaluated and also covers
        /// D3Q19, whose rank-4 weight tensor is not fully isotropic.
        template <class Lattice>
        void check_equilibrium_moments(real_t rho, const std::array<real_t, Lattice::D> &u)
        {
            constexpr int D = Lattice::D;
            constexpr int Q = Lattice::Q;

            const auto feq = sample_equilibrium<Lattice>(rho, u);

            real_t mass = real_t(0);
            std::array<real_t, D> momentum{};
            std::array<std::array<real_t, D>, D> second{};
            std::array<real_t, D * D * D> third{};
            for (int i = 0; i < Q; ++i)
            {
                mass += feq[i];
                for (int a = 0; a < D; ++a)
                {
                    const real_t ca = static_cast<real_t>(Lattice::c_at(i, a));
                    momentum[a] += feq[i] * ca;
                    for (int b = 0; b < D; ++b)
                    {
                        const real_t cb = static_cast<real_t>(Lattice::c_at(i, b));
                        second[a][b] += feq[i] * ca * cb;
                        for (int c = 0; c < D; ++c)
                        {
                            const real_t cc = static_cast<real_t>(Lattice::c_at(i, c));
                            third[(a * D + b) * D + c] += feq[i] * ca * cb * cc;
                        }
                    }
                }
            }

            const real_t cs2 = Lattice::cs_sq;
            EXPECT_NEAR(mass, rho, kMomentTol);
            for (int a = 0; a < D; ++a)
                EXPECT_NEAR(momentum[a], rho * u[a], kMomentTol);
            for (int a = 0; a < D; ++a)
                for (int b = 0; b < D; ++b)
                {
                    const real_t expected =
                        rho * cs2 * (a == b ? real_t(1) : real_t(0)) + rho * u[a] * u[b];
                    EXPECT_NEAR(second[a][b], expected, kMomentTol);
                }

            // T4[d][a][b][c] for the lattice under test.
            std::array<real_t, D * D * D * D> t4{};
            for (int i = 0; i < Q; ++i)
            {
                const real_t w = Lattice::w_at(i);
                for (int d = 0; d < D; ++d)
                {
                    const real_t cd = static_cast<real_t>(Lattice::c_at(i, d));
                    for (int a = 0; a < D; ++a)
                    {
                        const real_t ca = static_cast<real_t>(Lattice::c_at(i, a));
                        for (int b = 0; b < D; ++b)
                        {
                            const real_t cb = static_cast<real_t>(Lattice::c_at(i, b));
                            for (int c = 0; c < D; ++c)
                            {
                                const real_t cc = static_cast<real_t>(Lattice::c_at(i, c));
                                t4[((d * D + a) * D + b) * D + c] += w * cd * ca * cb * cc;
                            }
                        }
                    }
                }
            }

            for (int a = 0; a < D; ++a)
                for (int b = 0; b < D; ++b)
                    for (int c = 0; c < D; ++c)
                    {
                        real_t expected = real_t(0);
                        for (int d = 0; d < D; ++d)
                            expected += u[d] * t4[((d * D + a) * D + b) * D + c];
                        expected *= rho / cs2;
                        EXPECT_NEAR(third[(a * D + b) * D + c], expected, kMomentTol)
                            << "M3(" << a << "," << b << "," << c << ")";
                    }
        }

        /// A set of asymmetric velocities with a fixed seed, so the invariants are
        /// checked on inputs that have no accidental axis alignment.
        template <class Lattice> void check_equilibrium_moments_random()
        {
            std::mt19937_64 rng(0x5eed1234u);
            std::uniform_real_distribution<real_t> rho_dist(real_t(0.8), real_t(1.2));
            std::uniform_real_distribution<real_t> u_dist(real_t(-0.05), real_t(0.05));

            for (int sample = 0; sample < 8; ++sample)
            {
                const real_t rho = rho_dist(rng);
                std::array<real_t, Lattice::D> u{};
                for (auto &value : u)
                    value = u_dist(rng);
                check_equilibrium_moments<Lattice>(rho, u);
            }
        }

        template <class Lattice> void check_relax_populations_matches_closed_form()
        {
            constexpr int Q = Lattice::Q;
            const real_t rho = real_t(1.05);
            std::array<real_t, Lattice::D> u{};
            u[0] = real_t(0.04);
            u[1] = real_t(-0.02);
            if constexpr (Lattice::D == 3)
                u[2] = real_t(0.015);

            const auto feq = sample_equilibrium<Lattice>(rho, u);

            std::array<real_t, Q> f{};
            for (int i = 0; i < Q; ++i)
                f[i] = feq[i] + real_t(0.01) * static_cast<real_t>((i % 7) - 3) - real_t(0.003);

            const real_t omega = real_t(1.3);
            std::array<real_t, Q> f_out{};
            dynamics::rules::relax_populations<Lattice>(f.data(), feq.data(), omega, f_out.data());

            for (int i = 0; i < Q; ++i)
            {
                const real_t expected = feq[i] + (real_t(1) - omega) * (f[i] - feq[i]);
                const real_t tol = real_t(64) * std::numeric_limits<real_t>::epsilon() *
                                   std::max(real_t(1), std::abs(f[i]));
                EXPECT_NEAR(f_out[i], expected, tol);
            }
        }

        /// The compact Pi layout has to be row-major over the independent upper
        /// triangle: xx, xy, yy for D=2 and xx, xy, xz, yy, yz, zz for D=3.
        template <class Lattice> void check_pi_layout_matches_row_major_upper_triangle()
        {
            constexpr int D = Lattice::D;
            using layout = opencal::representation::moment::MomentLayout<D>;

            int expected = 0;
            for (int a = 0; a < D; ++a)
                for (int b = a; b < D; ++b)
                {
                    EXPECT_EQ(layout::pi_index(a, b), expected);
                    EXPECT_EQ(layout::pi_index(b, a), expected);
                    ++expected;
                }
            EXPECT_EQ(layout::n_pi, expected);
            EXPECT_EQ(layout::n_pi, D * (D + 1) / 2);
        }

        template <class Lattice> void check_relax_pi_keeps_the_trace()
        {
            constexpr int D = Lattice::D;
            constexpr int n_pi = D * (D + 1) / 2;
            using layout = opencal::representation::moment::MomentLayout<D>;

            std::array<real_t, n_pi> pi{};
            for (int c = 0; c < n_pi; ++c)
                pi[c] = real_t(0.002) * static_cast<real_t>(c + 1);

            real_t trace_in = real_t(0);
            for (int a = 0; a < D; ++a)
                trace_in += pi[layout::pi_index(a, a)];
            EXPECT_GT(std::abs(trace_in), real_t(0));

            const real_t omega = real_t(0.7);
            std::array<real_t, n_pi> pi_post{};
            dynamics::rules::relax_pi<Lattice>(pi.data(), omega, pi_post.data());

            for (int c = 0; c < n_pi; ++c)
                EXPECT_DOUBLE_EQ(pi_post[c], (real_t(1) - omega) * pi[c]);

            real_t trace_post = real_t(0);
            for (int a = 0; a < D; ++a)
                trace_post += pi_post[layout::pi_index(a, a)];
            // BGK relaxes the trace with the same rate as the shear; it must not
            // project Pi onto its traceless part.
            EXPECT_NEAR(trace_post, (real_t(1) - omega) * trace_in, kMomentTol);
        }

        /// Random symmetric Pi with a forced non-zero trace.  Every component,
        /// diagonal and off-diagonal, has to scale by the same factor: a traceless
        /// projection would leave the trace ratio or the diagonal mean behind.
        template <class Lattice> void check_relax_pi_random_no_projection()
        {
            constexpr int D = Lattice::D;
            constexpr int n_pi = D * (D + 1) / 2;
            using layout = opencal::representation::moment::MomentLayout<D>;

            std::mt19937_64 rng(0xb6b6c0deu);
            std::uniform_real_distribution<real_t> pi_dist(real_t(-0.004), real_t(0.004));
            std::uniform_real_distribution<real_t> omega_dist(real_t(0.6), real_t(1.6));

            for (int sample = 0; sample < 8; ++sample)
            {
                std::array<real_t, n_pi> pi{};
                for (int a = 0; a < D; ++a)
                    for (int b = a; b < D; ++b)
                        pi[layout::pi_index(a, b)] = pi_dist(rng);
                pi[layout::pi_index(0, 0)] += real_t(0.002);

                const real_t omega = omega_dist(rng);
                const real_t scale = real_t(1) - omega;
                std::array<real_t, n_pi> pi_post{};
                dynamics::rules::relax_pi<Lattice>(pi.data(), omega, pi_post.data());

                for (int a = 0; a < D; ++a)
                    for (int b = a; b < D; ++b)
                    {
                        const int c = layout::pi_index(a, b);
                        EXPECT_NEAR(pi_post[c], scale * pi[c], kMomentTol) << "component " << c;
                    }

                real_t trace_in = real_t(0);
                real_t trace_post = real_t(0);
                for (int a = 0; a < D; ++a)
                {
                    trace_in += pi[layout::pi_index(a, a)];
                    trace_post += pi_post[layout::pi_index(a, a)];
                }
                EXPECT_GT(std::abs(trace_in), real_t(0));
                EXPECT_NEAR(trace_post, scale * trace_in, kMomentTol);

                if constexpr (D >= 2)
                    EXPECT_NEAR(pi_post[layout::pi_index(0, 0)] - pi_post[layout::pi_index(1, 1)],
                                scale * (pi[layout::pi_index(0, 0)] - pi[layout::pi_index(1, 1)]),
                                kMomentTol);
            }
        }

        TEST(RulesBgk, EquilibriumMomentsD2Q9)
        {
            const real_t rho = real_t(1.25);
            std::array<real_t, 2> u{real_t(0.03), real_t(-0.04)};
            check_equilibrium_moments<core::lattice::D2Q9>(rho, u);
        }

        TEST(RulesBgk, EquilibriumMomentsD3Q19)
        {
            const real_t rho = real_t(1.25);
            std::array<real_t, 3> u{real_t(0.03), real_t(-0.04), real_t(0.02)};
            check_equilibrium_moments<core::lattice::D3Q19>(rho, u);
        }

        TEST(RulesBgk, EquilibriumMomentsD3Q27)
        {
            const real_t rho = real_t(1.25);
            std::array<real_t, 3> u{real_t(0.03), real_t(-0.04), real_t(0.02)};
            check_equilibrium_moments<core::lattice::D3Q27>(rho, u);
        }

        TEST(RulesBgk, EquilibriumMomentsRandomD2Q9)
        {
            check_equilibrium_moments_random<core::lattice::D2Q9>();
        }

        TEST(RulesBgk, EquilibriumMomentsRandomD3Q19)
        {
            check_equilibrium_moments_random<core::lattice::D3Q19>();
        }

        TEST(RulesBgk, EquilibriumMomentsRandomD3Q27)
        {
            check_equilibrium_moments_random<core::lattice::D3Q27>();
        }

        TEST(RulesBgk, PiLayoutMatchesRowMajorUpperTriangle)
        {
            check_pi_layout_matches_row_major_upper_triangle<core::lattice::D2Q9>();
            check_pi_layout_matches_row_major_upper_triangle<core::lattice::D3Q19>();
            check_pi_layout_matches_row_major_upper_triangle<core::lattice::D3Q27>();
        }

        TEST(RulesBgk, RelaxPiRandomNoProjectionD2Q9)
        {
            check_relax_pi_random_no_projection<core::lattice::D2Q9>();
        }

        TEST(RulesBgk, RelaxPiRandomNoProjectionD3Q19)
        {
            check_relax_pi_random_no_projection<core::lattice::D3Q19>();
        }

        TEST(RulesBgk, RelaxPiRandomNoProjectionD3Q27)
        {
            check_relax_pi_random_no_projection<core::lattice::D3Q27>();
        }

        TEST(RulesBgk, RelaxPopulationsMatchesClosedFormD2Q9)
        {
            check_relax_populations_matches_closed_form<core::lattice::D2Q9>();
        }

        TEST(RulesBgk, RelaxPopulationsMatchesClosedFormD3Q19)
        {
            check_relax_populations_matches_closed_form<core::lattice::D3Q19>();
        }

        TEST(RulesBgk, RelaxPopulationsMatchesClosedFormD3Q27)
        {
            check_relax_populations_matches_closed_form<core::lattice::D3Q27>();
        }

        TEST(RulesBgk, RelaxPiKeepsTraceD2Q9)
        {
            check_relax_pi_keeps_the_trace<core::lattice::D2Q9>();
        }

        TEST(RulesBgk, RelaxPiKeepsTraceD3Q19)
        {
            check_relax_pi_keeps_the_trace<core::lattice::D3Q19>();
        }

        TEST(RulesBgk, RelaxPiKeepsTraceD3Q27)
        {
            check_relax_pi_keeps_the_trace<core::lattice::D3Q27>();
        }

    } // namespace
} // namespace opencal
