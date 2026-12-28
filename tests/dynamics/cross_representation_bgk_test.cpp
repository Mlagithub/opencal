#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/dynamics/collision/pdf/bgk_collision.hpp>
#include <OpenCAL/dynamics/relaxation/moment_relaxation_kernel.hpp>
#include <OpenCAL/dynamics/rules/bgk_rule.hpp>
#include <OpenCAL/representation/moment/storage.hpp>
#include <OpenCAL/representation/moment/view.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

namespace opencal
{
    namespace
    {

        using core::real_t;

        /// A second-order-closed distribution must relax identically whether the
        /// adapter keeps it in distribution space or relaxes the second moment and
        /// reconstructs.  The tolerance is a few dozen ulps of the larger operand,
        /// which is the gap between the two algebraically equal evaluation orders.
        template <class Lattice> void check_cross_representation()
        {
            constexpr int D = Lattice::D;
            constexpr int Q = Lattice::Q;
            constexpr int n_pi = D * (D + 1) / 2;
            using layout = opencal::representation::moment::MomentLayout<D>;

            const real_t rho = real_t(1.1);
            std::array<real_t, D> u{};
            u[0] = real_t(0.02);
            u[1] = real_t(-0.03);
            if constexpr (D == 3)
                u[2] = real_t(0.01);

            // Symmetric Pi with a non-zero trace and non-zero off-diagonal entries.
            std::array<std::array<real_t, D>, D> Pi{};
            Pi[0][0] = real_t(0.004);
            Pi[1][1] = real_t(-0.001);
            if constexpr (D == 3)
                Pi[2][2] = real_t(0.002);
            Pi[0][1] = Pi[1][0] = real_t(0.0015);
            if constexpr (D == 3)
            {
                Pi[0][2] = Pi[2][0] = real_t(-0.0008);
                Pi[1][2] = Pi[2][1] = real_t(0.0011);
            }

            const real_t cs2 = Lattice::cs_sq;

            // f = feq + 4.5 w Pi : (c c - cs^2 I), the second-order closure.
            std::array<real_t, Q> feq{};
            std::array<real_t, Q> f{};
            dynamics::rules::equilibrium<Lattice>(rho, u.data(), feq.data());
            for (int i = 0; i < Q; ++i)
            {
                real_t projection = real_t(0);
                for (int a = 0; a < D; ++a)
                {
                    const real_t ca = static_cast<real_t>(Lattice::c_at(i, a));
                    for (int b = 0; b < D; ++b)
                    {
                        const real_t cb = static_cast<real_t>(Lattice::c_at(i, b));
                        const real_t cc = ca * cb - (a == b ? cs2 : real_t(0));
                        projection += Pi[a][b] * cc;
                    }
                }
                f[i] = feq[i] + real_t(4.5) * Lattice::w_at(i) * projection;
            }

            const real_t omega = real_t(1.2);

            // Distribution-space path.
            std::array<real_t, Q> f_pdf{};
            dynamics::rules::relax_populations<Lattice>(f.data(), feq.data(), omega, f_pdf.data());

            // Moment-space path: relax the compact Pi, then reconstruct.
            std::array<real_t, n_pi> pi{};
            for (int a = 0; a < D; ++a)
                for (int b = a; b < D; ++b)
                    pi[layout::pi_index(a, b)] = Pi[a][b];

            std::array<real_t, n_pi> pi_post{};
            dynamics::rules::relax_pi<Lattice>(pi.data(), omega, pi_post.data());
            // BGK has one rate, so the trace relaxes just like the shear.
            real_t trace_in = pi[layout::pi_index(0, 0)] + pi[layout::pi_index(1, 1)];
            real_t trace_post = pi_post[layout::pi_index(0, 0)] + pi_post[layout::pi_index(1, 1)];
            if constexpr (D == 3)
            {
                trace_in += pi[layout::pi_index(2, 2)];
                trace_post += pi_post[layout::pi_index(2, 2)];
            }
            EXPECT_GT(std::abs(trace_in), real_t(0));
            EXPECT_NEAR(trace_post, (real_t(1) - omega) * trace_in,
                        real_t(1e3) * std::numeric_limits<real_t>::epsilon());

            std::array<real_t, Q> f_moment{};
            for (int i = 0; i < Q; ++i)
            {
                real_t projection = real_t(0);
                for (int a = 0; a < D; ++a)
                {
                    const real_t ca = static_cast<real_t>(Lattice::c_at(i, a));
                    for (int b = 0; b < D; ++b)
                    {
                        const real_t cb = static_cast<real_t>(Lattice::c_at(i, b));
                        const real_t cc = ca * cb - (a == b ? cs2 : real_t(0));
                        projection += pi_post[layout::pi_index(a, b)] * cc;
                    }
                }
                f_moment[i] = feq[i] + real_t(4.5) * Lattice::w_at(i) * projection;
            }

            for (int i = 0; i < Q; ++i)
            {
                const real_t tol = real_t(64) * std::numeric_limits<real_t>::epsilon() *
                                   std::max(real_t(1), std::abs(f_pdf[i]));
                EXPECT_NEAR(f_pdf[i], f_moment[i], tol) << "direction " << i;
            }

            // Both paths keep mass and momentum; the non-equilibrium part has zero
            // zeroth and first moments because it is built from (c c - cs^2 I).
            const real_t tol = real_t(512) * std::numeric_limits<real_t>::epsilon();
            std::array<real_t, D> momentum_pdf{};
            std::array<real_t, D> momentum_moment{};
            real_t mass_pdf = real_t(0);
            real_t mass_moment = real_t(0);
            for (int i = 0; i < Q; ++i)
            {
                mass_pdf += f_pdf[i];
                mass_moment += f_moment[i];
                for (int a = 0; a < D; ++a)
                {
                    const real_t ca = static_cast<real_t>(Lattice::c_at(i, a));
                    momentum_pdf[a] += f_pdf[i] * ca;
                    momentum_moment[a] += f_moment[i] * ca;
                }
            }

            EXPECT_NEAR(mass_pdf, rho, tol);
            EXPECT_NEAR(mass_moment, rho, tol);
            for (int a = 0; a < D; ++a)
            {
                EXPECT_NEAR(momentum_pdf[a], rho * u[a], tol);
                EXPECT_NEAR(momentum_moment[a], rho * u[a], tol);
            }
        }

        TEST(CrossRepresentationBgk, D2Q9)
        {
            check_cross_representation<core::lattice::D2Q9>();
        }

        TEST(CrossRepresentationBgk, D3Q19)
        {
            check_cross_representation<core::lattice::D3Q19>();
        }

        TEST(CrossRepresentationBgk, D3Q27)
        {
            check_cross_representation<core::lattice::D3Q27>();
        }

        /// Independent second-order equilibrium: written from the lattice weight,
        /// velocity and speed of sound only, never from the rule under test.
        template <class Lattice> real_t reference_equilibrium(int i, real_t rho, const real_t *u)
        {
            constexpr int D = Lattice::D;
            const real_t cs2 = Lattice::cs_sq;

            real_t cu = real_t(0);
            real_t u2 = real_t(0);
            for (int d = 0; d < D; ++d)
            {
                cu += static_cast<real_t>(Lattice::c_at(i, d)) * u[d];
                u2 += u[d] * u[d];
            }
            return Lattice::w_at(i) * rho *
                   (real_t(1) + cu / cs2 + real_t(0.5) * cu * cu / (cs2 * cs2) -
                    real_t(0.5) * u2 / cs2);
        }

        /// Drive the real PDF adapter (zero body force) and the real moment kernel
        /// (stage-I relax plus reconstruction) from the same second-order-closed
        /// distribution, then compare each direction against each other and against
        /// the independently evaluated update.
        template <class Lattice>
        void check_adapters_agree(real_t rho, const std::array<real_t, Lattice::D> &u,
                                  const std::array<std::array<real_t, Lattice::D>, Lattice::D> &Pi,
                                  real_t omega)
        {
            constexpr int D = Lattice::D;
            constexpr int Q = Lattice::Q;
            using layout = opencal::representation::moment::MomentLayout<D>;

            const real_t cs2 = Lattice::cs_sq;
            // 1 / (2 cs^4): the coefficient that maps Pi to the non-equilibrium part.
            const real_t closure = real_t(0.5) / (cs2 * cs2);

            std::array<real_t, Q> feq{};
            std::array<real_t, Q> f{};
            for (int i = 0; i < Q; ++i)
            {
                feq[i] = reference_equilibrium<Lattice>(i, rho, u.data());

                real_t projection = real_t(0);
                for (int a = 0; a < D; ++a)
                {
                    const real_t ca = static_cast<real_t>(Lattice::c_at(i, a));
                    for (int b = 0; b < D; ++b)
                    {
                        const real_t cb = static_cast<real_t>(Lattice::c_at(i, b));
                        projection += Pi[a][b] * (ca * cb - (a == b ? cs2 : real_t(0)));
                    }
                }
                f[i] = feq[i] + closure * Lattice::w_at(i) * projection;
            }

            // PDF representation: the production collision leaf, with no force.
            dynamics::BgkCollision<Lattice> pdf_rule(omega);
            static_assert(!dynamics::BgkCollision<Lattice>::moment_space,
                          "the PDF BGK leaf has to stay in distribution space");
            std::array<real_t, D> zero_force{};
            std::array<real_t, Q> f_pdf{};
            pdf_rule(f.data(), rho, u.data(), zero_force.data(), nullptr, f_pdf.data());

            // Moment representation: real stage-I relaxation on a one-node periodic
            // grid, followed by the real reconstruction the gather stage reads.
            std::vector<std::uint8_t> solid(1, std::uint8_t{0});
            opencal::representation::moment::MomentStorage<D> storage(1);
            opencal::representation::moment::MomentView<D> cur(storage.current());
            cur.set_rho(0, rho);
            for (int d = 0; d < D; ++d)
                cur.set_u(0, d, u[d]);
            for (int a = 0; a < D; ++a)
                for (int b = a; b < D; ++b)
                    cur.set_pi(0, a, b, Pi[a][b]);

            typename opencal::dynamics::relaxation::MomentRelaxationKernel<Lattice>::Grid grid;
            grid.nx = 1;
            grid.ny = 1;
            grid.nz = 1;
            grid.periodic = {true, true, true};

            opencal::dynamics::relaxation::MomentRelaxationKernel<Lattice> kernel(grid, solid,
                                                                                  omega);
            kernel.stage_i_collide(cur);

            std::array<real_t, Q> f_moment{};
            for (int i = 0; i < Q; ++i)
                f_moment[i] = kernel.reconstruct_post(cur, 0, i);

            // Pi must round-trip through the storage layout unchanged before the
            // relaxation, so the comparison below also covers the compact mapping.
            for (int a = 0; a < D; ++a)
                for (int b = a; b < D; ++b)
                    EXPECT_DOUBLE_EQ(cur.pi(0, layout::pi_index(a, b)), Pi[a][b]);

            for (int i = 0; i < Q; ++i)
            {
                const real_t neq = f[i] - feq[i];
                const real_t expected = feq[i] + (real_t(1) - omega) * neq;
                const real_t tol = real_t(1024) * std::numeric_limits<real_t>::epsilon() *
                                   std::max(real_t(1), std::abs(expected));

                EXPECT_NEAR(f_pdf[i], expected, tol) << "PDF direction " << i;
                EXPECT_NEAR(f_moment[i], expected, tol) << "Moment direction " << i;
                EXPECT_NEAR(f_moment[i], f_pdf[i], tol) << "direction " << i;
            }
        }

        template <class Lattice> void check_adapters_agree_random()
        {
            constexpr int D = Lattice::D;

            std::mt19937_64 rng(0xc0ffee5eu);
            std::uniform_real_distribution<real_t> rho_dist(real_t(0.9), real_t(1.1));
            std::uniform_real_distribution<real_t> u_dist(real_t(-0.04), real_t(0.04));
            std::uniform_real_distribution<real_t> pi_dist(real_t(-0.003), real_t(0.003));
            std::uniform_real_distribution<real_t> omega_dist(real_t(0.7), real_t(1.5));

            for (int sample = 0; sample < 6; ++sample)
            {
                const real_t rho = rho_dist(rng);
                std::array<real_t, D> u{};
                for (auto &value : u)
                    value = u_dist(rng);

                std::array<std::array<real_t, D>, D> Pi{};
                for (int a = 0; a < D; ++a)
                    for (int b = a; b < D; ++b)
                    {
                        Pi[a][b] = pi_dist(rng);
                        Pi[b][a] = Pi[a][b];
                    }
                // Force a non-zero trace so a traceless projection would be visible.
                Pi[0][0] += real_t(0.002);

                check_adapters_agree<Lattice>(rho, u, Pi, omega_dist(rng));
            }
        }

        TEST(CrossRepresentationBgk, AdapterAgreementD2Q9)
        {
            check_adapters_agree<core::lattice::D2Q9>(
                real_t(1.1), {real_t(0.02), real_t(-0.03)},
                {{{real_t(0.004), real_t(0.0015)}, {real_t(0.0015), real_t(-0.001)}}}, real_t(1.2));
        }

        TEST(CrossRepresentationBgk, AdapterAgreementD3Q19)
        {
            check_adapters_agree<core::lattice::D3Q19>(
                real_t(1.1), {real_t(0.02), real_t(-0.03), real_t(0.01)},
                {{{real_t(0.004), real_t(0.0015), real_t(-0.0008)},
                  {real_t(0.0015), real_t(-0.001), real_t(0.0011)},
                  {real_t(-0.0008), real_t(0.0011), real_t(0.002)}}},
                real_t(1.2));
        }

        TEST(CrossRepresentationBgk, AdapterAgreementD3Q27)
        {
            check_adapters_agree<core::lattice::D3Q27>(
                real_t(1.1), {real_t(0.02), real_t(-0.03), real_t(0.01)},
                {{{real_t(0.004), real_t(0.0015), real_t(-0.0008)},
                  {real_t(0.0015), real_t(-0.001), real_t(0.0011)},
                  {real_t(-0.0008), real_t(0.0011), real_t(0.002)}}},
                real_t(1.2));
        }

        TEST(CrossRepresentationBgk, AdapterAgreementRandomD2Q9)
        {
            check_adapters_agree_random<core::lattice::D2Q9>();
        }

        TEST(CrossRepresentationBgk, AdapterAgreementRandomD3Q19)
        {
            check_adapters_agree_random<core::lattice::D3Q19>();
        }

        TEST(CrossRepresentationBgk, AdapterAgreementRandomD3Q27)
        {
            check_adapters_agree_random<core::lattice::D3Q27>();
        }

        /// With a zero Pi both paths must reproduce the equilibrium only; this pins
        /// the "no Pi round trip changes the PDF fast path" property.
        TEST(CrossRepresentationBgk, ZeroPiReturnsEquilibrium)
        {
            using Lattice = core::lattice::D3Q19;
            std::array<std::array<real_t, 3>, 3> zero{};
            check_adapters_agree<Lattice>(real_t(1.0), {real_t(0.01), real_t(-0.02), real_t(0.005)},
                                          zero, real_t(1.4));
        }

    } // namespace
} // namespace opencal
