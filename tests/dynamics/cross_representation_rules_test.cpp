#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/dynamics/collision/pdf/bgk_collision.hpp>
#include <OpenCAL/dynamics/combinator/lift_to_moment_space.hpp>
#include <OpenCAL/dynamics/composed_collision.hpp>
#include <OpenCAL/dynamics/moment_collision_operator.hpp>
#include <OpenCAL/dynamics/relaxation/moment_relaxation_kernel.hpp>
#include <OpenCAL/dynamics/rules/bgk_rule.hpp>
#include <OpenCAL/dynamics/transform/central_moment_transform.hpp>
#include <OpenCAL/dynamics/transform/cumulant_transform.hpp>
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

        template <class Lattice>
        using pi_array = std::array<real_t, Lattice::D *(Lattice::D + 1) / 2>;

        /// Independent reference for the central-moment rule: traceless projection.
        struct CentralMomentReference
        {
            template <class Lattice>
            static pi_array<Lattice> apply(const pi_array<Lattice> &pi, real_t omega)
            {
                constexpr int D = Lattice::D;
                pi_array<Lattice> post{};
                const real_t relax = real_t(1) - omega;
                if constexpr (D == 2)
                {
                    post[0] = real_t(0.5) * relax * (pi[0] - pi[2]);
                    post[1] = relax * pi[1];
                    post[2] = -post[0];
                }
                else
                {
                    const real_t tr = pi[0] + pi[3] + pi[5];
                    const real_t third = tr / real_t(3);
                    post[0] = relax * (pi[0] - third);
                    post[1] = relax * pi[1];
                    post[2] = relax * pi[2];
                    post[3] = relax * (pi[3] - third);
                    post[4] = relax * pi[4];
                    post[5] = relax * (pi[5] - third);
                }
                return post;
            }
        };

        /// Independent reference for the cumulant rule: one rate in 2D, split
        /// shear/bulk rates in 3D.
        struct CumulantReference
        {
            template <class Lattice>
            static pi_array<Lattice> apply(const pi_array<Lattice> &pi, real_t omega)
            {
                constexpr int D = Lattice::D;
                constexpr real_t omega_bulk = real_t(1.19);
                pi_array<Lattice> post{};
                const real_t relax = real_t(1) - omega;
                if constexpr (D == 2)
                {
                    for (int c = 0; c < static_cast<int>(pi.size()); ++c)
                        post[c] = relax * pi[c];
                }
                else
                {
                    const real_t tr = pi[0] + pi[3] + pi[5];
                    const real_t third = tr / real_t(3);
                    const real_t bulk = (real_t(1) - omega_bulk) * third;
                    post[0] = relax * (pi[0] - third) + bulk;
                    post[1] = relax * pi[1];
                    post[2] = relax * pi[2];
                    post[3] = relax * (pi[3] - third) + bulk;
                    post[4] = relax * pi[4];
                    post[5] = relax * (pi[5] - third) + bulk;
                }
                return post;
            }
        };

        template <class Lattice, template <class> class Transform, class Reference>
        void check_case(real_t rho, const std::array<real_t, Lattice::D> &u,
                        const std::array<std::array<real_t, Lattice::D>, Lattice::D> &Pi,
                        real_t omega, const char *rule_name, bool with_moment)
        {
            constexpr int D = Lattice::D;
            constexpr int Q = Lattice::Q;
            constexpr real_t eps = std::numeric_limits<real_t>::epsilon();
            using layout = opencal::representation::moment::MomentLayout<D>;

            const real_t cs2 = Lattice::cs_sq;
            const real_t closure = real_t(0.5) / (cs2 * cs2);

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
                        projection += Pi[a][b] * (ca * cb - (a == b ? cs2 : real_t(0)));
                    }
                }
                f[i] = feq[i] + closure * Lattice::w_at(i) * projection;
            }

            pi_array<Lattice> pi{};
            for (int a = 0; a < D; ++a)
                for (int b = a; b < D; ++b)
                    pi[layout::pi_index(a, b)] = Pi[a][b];

            const auto pi_post = Reference::template apply<Lattice>(pi, omega);

            // Distribution-space path through the real transform composition.
            using Base =
                dynamics::LiftToMomentSpace<dynamics::BgkCollision<Lattice>, Transform<Lattice>>;
            using Op = dynamics::ComposedCollision<Lattice, Base>;
            Op pdf_op(omega);

            core::Vector<real_t, D> u_vec;
            core::Vector<real_t, D> zero_force;
            for (int d = 0; d < D; ++d)
                u_vec[d] = u[d];

            const std::array<real_t, Q> f_pdf = pdf_op.relax(f, rho, u_vec, zero_force);

            std::array<real_t, Q> f_moment{};
            if (with_moment)
            {
                std::vector<std::uint8_t> solid(1, std::uint8_t{0});
                typename dynamics::relaxation::MomentRelaxationKernel<Lattice>::Grid grid;
                grid.nx = grid.ny = grid.nz = 1;
                grid.periodic = {true, true, true};

                dynamics::relaxation::MomentRelaxationKernel<Lattice> kernel(grid, solid, omega);
                kernel.set_collision(
                    dynamics::make_moment_collision<Lattice, real_t, real_t,
                                                    dynamics::relaxation::NoSgs, false>(
                        rule_name, omega, dynamics::relaxation::NoSgs{}, solid),
                    rule_name);

                opencal::representation::moment::MomentStorage<D> storage(1);
                opencal::representation::moment::MomentView<D> cur(storage.current());
                cur.set_rho(0, rho);
                for (int d = 0; d < D; ++d)
                    cur.set_u(0, d, u[d]);
                for (int a = 0; a < D; ++a)
                    for (int b = a; b < D; ++b)
                        cur.set_pi(0, a, b, Pi[a][b]);

                kernel.stage_i_collide(cur);
                for (int i = 0; i < Q; ++i)
                    f_moment[i] = kernel.reconstruct_post(cur, 0, i);
            }

            for (int i = 0; i < Q; ++i)
            {
                real_t projection = real_t(0);
                for (int a = 0; a < D; ++a)
                {
                    const real_t ca = static_cast<real_t>(Lattice::c_at(i, a));
                    for (int b = 0; b < D; ++b)
                    {
                        const real_t cb = static_cast<real_t>(Lattice::c_at(i, b));
                        projection += pi_post[layout::pi_index(a, b)] *
                                      (ca * cb - (a == b ? cs2 : real_t(0)));
                    }
                }
                const real_t expected = feq[i] + closure * Lattice::w_at(i) * projection;
                const real_t tol = real_t(1024) * eps * std::max(real_t(1), std::abs(expected));

                EXPECT_NEAR(f_pdf[i], expected, tol) << "PDF direction " << i;
                if (with_moment)
                    EXPECT_NEAR(f_moment[i], expected, tol) << "Moment direction " << i;
            }
        }

        template <class Lattice, template <class> class Transform, class Reference>
        void check_case_random(const char *rule_name, bool with_moment)
        {
            constexpr int D = Lattice::D;

            std::mt19937_64 rng(0x1234abcdu);
            std::uniform_real_distribution<real_t> rho_dist(real_t(0.9), real_t(1.1));
            std::uniform_real_distribution<real_t> u_dist(real_t(-0.04), real_t(0.04));
            std::uniform_real_distribution<real_t> pi_dist(real_t(-0.003), real_t(0.003));
            std::uniform_real_distribution<real_t> omega_dist(real_t(0.7), real_t(1.5));

            for (int sample = 0; sample < 4; ++sample)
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
                // Keep a non-zero trace so the deviatoric projection is exercised.
                Pi[0][0] += real_t(0.002);

                check_case<Lattice, Transform, Reference>(rho, u, Pi, omega_dist(rng), rule_name,
                                                          with_moment);
            }
        }

        TEST(CrossRepresentationRules, CentralMomentD2Q9)
        {
            using L = core::lattice::D2Q9;
            check_case<L, dynamics::CentralMomentTransform, CentralMomentReference>(
                real_t(1.1), {real_t(0.02), real_t(-0.03)},
                {{{real_t(0.004), real_t(0.0015)}, {real_t(0.0015), real_t(-0.001)}}}, real_t(1.2),
                "CentralMoment", true);
            check_case_random<L, dynamics::CentralMomentTransform, CentralMomentReference>(
                "CentralMoment", true);
        }

        TEST(CrossRepresentationRules, CentralMomentD3Q19)
        {
            using L = core::lattice::D3Q19;
            check_case<L, dynamics::CentralMomentTransform, CentralMomentReference>(
                real_t(1.1), {real_t(0.02), real_t(-0.03), real_t(0.01)},
                {{{real_t(0.004), real_t(0.0015), real_t(-0.0008)},
                  {real_t(0.0015), real_t(-0.001), real_t(0.0011)},
                  {real_t(-0.0008), real_t(0.0011), real_t(0.002)}}},
                real_t(1.2), "CentralMoment", true);
            check_case_random<L, dynamics::CentralMomentTransform, CentralMomentReference>(
                "CentralMoment", true);
        }

        TEST(CrossRepresentationRules, CentralMomentD3Q27)
        {
            using L = core::lattice::D3Q27;
            check_case<L, dynamics::CentralMomentTransform, CentralMomentReference>(
                real_t(1.1), {real_t(0.02), real_t(-0.03), real_t(0.01)},
                {{{real_t(0.004), real_t(0.0015), real_t(-0.0008)},
                  {real_t(0.0015), real_t(-0.001), real_t(0.0011)},
                  {real_t(-0.0008), real_t(0.0011), real_t(0.002)}}},
                real_t(1.2), "CentralMoment", true);
            check_case_random<L, dynamics::CentralMomentTransform, CentralMomentReference>(
                "CentralMoment", true);
        }

        TEST(CrossRepresentationRules, CumulantD2Q9Pdf)
        {
            using L = core::lattice::D2Q9;
            check_case<L, dynamics::CumulantTransform, CumulantReference>(
                real_t(1.1), {real_t(0.02), real_t(-0.03)},
                {{{real_t(0.004), real_t(0.0015)}, {real_t(0.0015), real_t(-0.001)}}}, real_t(1.2),
                "Cumulant", false);
            check_case_random<L, dynamics::CumulantTransform, CumulantReference>("Cumulant", false);
        }

        TEST(CrossRepresentationRules, CumulantD3Q19)
        {
            using L = core::lattice::D3Q19;
            check_case<L, dynamics::CumulantTransform, CumulantReference>(
                real_t(1.1), {real_t(0.02), real_t(-0.03), real_t(0.01)},
                {{{real_t(0.004), real_t(0.0015), real_t(-0.0008)},
                  {real_t(0.0015), real_t(-0.001), real_t(0.0011)},
                  {real_t(-0.0008), real_t(0.0011), real_t(0.002)}}},
                real_t(1.2), "Cumulant", true);
            check_case_random<L, dynamics::CumulantTransform, CumulantReference>("Cumulant", true);
        }

        TEST(CrossRepresentationRules, CumulantD3Q27)
        {
            using L = core::lattice::D3Q27;
            check_case<L, dynamics::CumulantTransform, CumulantReference>(
                real_t(1.1), {real_t(0.02), real_t(-0.03), real_t(0.01)},
                {{{real_t(0.004), real_t(0.0015), real_t(-0.0008)},
                  {real_t(0.0015), real_t(-0.001), real_t(0.0011)},
                  {real_t(-0.0008), real_t(0.0011), real_t(0.002)}}},
                real_t(1.2), "Cumulant", true);
            check_case_random<L, dynamics::CumulantTransform, CumulantReference>("Cumulant", true);
        }

    } // namespace
} // namespace opencal
