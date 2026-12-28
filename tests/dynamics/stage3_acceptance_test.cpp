// Independent acceptance checks for the shared second-moment rules.
//
// Every expected value below is written from the definition of the rule
// (traceless projection, or shear/bulk split) and the standard second-order
// Hermite closure, not from the implementation under test.

#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/dynamics/collision/pdf/bgk_collision.hpp>
#include <OpenCAL/dynamics/combinator/lift_to_moment_space.hpp>
#include <OpenCAL/dynamics/composed_collision.hpp>
#include <OpenCAL/dynamics/moment_collision_operator.hpp>
#include <OpenCAL/dynamics/relaxation/moment_relaxation_kernel.hpp>
#include <OpenCAL/dynamics/rules/central_moment_rule.hpp>
#include <OpenCAL/dynamics/rules/cumulant_rule.hpp>
#include <OpenCAL/dynamics/transform/central_moment_transform.hpp>
#include <OpenCAL/dynamics/transform/cumulant_transform.hpp>
#include <OpenCAL/representation/moment/storage.hpp>
#include <OpenCAL/representation/moment/view.hpp>

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <type_traits>
#include <vector>

namespace opencal
{
    namespace
    {

        using core::real_t;

        /// Bulk rate the three-dimensional cumulant rule is specified with.
        constexpr real_t kBulkRate = real_t(1.19);

        /// Round-off budget of the build's compute precision.
        constexpr real_t kTol = std::is_same_v<real_t, float> ? real_t(1e-6) : real_t(1e-12);

        template <class Lattice>
        using tensor = std::array<std::array<real_t, Lattice::D>, Lattice::D>;

        template <class Lattice>
        using pi_pack = std::array<real_t, Lattice::D *(Lattice::D + 1) / 2>;

        template <class Lattice> real_t trace(const tensor<Lattice> &t)
        {
            real_t sum = real_t(0);
            for (int a = 0; a < Lattice::D; ++a)
                sum += t[a][a];
            return sum;
        }

        /// Second-order equilibrium written with the textbook coefficients
        /// (3, 4.5, 1.5) on a lattice whose speed of sound squared is 1/3.
        template <class Lattice> real_t equilibrium_reference(int i, real_t rho, const real_t u[])
        {
            real_t cu = real_t(0);
            real_t u2 = real_t(0);
            for (int d = 0; d < Lattice::D; ++d)
            {
                cu += static_cast<real_t>(Lattice::c_at(i, d)) * u[d];
                u2 += u[d] * u[d];
            }
            return Lattice::w_at(i) * rho *
                   (real_t(1) + real_t(3) * cu + real_t(4.5) * cu * cu - real_t(1.5) * u2);
        }

        /// f = feq + 4.5 w Pi : (c c - cs^2 I): a distribution whose only
        /// non-equilibrium content is the requested second moment.
        template <class Lattice>
        std::array<real_t, Lattice::Q> closed_distribution(real_t rho, const tensor<Lattice> &Pi,
                                                           const real_t u[])
        {
            constexpr int D = Lattice::D;
            constexpr real_t cs2 = real_t(1) / real_t(3);
            std::array<real_t, Lattice::Q> f{};
            for (int i = 0; i < Lattice::Q; ++i)
            {
                real_t projection = real_t(0);
                for (int a = 0; a < D; ++a)
                {
                    const real_t ca = static_cast<real_t>(Lattice::c_at(i, a));
                    for (int b = 0; b < D; ++b)
                    {
                        const real_t cb = static_cast<real_t>(Lattice::c_at(i, b));
                        const real_t shape = ca * cb - (a == b ? cs2 : real_t(0));
                        projection += Pi[a][b] * shape;
                    }
                }
                f[i] = equilibrium_reference<Lattice>(i, rho, u) +
                       real_t(4.5) * Lattice::w_at(i) * projection;
            }
            return f;
        }

        /// Recover the non-equilibrium central second moment from a distribution.
        template <class Lattice>
        tensor<Lattice> non_equilibrium_second_moment(const std::array<real_t, Lattice::Q> &f,
                                                      real_t rho, const real_t u[])
        {
            constexpr int D = Lattice::D;
            constexpr real_t cs2 = real_t(1) / real_t(3);
            tensor<Lattice> m{};
            for (int i = 0; i < Lattice::Q; ++i)
            {
                for (int a = 0; a < D; ++a)
                {
                    const real_t ca = static_cast<real_t>(Lattice::c_at(i, a));
                    for (int b = 0; b < D; ++b)
                    {
                        const real_t cb = static_cast<real_t>(Lattice::c_at(i, b));
                        m[a][b] += f[i] * ca * cb;
                    }
                }
            }
            for (int a = 0; a < D; ++a)
                for (int b = 0; b < D; ++b)
                    m[a][b] -= rho * ((a == b ? cs2 : real_t(0)) + u[a] * u[b]);
            return m;
        }

        /// Traceless projection: Pi_post = (1 - omega) (Pi - tr(Pi)/D I).
        template <class Lattice>
        tensor<Lattice> expected_central_moment(const tensor<Lattice> &Pi, real_t omega)
        {
            constexpr int D = Lattice::D;
            const real_t tr = trace<Lattice>(Pi);
            tensor<Lattice> out{};
            for (int a = 0; a < D; ++a)
                for (int b = 0; b < D; ++b)
                {
                    real_t target = Pi[a][b];
                    if (a == b)
                        target -= tr / real_t(D);
                    out[a][b] = (real_t(1) - omega) * target;
                }
            return out;
        }

        /// 2D: every component relaxes at the shear rate.  3D: the deviatoric part
        /// relaxes at omega and the trace at the bulk rate.
        template <class Lattice>
        tensor<Lattice> expected_cumulant(const tensor<Lattice> &Pi, real_t omega)
        {
            constexpr int D = Lattice::D;
            tensor<Lattice> out{};
            if constexpr (D == 2)
            {
                for (int a = 0; a < D; ++a)
                    for (int b = 0; b < D; ++b)
                        out[a][b] = (real_t(1) - omega) * Pi[a][b];
            }
            else
            {
                const real_t tr = trace<Lattice>(Pi);
                const real_t third = tr / real_t(3);
                for (int a = 0; a < D; ++a)
                    for (int b = 0; b < D; ++b)
                    {
                        if (a == b)
                            out[a][b] = (real_t(1) - omega) * (Pi[a][b] - third) +
                                        (real_t(1) - kBulkRate) * third;
                        else
                            out[a][b] = (real_t(1) - omega) * Pi[a][b];
                    }
            }
            return out;
        }

        template <class Lattice> pi_pack<Lattice> to_pack(const tensor<Lattice> &Pi)
        {
            using layout = opencal::representation::moment::MomentLayout<Lattice::D>;
            pi_pack<Lattice> packed{};
            for (int a = 0; a < Lattice::D; ++a)
                for (int b = a; b < Lattice::D; ++b)
                    packed[layout::pi_index(a, b)] = Pi[a][b];
            return packed;
        }

        template <class Lattice> tensor<Lattice> from_pack(const pi_pack<Lattice> &packed)
        {
            using layout = opencal::representation::moment::MomentLayout<Lattice::D>;
            tensor<Lattice> out{};
            for (int a = 0; a < Lattice::D; ++a)
                for (int b = 0; b < Lattice::D; ++b)
                    out[a][b] = packed[layout::pi_index(a, b)];
            return out;
        }

        /// The real distribution-space composition used by the PDF registry.
        template <class Lattice, template <class> class Transform>
        std::array<real_t, Lattice::Q> pdf_collide(const std::array<real_t, Lattice::Q> &f,
                                                   real_t rho, const real_t u[], real_t omega)
        {
            using Base =
                dynamics::LiftToMomentSpace<dynamics::BgkCollision<Lattice>, Transform<Lattice>>;
            using Op = dynamics::ComposedCollision<Lattice, Base>;
            Op op(omega);

            core::Vector<real_t, Lattice::D> u_vec;
            core::Vector<real_t, Lattice::D> zero_force;
            for (int d = 0; d < Lattice::D; ++d)
                u_vec[d] = u[d];

            return op.relax(f, rho, u_vec, zero_force);
        }

        /// The real moment kernel: stage I writes the relaxed Pi, reconstruct_post
        /// rebuilds the post-collision distribution.
        template <class Lattice>
        std::array<real_t, Lattice::Q> moment_reconstruct(real_t rho, const tensor<Lattice> &Pi,
                                                          const real_t u[], real_t omega,
                                                          const char *rule)
        {
            std::vector<std::uint8_t> solid(1, std::uint8_t{0});

            typename dynamics::relaxation::MomentRelaxationKernel<Lattice>::Grid grid;
            grid.nx = grid.ny = grid.nz = 1;
            grid.periodic = {true, true, true};

            dynamics::relaxation::MomentRelaxationKernel<Lattice> kernel(grid, solid, omega);
            kernel.set_collision(
                dynamics::make_moment_collision<Lattice, real_t, real_t,
                                                dynamics::relaxation::NoSgs, false>(
                    rule, omega, dynamics::relaxation::NoSgs{}, solid),
                rule);

            opencal::representation::moment::MomentStorage<Lattice::D> storage(1);
            opencal::representation::moment::MomentView<Lattice::D> cur(storage.current());
            cur.set_rho(0, rho);
            for (int d = 0; d < Lattice::D; ++d)
                cur.set_u(0, d, u[d]);
            for (int a = 0; a < Lattice::D; ++a)
                for (int b = a; b < Lattice::D; ++b)
                    cur.set_pi(0, a, b, Pi[a][b]);

            kernel.stage_i_collide(cur);
            std::array<real_t, Lattice::Q> out{};
            for (int i = 0; i < Lattice::Q; ++i)
                out[i] = kernel.reconstruct_post(cur, 0, i);
            return out;
        }

        template <class Lattice> real_t tolerance(real_t scale)
        {
            return real_t(8192) * std::numeric_limits<real_t>::epsilon() *
                   std::max(real_t(1), std::abs(scale));
        }

        // ── rule unit checks ────────────────────────────────────────────────────

        template <class Lattice>
        void check_rule_central_moment(real_t omega, const tensor<Lattice> &Pi)
        {
            const auto expected = expected_central_moment<Lattice>(Pi, omega);

            pi_pack<Lattice> packed = to_pack<Lattice>(Pi);
            pi_pack<Lattice> post{};
            dynamics::rules::central_moment::relax_pi<Lattice>(packed.data(), omega, post.data());
            const tensor<Lattice> actual = from_pack<Lattice>(post);

            real_t scale = real_t(1);
            for (real_t v : packed)
                scale = std::max(scale, std::abs(v));
            const real_t tol = tolerance<Lattice>(scale);

            EXPECT_NEAR(trace<Lattice>(actual), real_t(0), tol);
            for (int a = 0; a < Lattice::D; ++a)
                for (int b = 0; b < Lattice::D; ++b)
                    EXPECT_NEAR(actual[a][b], expected[a][b], tol) << "(" << a << "," << b << ")";
        }

        template <class Lattice> void check_rule_cumulant(real_t omega, const tensor<Lattice> &Pi)
        {
            const auto expected = expected_cumulant<Lattice>(Pi, omega);

            pi_pack<Lattice> packed = to_pack<Lattice>(Pi);
            pi_pack<Lattice> post{};
            dynamics::rules::cumulant::relax_pi<Lattice>(packed.data(), omega, post.data());
            const tensor<Lattice> actual = from_pack<Lattice>(post);

            real_t scale = real_t(1);
            for (real_t v : packed)
                scale = std::max(scale, std::abs(v));
            const real_t tol = tolerance<Lattice>(scale);

            for (int a = 0; a < Lattice::D; ++a)
                for (int b = 0; b < Lattice::D; ++b)
                    EXPECT_NEAR(actual[a][b], expected[a][b], tol) << "(" << a << "," << b << ")";

            if constexpr (Lattice::D == 3)
            {
                EXPECT_NEAR(trace<Lattice>(actual), (real_t(1) - kBulkRate) * trace<Lattice>(Pi),
                            tol);
            }
        }

        template <class Lattice> tensor<Lattice> random_symmetric_tensor(std::mt19937_64 &rng)
        {
            std::uniform_real_distribution<real_t> dist(real_t(-0.01), real_t(0.01));
            tensor<Lattice> t{};
            for (int a = 0; a < Lattice::D; ++a)
                for (int b = a; b < Lattice::D; ++b)
                {
                    t[a][b] = dist(rng);
                    t[b][a] = t[a][b];
                }
            // Force a non-zero trace so the projection/split is actually exercised.
            t[0][0] += real_t(0.003);
            return t;
        }

        // ── cross-representation check ─────────────────────────────────────────

        enum class RuleKind
        {
            CentralMoment,
            Cumulant
        };

        template <class Lattice>
        tensor<Lattice> expected_post(const tensor<Lattice> &Pi, real_t omega, RuleKind kind)
        {
            return kind == RuleKind::CentralMoment ? expected_central_moment<Lattice>(Pi, omega)
                                                   : expected_cumulant<Lattice>(Pi, omega);
        }

        template <class Lattice, template <class> class Transform>
        void check_cross_representation(RuleKind kind, const char *rule_name, bool moment_available,
                                        real_t rho, const real_t u[], const tensor<Lattice> &Pi,
                                        real_t omega)
        {
            const auto f = closed_distribution<Lattice>(rho, Pi, u);
            const auto relaxed_pi = expected_post<Lattice>(Pi, omega, kind);

            std::array<real_t, Lattice::Q> expected_f{};
            {
                const real_t cs2 = real_t(1) / real_t(3);
                for (int i = 0; i < Lattice::Q; ++i)
                {
                    real_t projection = real_t(0);
                    for (int a = 0; a < Lattice::D; ++a)
                    {
                        const real_t ca = static_cast<real_t>(Lattice::c_at(i, a));
                        for (int b = 0; b < Lattice::D; ++b)
                        {
                            const real_t cb = static_cast<real_t>(Lattice::c_at(i, b));
                            projection +=
                                (relaxed_pi[a][b]) * (ca * cb - (a == b ? cs2 : real_t(0)));
                        }
                    }
                    expected_f[i] = equilibrium_reference<Lattice>(i, rho, u) +
                                    real_t(4.5) * Lattice::w_at(i) * projection;
                }
            }

            const auto f_pdf = pdf_collide<Lattice, Transform>(f, rho, u, omega);
            for (int i = 0; i < Lattice::Q; ++i)
                EXPECT_NEAR(f_pdf[i], expected_f[i], tolerance<Lattice>(expected_f[i]))
                    << "PDF direction " << i << " rule " << rule_name;

            if (moment_available)
            {
                const auto f_moment = moment_reconstruct<Lattice>(rho, Pi, u, omega, rule_name);
                for (int i = 0; i < Lattice::Q; ++i)
                {
                    EXPECT_NEAR(f_moment[i], expected_f[i], tolerance<Lattice>(expected_f[i]))
                        << "Moment direction " << i << " rule " << rule_name;
                    EXPECT_NEAR(f_moment[i], f_pdf[i], tolerance<Lattice>(f_pdf[i]))
                        << "PDF/Moment direction " << i << " rule " << rule_name;
                }
            }
        }

        template <class Lattice, template <class> class Transform>
        void check_cross_representation_random(RuleKind kind, const char *rule_name,
                                               bool moment_available)
        {
            std::mt19937_64 rng(0x51a3c0deu);
            std::uniform_real_distribution<real_t> rho_dist(real_t(0.9), real_t(1.1));
            std::uniform_real_distribution<real_t> u_dist(real_t(-0.04), real_t(0.04));
            std::uniform_real_distribution<real_t> omega_dist(real_t(0.7), real_t(1.5));

            for (int sample = 0; sample < 6; ++sample)
            {
                const real_t rho = rho_dist(rng);
                std::array<real_t, Lattice::D> u{};
                for (auto &value : u)
                    value = u_dist(rng);
                check_cross_representation<Lattice, Transform>(
                    kind, rule_name, moment_available, rho, u.data(),
                    random_symmetric_tensor<Lattice>(rng), omega_dist(rng));
            }
        }

        // ── tests ──────────────────────────────────────────────────────────────

        TEST(Stage3Acceptance, CentralMomentRuleTraceless2D)
        {
            std::mt19937_64 rng(0xabcdef01u);
            std::uniform_real_distribution<real_t> omega_dist(real_t(0.7), real_t(1.6));
            for (int sample = 0; sample < 12; ++sample)
                check_rule_central_moment<core::lattice::D2Q9>(
                    omega_dist(rng), random_symmetric_tensor<core::lattice::D2Q9>(rng));
        }

        TEST(Stage3Acceptance, CentralMomentRuleTraceless3D)
        {
            std::mt19937_64 rng(0xabcdef02u);
            std::uniform_real_distribution<real_t> omega_dist(real_t(0.7), real_t(1.6));
            for (int sample = 0; sample < 12; ++sample)
            {
                check_rule_central_moment<core::lattice::D3Q19>(
                    omega_dist(rng), random_symmetric_tensor<core::lattice::D3Q19>(rng));
                check_rule_central_moment<core::lattice::D3Q27>(
                    omega_dist(rng), random_symmetric_tensor<core::lattice::D3Q27>(rng));
            }
        }

        TEST(Stage3Acceptance, CumulantRuleSplit2D)
        {
            std::mt19937_64 rng(0xabcdef03u);
            std::uniform_real_distribution<real_t> omega_dist(real_t(0.7), real_t(1.6));
            for (int sample = 0; sample < 12; ++sample)
                check_rule_cumulant<core::lattice::D2Q9>(
                    omega_dist(rng), random_symmetric_tensor<core::lattice::D2Q9>(rng));
        }

        TEST(Stage3Acceptance, CumulantRuleSplit3D)
        {
            std::mt19937_64 rng(0xabcdef04u);
            std::uniform_real_distribution<real_t> omega_dist(real_t(0.7), real_t(1.6));
            for (int sample = 0; sample < 12; ++sample)
            {
                check_rule_cumulant<core::lattice::D3Q19>(
                    omega_dist(rng), random_symmetric_tensor<core::lattice::D3Q19>(rng));
                check_rule_cumulant<core::lattice::D3Q27>(
                    omega_dist(rng), random_symmetric_tensor<core::lattice::D3Q27>(rng));
            }
        }

        TEST(Stage3Acceptance, CentralMomentPdfMatchesMoment2D)
        {
            const real_t rho = real_t(1.1);
            const std::array<real_t, 2> u{real_t(0.02), real_t(-0.03)};
            const tensor<core::lattice::D2Q9> Pi{{
                {real_t(0.004), real_t(0.0015)},
                {real_t(0.0015), real_t(-0.001)},
            }};
            check_cross_representation<core::lattice::D2Q9, dynamics::CentralMomentTransform>(
                RuleKind::CentralMoment, "CentralMoment", true, rho, u.data(), Pi, real_t(1.2));
            check_cross_representation_random<core::lattice::D2Q9,
                                              dynamics::CentralMomentTransform>(
                RuleKind::CentralMoment, "CentralMoment", true);
        }

        TEST(Stage3Acceptance, CentralMomentPdfMatchesMoment3D)
        {
            const real_t rho = real_t(1.1);
            const std::array<real_t, 3> u{real_t(0.02), real_t(-0.03), real_t(0.01)};
            const tensor<core::lattice::D3Q19> Pi{{
                {real_t(0.004), real_t(0.0015), real_t(-0.0008)},
                {real_t(0.0015), real_t(-0.001), real_t(0.0011)},
                {real_t(-0.0008), real_t(0.0011), real_t(0.002)},
            }};
            check_cross_representation<core::lattice::D3Q19, dynamics::CentralMomentTransform>(
                RuleKind::CentralMoment, "CentralMoment", true, rho, u.data(), Pi, real_t(1.2));
            check_cross_representation<core::lattice::D3Q27, dynamics::CentralMomentTransform>(
                RuleKind::CentralMoment, "CentralMoment", true, rho, u.data(),
                tensor<core::lattice::D3Q27>{{
                    {real_t(0.004), real_t(0.0015), real_t(-0.0008)},
                    {real_t(0.0015), real_t(-0.001), real_t(0.0011)},
                    {real_t(-0.0008), real_t(0.0011), real_t(0.002)},
                }},
                real_t(1.2));
            check_cross_representation_random<core::lattice::D3Q19,
                                              dynamics::CentralMomentTransform>(
                RuleKind::CentralMoment, "CentralMoment", true);
            check_cross_representation_random<core::lattice::D3Q27,
                                              dynamics::CentralMomentTransform>(
                RuleKind::CentralMoment, "CentralMoment", true);
        }

        TEST(Stage3Acceptance, CumulantPdfMatchesMoment)
        {
            const real_t rho = real_t(1.1);
            const std::array<real_t, 2> u2{real_t(0.02), real_t(-0.03)};
            const real_t cs2 = real_t(1) / real_t(3);
            (void)cs2;

            // D2Q9: the moment policy has no 2D cumulant, so only the PDF path is
            // checked against the independent split definition.
            check_cross_representation<core::lattice::D2Q9, dynamics::CumulantTransform>(
                RuleKind::Cumulant, "Cumulant", false, rho, u2.data(),
                tensor<core::lattice::D2Q9>{{
                    {real_t(0.004), real_t(0.0015)},
                    {real_t(0.0015), real_t(-0.001)},
                }},
                real_t(1.2));
            check_cross_representation_random<core::lattice::D2Q9, dynamics::CumulantTransform>(
                RuleKind::Cumulant, "Cumulant", false);

            const std::array<real_t, 3> u3{real_t(0.02), real_t(-0.03), real_t(0.01)};
            const tensor<core::lattice::D3Q19> Pi{{
                {real_t(0.004), real_t(0.0015), real_t(-0.0008)},
                {real_t(0.0015), real_t(-0.001), real_t(0.0011)},
                {real_t(-0.0008), real_t(0.0011), real_t(0.002)},
            }};
            check_cross_representation<core::lattice::D3Q19, dynamics::CumulantTransform>(
                RuleKind::Cumulant, "Cumulant", true, rho, u3.data(), Pi, real_t(1.2));
            check_cross_representation<core::lattice::D3Q27, dynamics::CumulantTransform>(
                RuleKind::Cumulant, "Cumulant", true, rho, u3.data(),
                tensor<core::lattice::D3Q27>{{
                    {real_t(0.004), real_t(0.0015), real_t(-0.0008)},
                    {real_t(0.0015), real_t(-0.001), real_t(0.0011)},
                    {real_t(-0.0008), real_t(0.0011), real_t(0.002)},
                }},
                real_t(1.2));
            check_cross_representation_random<core::lattice::D3Q19, dynamics::CumulantTransform>(
                RuleKind::Cumulant, "Cumulant", true);
            check_cross_representation_random<core::lattice::D3Q27, dynamics::CumulantTransform>(
                RuleKind::Cumulant, "Cumulant", true);
        }

        TEST(Stage3Acceptance, PdfCentralMoment2DTraceIsZeroAfterCollision)
        {
            using L = core::lattice::D2Q9;
            const real_t rho = real_t(1.1);
            const std::array<real_t, 2> u{real_t(0.03), real_t(-0.02)};
            const tensor<L> Pi{{
                {real_t(0.010), real_t(0.0015)},
                {real_t(0.0015), real_t(-0.004)},
            }};
            const real_t omega = real_t(1.2);
            const real_t trace_in = trace<L>(Pi);
            EXPECT_TRUE(trace_in > real_t(1e-3));

            const auto f = closed_distribution<L>(rho, Pi, u.data());
            const auto f_post =
                pdf_collide<L, dynamics::CentralMomentTransform>(f, rho, u.data(), omega);
            const auto post = non_equilibrium_second_moment<L>(f_post, rho, u.data());

            // Central moment: the trace is removed exactly, not relaxed to equilibrium.
            EXPECT_NEAR(trace<L>(post), real_t(0), kTol);
            // The old semantics would have left (1 - omega) * trace_in here.
            EXPECT_GT(std::abs(trace<L>(post) - (real_t(1) - omega) * trace_in), real_t(1e-4));

            const real_t dev_xx = Pi[0][0] - real_t(0.5) * trace_in;
            const real_t dev_yy = Pi[1][1] - real_t(0.5) * trace_in;
            EXPECT_NEAR(post[0][0], (real_t(1) - omega) * dev_xx, kTol);
            EXPECT_NEAR(post[1][1], (real_t(1) - omega) * dev_yy, kTol);
            EXPECT_NEAR(post[0][1], (real_t(1) - omega) * Pi[0][1], kTol);
        }

        TEST(Stage3Acceptance, PdfCumulant3DTraceUsesBulkRate)
        {
            const real_t rho = real_t(1.1);
            const std::array<real_t, 3> u{real_t(0.02), real_t(-0.03), real_t(0.01)};
            const tensor<core::lattice::D3Q19> Pi{{
                {real_t(0.010), real_t(0.0015), real_t(-0.0008)},
                {real_t(0.0015), real_t(-0.004), real_t(0.0011)},
                {real_t(-0.0008), real_t(0.0011), real_t(0.003)},
            }};
            const real_t omega = real_t(1.2);
            const real_t trace_in = trace<core::lattice::D3Q19>(Pi);
            EXPECT_TRUE(std::abs(trace_in) > real_t(1e-3));

            const auto f = closed_distribution<core::lattice::D3Q19>(rho, Pi, u.data());
            const auto f_post = pdf_collide<core::lattice::D3Q19, dynamics::CumulantTransform>(
                f, rho, u.data(), omega);
            const auto post =
                non_equilibrium_second_moment<core::lattice::D3Q19>(f_post, rho, u.data());

            EXPECT_NEAR(trace<core::lattice::D3Q19>(post), (real_t(1) - kBulkRate) * trace_in,
                        kTol);
            // Shear and deviatoric diagonal relax at the shear rate.
            EXPECT_NEAR(post[0][1], (real_t(1) - omega) * Pi[0][1], kTol);
            EXPECT_NEAR(post[0][2], (real_t(1) - omega) * Pi[0][2], kTol);
            EXPECT_NEAR(post[1][2], (real_t(1) - omega) * Pi[1][2], kTol);
            const real_t third = trace_in / real_t(3);
            for (int a = 0; a < 3; ++a)
                EXPECT_NEAR(post[a][a],
                            (real_t(1) - omega) * (Pi[a][a] - third) +
                                (real_t(1) - kBulkRate) * third,
                            kTol);
        }

    } // namespace
} // namespace opencal
