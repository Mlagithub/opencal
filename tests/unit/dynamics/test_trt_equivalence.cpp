#include <OpenCAL/backend/gpu_dynamics.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/dynamics/collision/pdf/bgk_collision.hpp>
#include <OpenCAL/dynamics/registered_models.hpp>
#include <OpenCAL/dynamics/rules/bgk_rule.hpp>
#include <OpenCAL/dynamics/transform/trt_transform.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <random>
#include <vector>

namespace opencal
{
    namespace
    {

        using core::real_t;

        constexpr real_t kTol = real_t(1024) * std::numeric_limits<real_t>::epsilon();

        /// The paired index tables are only useful if forward and inverse transforms
        /// are exact inverses.  The rest particle must not share a slot with a moving
        /// pair, which is what the fixed Q/2 offset in the old layout did.
        template <class Lattice> void check_round_trip()
        {
            constexpr int Q = Lattice::Q;
            std::mt19937_64 rng(0x7a17u);
            std::uniform_real_distribution<real_t> dist(real_t(0.01), real_t(0.2));

            for (int sample = 0; sample < 8; ++sample)
            {
                std::array<real_t, Q> f{};
                for (auto &v : f)
                    v = dist(rng);

                std::array<real_t, Q> m{};
                std::array<real_t, Q> back{};
                dynamics::TrtTransform<Lattice>::to_moments(f.data(), m.data());
                dynamics::TrtTransform<Lattice>::to_populations(m.data(), back.data());

                for (int i = 0; i < Q; ++i)
                {
                    const real_t tol = kTol * std::max(real_t(1), std::abs(f[i]));
                    EXPECT_NEAR(back[i], f[i], tol) << "sample " << sample << " direction " << i;
                }
            }
        }

        /// With equal rates the symmetric/antisymmetric split is just a change of
        /// basis, so the update has to match the distribution-space BGK update.
        template <class Lattice> void check_trt_matches_bgk(real_t omega)
        {
            constexpr int D = Lattice::D;
            constexpr int Q = Lattice::Q;

            std::mt19937_64 rng(0xb6b6u);
            std::uniform_real_distribution<real_t> f_dist(real_t(0.02), real_t(0.2));

            for (int sample = 0; sample < 8; ++sample)
            {
                std::array<real_t, Q> f{};
                real_t rho = real_t(0);
                std::array<real_t, D> u{};
                for (int i = 0; i < Q; ++i)
                {
                    f[i] = f_dist(rng);
                    rho += f[i];
                    for (int d = 0; d < D; ++d)
                        u[d] += f[i] * static_cast<real_t>(Lattice::c_at(i, d));
                }
                for (int d = 0; d < D; ++d)
                    u[d] /= rho;

                std::array<real_t, D> zero_force{};

                dynamics::BgkCollision<Lattice> bgk(omega);
                std::array<real_t, Q> f_bgk{};
                bgk(f.data(), rho, u.data(), zero_force.data(), nullptr, f_bgk.data());

                dynamics::TrtBase<Lattice> trt(omega);
                backend::DeviceTrtParams params{omega, omega};
                std::array<real_t, Q> f_trt{};
                trt(f.data(), rho, u.data(), zero_force.data(), &params, f_trt.data());

                for (int i = 0; i < Q; ++i)
                {
                    const real_t scale =
                        std::max(real_t(1), std::max(std::abs(f_bgk[i]), std::abs(f_trt[i])));
                    EXPECT_NEAR(f_trt[i], f_bgk[i], kTol * scale)
                        << "sample " << sample << " direction " << i << " omega " << omega;
                }
            }
        }

        /// Same equivalence with a body force: when the momentum rate equals the
        /// stress rate the TRT Guo source has to reproduce the BGK Guo source.
        template <class Lattice> void check_trt_force_matches_bgk(real_t omega)
        {
            constexpr int D = Lattice::D;
            constexpr int Q = Lattice::Q;

            std::mt19937_64 rng(0xf00d5u);
            std::uniform_real_distribution<real_t> f_dist(real_t(0.02), real_t(0.2));
            std::uniform_real_distribution<real_t> force_dist(real_t(-4.0e-4), real_t(4.0e-4));

            for (int sample = 0; sample < 8; ++sample)
            {
                std::array<real_t, Q> f{};
                real_t rho = real_t(0);
                std::array<real_t, D> u{};
                for (int i = 0; i < Q; ++i)
                {
                    f[i] = f_dist(rng);
                    rho += f[i];
                    for (int d = 0; d < D; ++d)
                        u[d] += f[i] * static_cast<real_t>(Lattice::c_at(i, d));
                }
                for (int d = 0; d < D; ++d)
                    u[d] /= rho;

                std::array<real_t, D> force{};
                for (int d = 0; d < D; ++d)
                    force[d] = force_dist(rng);

                dynamics::BgkSource<Lattice> bgk(omega);
                std::array<real_t, Q> f_bgk{};
                bgk(f.data(), rho, u.data(), force.data(), nullptr, f_bgk.data());

                dynamics::TrtForce<Lattice> trt(omega);
                backend::DeviceTrtParams params{omega, omega};
                std::array<real_t, Q> f_trt{};
                trt(f.data(), rho, u.data(), force.data(), &params, f_trt.data());

                for (int i = 0; i < Q; ++i)
                {
                    const real_t scale =
                        std::max(real_t(1), std::max(std::abs(f_bgk[i]), std::abs(f_trt[i])));
                    EXPECT_NEAR(f_trt[i], f_bgk[i], kTol * scale)
                        << "sample " << sample << " direction " << i << " omega " << omega;
                }
            }
        }

        TEST(TrtEquivalence, RoundTripD2Q9)
        {
            check_round_trip<core::lattice::D2Q9>();
        }

        TEST(TrtEquivalence, RoundTripD3Q19)
        {
            check_round_trip<core::lattice::D3Q19>();
        }

        TEST(TrtEquivalence, RoundTripD3Q27)
        {
            check_round_trip<core::lattice::D3Q27>();
        }

        TEST(TrtEquivalence, ZeroForceMatchesBgkD2Q9)
        {
            for (real_t omega : {real_t(0.8), real_t(1.2), real_t(1.7)})
                check_trt_matches_bgk<core::lattice::D2Q9>(omega);
        }

        TEST(TrtEquivalence, ZeroForceMatchesBgkD3Q19)
        {
            for (real_t omega : {real_t(0.8), real_t(1.2), real_t(1.7)})
                check_trt_matches_bgk<core::lattice::D3Q19>(omega);
        }

        TEST(TrtEquivalence, ZeroForceMatchesBgkD3Q27)
        {
            for (real_t omega : {real_t(0.8), real_t(1.2), real_t(1.7)})
                check_trt_matches_bgk<core::lattice::D3Q27>(omega);
        }

        TEST(TrtEquivalence, ForceMatchesBgkD2Q9)
        {
            for (real_t omega : {real_t(0.8), real_t(1.2), real_t(1.7)})
                check_trt_force_matches_bgk<core::lattice::D2Q9>(omega);
        }

        TEST(TrtEquivalence, ForceMatchesBgkD3Q19)
        {
            for (real_t omega : {real_t(0.8), real_t(1.2), real_t(1.7)})
                check_trt_force_matches_bgk<core::lattice::D3Q19>(omega);
        }

        TEST(TrtEquivalence, ForceMatchesBgkD3Q27)
        {
            for (real_t omega : {real_t(0.8), real_t(1.2), real_t(1.7)})
                check_trt_force_matches_bgk<core::lattice::D3Q27>(omega);
        }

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
