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

    } // namespace
} // namespace opencal
