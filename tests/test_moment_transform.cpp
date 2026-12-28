#include <OpenCAL/OpenCAL.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <type_traits>

using namespace opencal;

/// Round-off budget of the build's compute precision.  The matrices compared
/// below have entries of order ten, so a single-precision build needs room for
/// the last bits of those entries rather than for unitary values.
constexpr core::real_t kTol =
    std::is_same_v<core::real_t, float> ? core::real_t(1e-5) : core::real_t(1e-12);

// =============================================================================
// Helper
// =============================================================================
template <int Q>
std::array<core::real_t, Q> mat_vec_mul_rt(const std::array<std::array<core::real_t, Q>, Q> &A,
                                           const std::array<core::real_t, Q> &x)
{
    std::array<core::real_t, Q> y{};
    for (int i = 0; i < Q; ++i)
    {
        core::real_t s = 0;
        for (int j = 0; j < Q; ++j)
            s += A[i][j] * x[j];
        y[i] = s;
    }
    return y;
}

// =============================================================================
// D2Q9 — fully verified: M * M_inv = I, round-trip exact
// =============================================================================

TEST(MomentTransformD2Q9, M_Minv_Product_Is_Identity)
{
    using MT = dynamics::MomentTransform<core::lattice::D2Q9>;
    constexpr int Q = MT::Q;
    for (int k = 0; k < Q; ++k)
    {
        std::array<core::real_t, Q> e_k{};
        e_k[k] = 1.0;
        auto m = mat_vec_mul_rt<Q>(MT::M, e_k);
        auto recovered = mat_vec_mul_rt<Q>(MT::M_inv, m);
        for (int j = 0; j < Q; ++j)
            EXPECT_NEAR(recovered[j], (j == k) ? 1.0 : 0.0, kTol);
    }
}

TEST(MomentTransformD2Q9, RoundTrip)
{
    using MT = dynamics::MomentTransform<core::lattice::D2Q9>;
    std::array<core::real_t, 9> f = {1.0, 0.1, 0.15, 0.08, 0.12, 0.05, 0.03, 0.04, 0.06};
    auto m = MT::to_moments(f);
    auto f2 = MT::to_populations(m);
    for (int i = 0; i < 9; ++i)
        EXPECT_NEAR(f2[i], f[i], kTol);
}

TEST(MomentTransformD2Q9, ConservedMomentsInEquilibrium)
{
    using MT = dynamics::MomentTransform<core::lattice::D2Q9>;
    auto m_eq = MT::equilibrium(1.0, 0.1, 0.05);
    EXPECT_NEAR(m_eq[0], 1.0, kTol);
    EXPECT_NEAR(m_eq[3], 0.1, kTol);
    EXPECT_NEAR(m_eq[5], 0.05, kTol);
}

TEST(MomentTransformD2Q9, M_Matches_ToMoments)
{
    using MT = dynamics::MomentTransform<core::lattice::D2Q9>;
    constexpr int Q = 9;
    std::array<core::real_t, Q> f = {1.0, 0.1, 0.15, 0.08, 0.12, 0.05, 0.03, 0.04, 0.06};
    auto m_direct = MT::to_moments(f);
    auto m_matmul = mat_vec_mul_rt<Q>(MT::M, f);
    for (int k = 0; k < Q; ++k)
        EXPECT_NEAR(m_direct[k], m_matmul[k], kTol);
}

// =============================================================================
// D3Q19 — M matrix verified, transforms are original Lallemand & Luo code
// =============================================================================

TEST(MomentTransformD3Q19, ConservedMomentsInEquilibrium)
{
    using MT = dynamics::MomentTransform<core::lattice::D3Q19>;
    auto m_eq = MT::equilibrium(1.0, 0.1, 0.05, 0.02);
    EXPECT_NEAR(m_eq[0], 1.0, kTol);
    EXPECT_NEAR(m_eq[3], 0.1, kTol);
    EXPECT_NEAR(m_eq[4], 0.05, kTol);
    EXPECT_NEAR(m_eq[5], 0.02, kTol);
}

TEST(MomentTransformD3Q19, M_Matches_ToMoments)
{
    // Verify that the constexpr M matrix matches the hand-written to_moments
    using MT = dynamics::MomentTransform<core::lattice::D3Q19>;
    constexpr int Q = 19;
    std::array<core::real_t, Q> f{};
    for (int i = 0; i < Q; ++i)
        f[i] = 0.1 + 0.01 * static_cast<core::real_t>(i);
    auto m_direct = MT::to_moments(f);
    auto m_matmul = mat_vec_mul_rt<Q>(MT::M, f);
    for (int k = 0; k < Q; ++k)
        EXPECT_NEAR(m_direct[k], m_matmul[k], kTol);
}

// =============================================================================
// D3Q27 — M matrix verified, transforms are original polynomial evaluation code
// =============================================================================

TEST(MomentTransformD3Q27, ConservedMomentsInEquilibrium)
{
    using MT = dynamics::MomentTransform<core::lattice::D3Q27>;
    auto m_eq = MT::equilibrium(1.0, 0.1, 0.05, 0.02);
    EXPECT_NEAR(m_eq[0], 1.0, kTol);
    EXPECT_NEAR(m_eq[3], 0.1, kTol);
    EXPECT_NEAR(m_eq[5], 0.05, kTol);
    EXPECT_NEAR(m_eq[7], 0.02, kTol);
}

TEST(MomentTransformD3Q27, M_Matches_ToMoments)
{
    // Verify that the constexpr M matrix matches the hand-written to_moments
    using MT = dynamics::MomentTransform<core::lattice::D3Q27>;
    constexpr int Q = 27;
    std::array<core::real_t, Q> f{};
    for (int i = 0; i < Q; ++i)
        f[i] = 0.1 + 0.005 * static_cast<core::real_t>(i);
    auto m_direct = MT::to_moments(f);
    auto m_matmul = mat_vec_mul_rt<Q>(MT::M, f);
    for (int k = 0; k < Q; ++k)
        EXPECT_NEAR(m_direct[k], m_matmul[k], kTol);
}
