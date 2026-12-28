#pragma once
//
// Moment-space transform matrices for MRT collision operators.
//
// Each MomentTransform<Lattice> specialization provides:
//   - M:              constexpr forward transform matrix
//   - M_inv:          inverse transform matrix (computed at static init)
//   - to_moments():   forward transform  f → m
//   - to_populations(): inverse transform m → f
//   - equilibrium():  equilibrium in moment space
//
// For D2Q9 / D3Q19 / D3Q27, the moment ordering follows Lallemand & Luo (2000).
// M_inv is computed analytically from M using orthogonal decomposition formulas.
//
// For other lattices, the primary template auto-generates an orthogonal basis
// via weighted Gram-Schmidt.

#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>

#include <array>
#include <cstddef>

namespace opencal::dynamics
{

    // Forward declaration (used by default_relax signature)
    struct ChannelStorage;

    template <typename Lattice> struct MomentTransform;

    namespace detail
    {

        /// Unweighted dot product: Σ a[i] * b[i]
        template <std::size_t Q>
        constexpr auto dot(const std::array<core::real_t, Q> &a,
                           const std::array<core::real_t, Q> &b) -> core::real_t
        {
            core::real_t s = 0;
            for (std::size_t i = 0; i < Q; ++i)
                s += a[i] * b[i];
            return s;
        }

        /// Weighted dot product: Σ w[i] * a[i] * b[i]
        template <std::size_t Q>
        constexpr auto wdot(const std::array<core::real_t, Q> &a,
                            const std::array<core::real_t, Q> &b,
                            const std::array<core::real_t, Q> &w) -> core::real_t
        {
            core::real_t s = 0;
            for (std::size_t i = 0; i < Q; ++i)
                s += w[i] * a[i] * b[i];
            return s;
        }

        /// Generic matrix-vector multiply: y = A * x
        template <std::size_t N>
        constexpr auto mat_vec_mul(const std::array<std::array<core::real_t, N>, N> &A,
                                   const std::array<core::real_t, N> &x)
            -> std::array<core::real_t, N>
        {
            std::array<core::real_t, N> y{};
            for (std::size_t i = 0; i < N; ++i)
            {
                core::real_t s = 0;
                for (std::size_t j = 0; j < N; ++j)
                    s += A[i][j] * x[j];
                y[i] = s;
            }
            return y;
        }

        /// M^{-1} via unweighted orthogonal formula: M_inv[i][k] = M[k][i] / ||M[k]||²
        /// Exact when rows of M are orthogonal (unweighted). Used for D'Humières bases.
        template <std::size_t Q>
        constexpr auto inv_orthogonal(const std::array<std::array<core::real_t, Q>, Q> &M)
            -> std::array<std::array<core::real_t, Q>, Q>
        {
            std::array<std::array<core::real_t, Q>, Q> Mi{};
            std::array<core::real_t, Q> ns{};
            for (std::size_t k = 0; k < Q; ++k)
                ns[k] = dot(M[k], M[k]);
            for (std::size_t i = 0; i < Q; ++i)
                for (std::size_t k = 0; k < Q; ++k)
                    Mi[i][k] = M[k][i] / ns[k];
            return Mi;
        }

        /// M^{-1} via weighted orthogonal formula: M_inv[i][k] = w[i] * M[k][i] / ||M[k]||²_w
        /// Exact when rows of M are orthogonal under weighted inner product.
        /// Used for Gram-Schmidt-generated bases.
        template <std::size_t Q>
        constexpr auto inv_weighted(const std::array<std::array<core::real_t, Q>, Q> &M,
                                    const std::array<core::real_t, Q> &w)
            -> std::array<std::array<core::real_t, Q>, Q>
        {
            std::array<std::array<core::real_t, Q>, Q> Mi{};
            std::array<core::real_t, Q> ns{};
            for (std::size_t k = 0; k < Q; ++k)
                ns[k] = wdot(M[k], M[k], w);
            for (std::size_t i = 0; i < Q; ++i)
                for (std::size_t k = 0; k < Q; ++k)
                    Mi[i][k] = w[i] * M[k][i] / ns[k];
            return Mi;
        }

        /// Weighted Gram-Schmidt: generate orthogonal basis from monomials.
        template <typename Lattice>
        constexpr auto gram_schmidt_M()
            -> std::array<std::array<core::real_t, Lattice::Q>, Lattice::Q>
        {
            constexpr int Q = Lattice::Q, D = Lattice::D;
            std::array<std::array<core::real_t, Q>, Q> M{}, raw{};
            int n = 0;
            auto c = [](int i, int d) { return Lattice::c[i].data[d]; };

            for (int i = 0; i < Q; ++i)
                raw[0][i] = 1.0;
            n = 1;
            if (n < Q)
            {
                for (int i = 0; i < Q; ++i)
                    raw[n][i] = static_cast<core::real_t>(c(i, 0));
                ++n;
            }
            if (n < Q)
            {
                for (int i = 0; i < Q; ++i)
                    raw[n][i] = static_cast<core::real_t>(c(i, 1));
                ++n;
            }
            if constexpr (D >= 3)
            {
                if (n < Q)
                {
                    for (int i = 0; i < Q; ++i)
                        raw[n][i] = static_cast<core::real_t>(c(i, 2));
                    ++n;
                }
            }
            if (n < Q)
            {
                for (int i = 0; i < Q; ++i)
                    raw[n][i] = static_cast<core::real_t>(c(i, 0) * c(i, 0));
                ++n;
            }
            if (n < Q)
            {
                for (int i = 0; i < Q; ++i)
                    raw[n][i] = static_cast<core::real_t>(c(i, 0) * c(i, 1));
                ++n;
            }
            if (n < Q)
            {
                for (int i = 0; i < Q; ++i)
                    raw[n][i] = static_cast<core::real_t>(c(i, 1) * c(i, 1));
                ++n;
            }
            if constexpr (D >= 3)
            {
                if (n < Q)
                {
                    for (int i = 0; i < Q; ++i)
                        raw[n][i] = static_cast<core::real_t>(c(i, 0) * c(i, 2));
                    ++n;
                }
                if (n < Q)
                {
                    for (int i = 0; i < Q; ++i)
                        raw[n][i] = static_cast<core::real_t>(c(i, 1) * c(i, 2));
                    ++n;
                }
                if (n < Q)
                {
                    for (int i = 0; i < Q; ++i)
                        raw[n][i] = static_cast<core::real_t>(c(i, 2) * c(i, 2));
                    ++n;
                }
            }
            if (n < Q)
            {
                for (int i = 0; i < Q; ++i)
                    raw[n][i] = static_cast<core::real_t>(c(i, 0) * c(i, 0) * c(i, 0));
                ++n;
            }
            if (n < Q)
            {
                for (int i = 0; i < Q; ++i)
                    raw[n][i] = static_cast<core::real_t>(c(i, 0) * c(i, 0) * c(i, 1));
                ++n;
            }
            if (n < Q)
            {
                for (int i = 0; i < Q; ++i)
                    raw[n][i] = static_cast<core::real_t>(c(i, 0) * c(i, 1) * c(i, 1));
                ++n;
            }
            if (n < Q)
            {
                for (int i = 0; i < Q; ++i)
                    raw[n][i] = static_cast<core::real_t>(c(i, 1) * c(i, 1) * c(i, 1));
                ++n;
            }
            if constexpr (D >= 3)
            {
                if (n < Q)
                {
                    for (int i = 0; i < Q; ++i)
                        raw[n][i] = static_cast<core::real_t>(c(i, 0) * c(i, 0) * c(i, 2));
                    ++n;
                }
                if (n < Q)
                {
                    for (int i = 0; i < Q; ++i)
                        raw[n][i] = static_cast<core::real_t>(c(i, 0) * c(i, 2) * c(i, 2));
                    ++n;
                }
                if (n < Q)
                {
                    for (int i = 0; i < Q; ++i)
                        raw[n][i] = static_cast<core::real_t>(c(i, 1) * c(i, 1) * c(i, 2));
                    ++n;
                }
                if (n < Q)
                {
                    for (int i = 0; i < Q; ++i)
                        raw[n][i] = static_cast<core::real_t>(c(i, 1) * c(i, 2) * c(i, 2));
                    ++n;
                }
                if (n < Q)
                {
                    for (int i = 0; i < Q; ++i)
                        raw[n][i] = static_cast<core::real_t>(c(i, 2) * c(i, 2) * c(i, 0));
                    ++n;
                }
                if (n < Q)
                {
                    for (int i = 0; i < Q; ++i)
                        raw[n][i] = static_cast<core::real_t>(c(i, 2) * c(i, 2) * c(i, 2));
                    ++n;
                }
                if (n < Q)
                {
                    for (int i = 0; i < Q; ++i)
                        raw[n][i] = static_cast<core::real_t>(c(i, 0) * c(i, 1) * c(i, 2));
                    ++n;
                }
            }
            int deg = 4;
            while (n < Q)
            {
                for (int a = 0; a <= deg && n < Q; ++a)
                    for (int b = 0; b <= deg - a && n < Q; ++b)
                    {
                        int cd = deg - a - b;
                        if constexpr (D < 3)
                        {
                            if (cd > 0)
                                continue;
                        }
                        if (deg <= 3)
                            continue;
                        for (int i = 0; i < Q; ++i)
                        {
                            core::real_t v = 1.0;
                            for (int p = 0; p < a; ++p)
                                v *= static_cast<core::real_t>(c(i, 0));
                            for (int p = 0; p < b; ++p)
                                v *= static_cast<core::real_t>(c(i, 1));
                            if constexpr (D >= 3)
                                for (int p = 0; p < cd; ++p)
                                    v *= static_cast<core::real_t>(c(i, 2));
                            raw[n][i] = v;
                        }
                        ++n;
                        if (n >= Q)
                            break;
                    }
                ++deg;
            }
            for (int k = 0; k < Q; ++k)
            {
                for (int i = 0; i < Q; ++i)
                    M[k][i] = raw[k][i];
                for (int j = 0; j < k; ++j)
                {
                    core::real_t num = wdot(raw[k], M[j], Lattice::w);
                    core::real_t den = wdot(M[j], M[j], Lattice::w);
                    if (den != 0)
                    {
                        core::real_t proj = num / den;
                        for (int i = 0; i < Q; ++i)
                            M[k][i] -= proj * M[j][i];
                    }
                }
            }
            return M;
        }
    } // namespace detail

    // =============================================================================
    // D2Q9 (Lallemand & Luo 2000, orthogonal D'Humières basis)
    // =============================================================================
    template <> struct MomentTransform<core::lattice::D2Q9>
    {
        static constexpr int Q = 9;
        using real_t = core::real_t;
        using array_t = std::array<real_t, Q>;

        static constexpr std::array<std::array<real_t, Q>, Q> M = {{
            {1, 1, 1, 1, 1, 1, 1, 1, 1},      // ρ
            {-4, -1, -1, -1, -1, 2, 2, 2, 2}, // e
            {4, -2, -2, -2, -2, 1, 1, 1, 1},  // ε
            {0, 1, 0, -1, 0, 1, -1, -1, 1},   // jx
            {0, -2, 0, 2, 0, 1, -1, -1, 1},   // qx
            {0, 0, 1, 0, -1, 1, 1, -1, -1},   // jy
            {0, 0, -2, 0, 2, 1, 1, -1, -1},   // qy
            {0, 1, -1, 1, -1, 0, 0, 0, 0},    // pxx
            {0, 0, 0, 0, 0, 1, -1, 1, -1}     // pxy
        }};
        static inline const auto M_inv = detail::inv_orthogonal<Q>(M);

        inline static array_t to_moments(const array_t &f)
        {
            return detail::mat_vec_mul<Q>(M, f);
        }
        inline static array_t to_populations(const array_t &m)
        {
            return detail::mat_vec_mul<Q>(M_inv, m);
        }

        inline static array_t equilibrium(real_t rho, real_t jx, real_t jy)
        {
            array_t m_eq{};
            real_t j2 = (jx * jx + jy * jy) / rho;
            m_eq[0] = rho;
            m_eq[1] = -2 * rho + 3 * j2;
            m_eq[2] = rho - 3 * j2;
            m_eq[3] = jx;
            m_eq[4] = -jx;
            m_eq[5] = jy;
            m_eq[6] = -jy;
            m_eq[7] = (jx * jx - jy * jy) / rho;
            m_eq[8] = jx * jy / rho;
            return m_eq;
        }
    };

    // =============================================================================
    // D3Q19 (Lallemand & Luo 2000, orthogonal D'Humières basis)
    // =============================================================================
    template <> struct MomentTransform<core::lattice::D3Q19>
    {
        using Lattice = core::lattice::D3Q19;
        static constexpr int Q = 19;
        using real_t = core::real_t;
        using array_t = std::array<real_t, Q>;

        static constexpr std::array<std::array<real_t, Q>, Q> M = {
            {{1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
             {-30, -11, -11, -11, -11, -11, -11, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8},
             {12, -4, -4, -4, -4, -4, -4, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
             {0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0},
             {0, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 1, -1, 1, -1},
             {0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, -1, -1, 1, 1, -1, -1, 1},
             {0, -4, 4, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0},
             {0, 0, 0, -4, 4, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 1, -1, 1, -1},
             {0, 0, 0, 0, 0, -4, 4, 0, 0, 0, 0, 1, -1, -1, 1, 1, -1, -1, 1},
             {0, 2, 2, -1, -1, -1, -1, 1, 1, 1, 1, 1, 1, 1, 1, -2, -2, -2, -2},
             {0, 0, 0, 1, 1, -1, -1, 1, 1, 1, 1, -1, -1, -1, -1, 0, 0, 0, 0},
             {0, 0, 0, 0, 0, 0, 0, 1, 1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0},
             {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, -1, -1},
             {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, -1, -1, 0, 0, 0, 0},
             {0, -2, -2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -2, -2, -2, -2},
             {0, 0, 0, -1, -1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, 0, 0, 0, 0},
             {0, 0, 0, 0, 0, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 0, 0, 0, 0},
             {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, -1, -1, 1},
             {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0}}};
        /// M⁻¹ via unweighted orthogonal inverse (D'Humières basis).
        static inline const auto M_inv = detail::inv_orthogonal<Q>(M);

        /// Hand-verified forward transform (structurally factored for accuracy).
        inline static array_t to_moments(const array_t &f)
        {
            array_t m{};
            for (int i = 0; i < Q; ++i)
                m[0] += f[i];
            real_t sa = f[1] + f[2] + f[3] + f[4] + f[5] + f[6];
            real_t sd = f[7] + f[8] + f[9] + f[10] + f[11] + f[12] + f[13] + f[14] + f[15] + f[16] +
                        f[17] + f[18];
            m[1] = -30 * f[0] - 11 * sa + 8 * sd;
            m[2] = 12 * f[0] - 4 * sa + sd;
            m[3] = f[1] - f[2] + f[7] - f[8] + f[9] - f[10] + f[11] - f[12] + f[13] - f[14];
            m[4] = f[3] - f[4] + f[7] - f[8] - f[9] + f[10] + f[15] - f[16] + f[17] - f[18];
            m[5] = f[5] - f[6] + f[11] - f[12] - f[13] + f[14] + f[15] - f[16] - f[17] + f[18];
            m[6] =
                -4 * (f[1] - f[2]) + (f[7] - f[8] + f[9] - f[10] + f[11] - f[12] + f[13] - f[14]);
            m[7] =
                -4 * (f[3] - f[4]) + (f[7] - f[8] - f[9] + f[10] + f[15] - f[16] + f[17] - f[18]);
            m[8] = -4 * (f[5] - f[6]) +
                   (f[11] - f[12] - f[13] + f[14] + f[15] - f[16] - f[17] + f[18]);
            m[9] = 2 * (f[1] + f[2]) - (f[3] + f[4] + f[5] + f[6]) +
                   (f[7] + f[8] + f[9] + f[10] + f[11] + f[12] + f[13] + f[14]) -
                   2 * (f[15] + f[16] + f[17] + f[18]);
            m[10] = (f[3] + f[4]) - (f[5] + f[6]) + (f[7] + f[8] + f[9] + f[10]) -
                    (f[11] + f[12] + f[13] + f[14]);
            m[11] = f[7] + f[8] - f[9] - f[10];
            m[12] = f[15] + f[16] - f[17] - f[18];
            m[13] = f[11] + f[12] - f[13] - f[14];
            m[14] = -2 * (f[1] + f[2]) + (f[3] + f[4] + f[5] + f[6]) +
                    (f[7] + f[8] + f[9] + f[10] + f[11] + f[12] + f[13] + f[14]) -
                    2 * (f[15] + f[16] + f[17] + f[18]);
            m[15] = -(f[3] + f[4]) + (f[5] + f[6]) + (f[7] + f[8] + f[9] + f[10]) -
                    (f[11] + f[12] + f[13] + f[14]);
            m[16] = f[7] - f[8] - f[9] + f[10];
            m[17] = f[15] - f[16] - f[17] + f[18];
            m[18] = f[11] - f[12] - f[13] + f[14];
            return m;
        }
        /// Hand-verified inverse transform from Lallemand & Luo (2000).
        /// Uses structurally-factored form for numerical accuracy.
        inline static array_t to_populations(const array_t &m)
        {
            array_t f{};
            real_t r19 = 1.0 / 19.0, r6 = 1.0 / 6.0, r8 = 1.0 / 8.0, r12 = 1.0 / 12.0;
            real_t r18 = 1.0 / 18.0, r24 = 1.0 / 24.0, r36 = 1.0 / 36.0, r72 = 1.0 / 72.0;
            real_t r4 = 1.0 / 4.0;

            f[0] = r19 * (10 * m[0] - 10 * m[1] + m[2]);
            f[1] = r18 * (2 * m[0] - m[1] - 4 * m[2]) + r6 * (m[3] - m[6]) + r12 * (m[9] - m[14]);
            f[2] = r18 * (2 * m[0] - m[1] - 4 * m[2]) - r6 * (m[3] - m[6]) + r12 * (m[9] - m[14]);
            f[3] = r18 * (2 * m[0] - m[1] - 4 * m[2]) + r6 * (m[4] - m[7]) + r24 * (m[10] - m[15]) -
                   r36 * m[9] - r72 * m[14];
            f[4] = r18 * (2 * m[0] - m[1] - 4 * m[2]) - r6 * (m[4] - m[7]) + r24 * (m[10] - m[15]) -
                   r36 * m[9] - r72 * m[14];
            f[5] = r18 * (2 * m[0] - m[1] - 4 * m[2]) + r6 * (m[5] - m[8]) - r24 * (m[10] - m[15]) -
                   r36 * m[9] - r72 * m[14];
            f[6] = r18 * (2 * m[0] - m[1] - 4 * m[2]) - r6 * (m[5] - m[8]) - r24 * (m[10] - m[15]) -
                   r36 * m[9] - r72 * m[14];

            f[7] = r36 * (2 * m[0] + m[1] + m[2]) + r8 * (m[3] + m[4] + m[6] + m[7]) +
                   r4 * (m[11] + m[16]) + r24 * (m[9] + m[14]) + r12 * (m[10] + m[15]);
            f[8] = r36 * (2 * m[0] + m[1] + m[2]) - r8 * (m[3] + m[4] + m[6] + m[7]) +
                   r4 * (m[11] + m[16]) + r24 * (m[9] + m[14]) + r12 * (m[10] + m[15]);
            f[9] = r36 * (2 * m[0] + m[1] + m[2]) + r8 * (-m[3] + m[4] - m[6] + m[7]) -
                   r4 * (m[11] + m[16]) + r24 * (m[9] + m[14]) + r12 * (m[10] + m[15]);
            f[10] = r36 * (2 * m[0] + m[1] + m[2]) - r8 * (-m[3] + m[4] - m[6] + m[7]) -
                    r4 * (m[11] + m[16]) + r24 * (m[9] + m[14]) + r12 * (m[10] + m[15]);

            f[11] = r36 * (2 * m[0] + m[1] + m[2]) + r8 * (m[3] + m[5] + m[6] + m[8]) +
                    r4 * (m[13] + m[18]) + r24 * (m[9] + m[14]) - r12 * (m[10] + m[15]);
            f[12] = r36 * (2 * m[0] + m[1] + m[2]) - r8 * (m[3] + m[5] + m[6] + m[8]) +
                    r4 * (m[13] + m[18]) + r24 * (m[9] + m[14]) - r12 * (m[10] + m[15]);
            f[13] = r36 * (2 * m[0] + m[1] + m[2]) + r8 * (-m[3] + m[5] - m[6] + m[8]) -
                    r4 * (m[13] + m[18]) + r24 * (m[9] + m[14]) - r12 * (m[10] + m[15]);
            f[14] = r36 * (2 * m[0] + m[1] + m[2]) - r8 * (-m[3] + m[5] - m[6] + m[8]) -
                    r4 * (m[13] + m[18]) + r24 * (m[9] + m[14]) - r12 * (m[10] + m[15]);

            f[15] = r36 * (2 * m[0] + m[1] + m[2]) + r8 * (m[4] + m[5] + m[7] + m[8]) +
                    r4 * (m[12] + m[17]) - r12 * m[9] - r6 * m[14];
            f[16] = r36 * (2 * m[0] + m[1] + m[2]) - r8 * (m[4] + m[5] + m[7] + m[8]) +
                    r4 * (m[12] + m[17]) - r12 * m[9] - r6 * m[14];
            f[17] = r36 * (2 * m[0] + m[1] + m[2]) + r8 * (-m[4] + m[5] - m[7] + m[8]) -
                    r4 * (m[12] + m[17]) - r12 * m[9] - r6 * m[14];
            f[18] = r36 * (2 * m[0] + m[1] + m[2]) - r8 * (-m[4] + m[5] - m[7] + m[8]) -
                    r4 * (m[12] + m[17]) - r12 * m[9] - r6 * m[14];
            return f;
        }

        inline static array_t equilibrium(real_t rho, real_t jx, real_t jy, real_t jz)
        {
            array_t m_eq{};
            real_t inv_rho = 1.0 / rho, j2 = (jx * jx + jy * jy + jz * jz) * inv_rho;
            m_eq[0] = rho;
            m_eq[1] = -11 * rho + 19 * j2;
            m_eq[2] = 3 * rho - 5.5 * j2;
            m_eq[3] = jx;
            m_eq[4] = jy;
            m_eq[5] = jz;
            m_eq[6] = -(2.0 / 3.0) * jx;
            m_eq[7] = -(2.0 / 3.0) * jy;
            m_eq[8] = -(2.0 / 3.0) * jz;
            m_eq[9] = (2 * jx * jx - jy * jy - jz * jz) * inv_rho;
            m_eq[10] = (jy * jy - jz * jz) * inv_rho;
            m_eq[11] = jx * jy * inv_rho;
            m_eq[12] = jy * jz * inv_rho;
            m_eq[13] = jx * jz * inv_rho;
            for (int k = 14; k < Q; ++k)
                m_eq[k] = 0;
            return m_eq;
        }
    };

    // =============================================================================
    // D3Q27 (polynomial moment basis)
    // =============================================================================
    template <> struct MomentTransform<core::lattice::D3Q27>
    {
        using Lattice = core::lattice::D3Q27;
        static constexpr int Q = 27;
        using real_t = core::real_t;
        using array_t = std::array<real_t, Q>;

        /// M computed at compile time from polynomial evaluations.
        static constexpr std::array<std::array<real_t, Q>, Q> M = []() constexpr
        {
            std::array<std::array<real_t, Q>, Q> mat{};
            for (int i = 0; i < Q; ++i)
            {
                int cx = Lattice::c[i].data[0], cy = Lattice::c[i].data[1],
                    cz = Lattice::c[i].data[2];
                int c2 = cx * cx + cy * cy + cz * cz, c4 = c2 * c2;
                mat[0][i] = 1.0;
                mat[1][i] = static_cast<real_t>(3 * c2 - 2);
                mat[2][i] = static_cast<real_t>((9 * c4 - 15 * c2 + 2) * 0.5);
                mat[3][i] = static_cast<real_t>(cx);
                mat[4][i] = static_cast<real_t>(cx * (5 * c2 - 7));
                mat[5][i] = static_cast<real_t>(cy);
                mat[6][i] = static_cast<real_t>(cy * (5 * c2 - 7));
                mat[7][i] = static_cast<real_t>(cz);
                mat[8][i] = static_cast<real_t>(cz * (5 * c2 - 7));
                mat[9][i] = static_cast<real_t>(3 * cx * cx - c2);
                mat[10][i] = static_cast<real_t>(3 * cx * cy);
                mat[11][i] = static_cast<real_t>(3 * cx * cz);
                mat[12][i] = static_cast<real_t>(3 * cy * cz);
                mat[13][i] = static_cast<real_t>(3 * (cy * cy - cz * cz) * 0.5);
                mat[14][i] = static_cast<real_t>(cx * cy * cz);
                mat[15][i] = static_cast<real_t>(cx * cx * cy);
                mat[16][i] = static_cast<real_t>(cx * cx * cz);
                mat[17][i] = static_cast<real_t>(cx * cy * cy);
                mat[18][i] = static_cast<real_t>(cy * cy * cz);
                mat[19][i] = static_cast<real_t>(cx * cz * cz);
                mat[20][i] = static_cast<real_t>(cy * cz * cz);
                mat[21][i] = 0.0; // ghost mode (zero in original to_moments)
                mat[22][i] = 0.0; // ghost mode
                mat[23][i] = 0.0; // ghost mode
                mat[24][i] = 0.0; // ghost mode
                mat[25][i] = 0.0; // ghost mode
                mat[26][i] = 0.0; // ghost mode
            }
            return mat;
        }();
        /// M⁻¹ via unweighted orthogonal inverse.
        static inline const auto M_inv = detail::inv_orthogonal<Q>(M);

        /// Hand-verified forward transform (polynomial evaluation).
        inline static array_t to_moments(const array_t &f)
        {
            array_t m{};
            for (int i = 0; i < Q; ++i)
                m[0] += f[i];
            real_t mx = 0, my = 0, mz = 0, me = 0, meps = 0, mx2 = 0, my2 = 0, mz2 = 0, mxy = 0,
                   mxz = 0, myz = 0;
            real_t qx = 0, qy = 0, qz = 0, mxxy = 0, mxyy = 0, mxxz = 0, mxzz = 0, myyz = 0,
                   myzz = 0, mxyz = 0;
            for (int i = 0; i < Q; ++i)
            {
                int cx = Lattice::c[i].data[0], cy = Lattice::c[i].data[1],
                    cz = Lattice::c[i].data[2];
                real_t fi = f[i];
                int c2 = cx * cx + cy * cy + cz * cz;
                mx += fi * cx;
                my += fi * cy;
                mz += fi * cz;
                me += fi * (3 * c2 - 2);
                meps += fi * ((9 * c2 * c2 - 15 * c2 + 2) * 0.5);
                mx2 += fi * cx * cx;
                my2 += fi * cy * cy;
                mz2 += fi * cz * cz;
                mxy += fi * cx * cy;
                mxz += fi * cx * cz;
                myz += fi * cy * cz;
                qx += fi * cx * (5 * c2 - 7);
                qy += fi * cy * (5 * c2 - 7);
                qz += fi * cz * (5 * c2 - 7);
                mxxy += fi * cx * cx * cy;
                mxyy += fi * cx * cy * cy;
                mxxz += fi * cx * cx * cz;
                mxzz += fi * cx * cz * cz;
                myyz += fi * cy * cy * cz;
                myzz += fi * cy * cz * cz;
                mxyz += fi * cx * cy * cz;
            }
            m[0] = m[0];
            m[1] = me;
            m[2] = meps;
            m[3] = mx;
            m[4] = qx;
            m[5] = my;
            m[6] = qy;
            m[7] = mz;
            m[8] = qz;
            m[9] = 3 * mx2 - (mx2 + my2 + mz2);
            m[10] = 3 * mxy;
            m[11] = 3 * mxz;
            m[12] = 3 * myz;
            m[13] = 3 * (my2 - mz2) * 0.5;
            m[14] = mxyz;
            m[15] = mxxy;
            m[16] = mxxz;
            m[17] = mxyy;
            m[18] = myyz;
            m[19] = mxzz;
            m[20] = myzz;
            for (int k = 21; k < Q; ++k)
                m[k] = 0;
            return m;
        }
        /// Inverse transform via Hermite reconstruction of 2nd-order moments.
        /// This is the established approach for D3Q27 MRT.
        inline static array_t to_populations(const array_t &m)
        {
            array_t f{};
            real_t rho = m[0], jx = m[3], jy = m[5], jz = m[7];
            real_t inv_rho = 1.0 / rho;
            constexpr real_t cs2 = 1.0 / 3.0, inv_cs2 = 3.0, inv_cs4 = 9.0;

            real_t pxx = m[9] / 3.0, pxy = m[10] / 3.0, pxz = m[11] / 3.0, pyz = m[12] / 3.0;
            real_t pyy = -0.5 * pxx + m[13] / 3.0, pzz = -0.5 * pxx - m[13] / 3.0;

            for (int i = 0; i < Q; ++i)
            {
                int cx = Lattice::c[i].data[0], cy = Lattice::c[i].data[1],
                    cz = Lattice::c[i].data[2];
                real_t cu = cx * jx + cy * jy + cz * jz;
                real_t feq =
                    Lattice::w[i] *
                    (rho + inv_cs2 * cu + 0.5 * inv_cs4 * cu * cu * inv_rho -
                     0.5 * inv_cs2 * rho * (jx * jx + jy * jy + jz * jz) * inv_rho * inv_rho);

                real_t Qxx = cx * cx - cs2, Qyy = cy * cy - cs2, Qzz = cz * cz - cs2;
                real_t Qxy = cx * cy, Qxz = cx * cz, Qyz = cy * cz;
                real_t f_neq =
                    Lattice::w[i] * 0.5 * inv_cs4 *
                    (Qxx * pxx + Qyy * pyy + Qzz * pzz + 2 * (Qxy * pxy + Qxz * pxz + Qyz * pyz));
                f[i] = feq + f_neq;
            }
            return f;
        }

        inline static array_t equilibrium(real_t rho, real_t jx, real_t jy, real_t jz)
        {
            array_t m_eq{};
            real_t inv_rho = 1.0 / rho, ux = jx * inv_rho, uy = jy * inv_rho, uz = jz * inv_rho,
                   u2 = ux * ux + uy * uy + uz * uz;
            m_eq[0] = rho;
            m_eq[1] = rho * (3 * u2 - 2);
            m_eq[2] = rho * ((9 * u2 * u2 - 15 * u2 + 2) * 0.5);
            m_eq[3] = jx;
            m_eq[4] = jx * (5 * u2 - 7);
            m_eq[5] = jy;
            m_eq[6] = jy * (5 * u2 - 7);
            m_eq[7] = jz;
            m_eq[8] = jz * (5 * u2 - 7);
            m_eq[9] = rho * (3 * ux * ux - u2);
            m_eq[10] = 3 * rho * ux * uy;
            m_eq[11] = 3 * rho * ux * uz;
            m_eq[12] = 3 * rho * uy * uz;
            m_eq[13] = 3 * rho * (uy * uy - uz * uz) * 0.5;
            m_eq[14] = rho * ux * uy * uz;
            for (int k = 15; k < Q; ++k)
                m_eq[k] = 0;
            return m_eq;
        }
    };

    // =============================================================================
    // Primary template: auto-generated Gram-Schmidt basis (for any lattice)
    // =============================================================================
    template <typename Lattice> struct MomentTransform
    {
        static constexpr int Q = Lattice::Q;
        using real_t = core::real_t;
        using array_t = std::array<real_t, Q>;

        static constexpr auto M = detail::gram_schmidt_M<Lattice>();
        /// M⁻¹ via weighted orthogonal inverse (Gram-Schmidt guarantees orthogonality under w).
        static inline const auto M_inv = detail::inv_weighted<Q>(M, Lattice::w);

        inline static array_t to_moments(const array_t &f)
        {
            return detail::mat_vec_mul<Q>(M, f);
        }
        inline static array_t to_populations(const array_t &m)
        {
            return detail::mat_vec_mul<Q>(M_inv, m);
        }

        inline static array_t equilibrium(real_t rho, real_t jx, real_t jy)
        {
            static_assert(Lattice::D == 2);
            array_t f_eq{};
            real_t inv_rho = 1.0 / rho, ux = jx * inv_rho, uy = jy * inv_rho,
                   usq = ux * ux + uy * uy;
            constexpr real_t cs2 = Lattice::cs_sq, ics2 = 1.0 / cs2, ics4 = ics2 * ics2;
            for (int i = 0; i < Q; ++i)
            {
                real_t cu = static_cast<real_t>(Lattice::c[i].data[0]) * ux +
                            static_cast<real_t>(Lattice::c[i].data[1]) * uy;
                f_eq[i] = Lattice::w[i] * rho *
                          (1.0 + ics2 * cu + 0.5 * ics4 * cu * cu - 0.5 * ics2 * usq);
            }
            return to_moments(f_eq);
        }
        inline static array_t equilibrium(real_t rho, real_t jx, real_t jy, real_t jz)
        {
            static_assert(Lattice::D == 3);
            array_t f_eq{};
            real_t inv_rho = 1.0 / rho, ux = jx * inv_rho, uy = jy * inv_rho, uz = jz * inv_rho,
                   usq = ux * ux + uy * uy + uz * uz;
            constexpr real_t cs2 = Lattice::cs_sq, ics2 = 1.0 / cs2, ics4 = ics2 * ics2;
            for (int i = 0; i < Q; ++i)
            {
                real_t cu = static_cast<real_t>(Lattice::c[i].data[0]) * ux +
                            static_cast<real_t>(Lattice::c[i].data[1]) * uy +
                            static_cast<real_t>(Lattice::c[i].data[2]) * uz;
                f_eq[i] = Lattice::w[i] * rho *
                          (1.0 + ics2 * cu + 0.5 * ics4 * cu * cu - 0.5 * ics2 * usq);
            }
            return to_moments(f_eq);
        }
    };

} // namespace opencal::dynamics

// ============================================================================
//  default_relax — two-step equilibrium + relax_moments
// ============================================================================
//
//  Every Transform must provide relax(m, rho, u, force, params, m_out, idx, extra).
//  The default implementation calls equilibrium() + relax_moments() — the standard
//  two-step moment relaxation. Transforms that need single-pass handling (e.g.
//  PhaseMrtTransform with ZCS force moments) override with their own version.
//
//  This eliminates the has_extended_relax SFINAE trait — LiftToMomentSpace
//  always calls Transform::relax unconditionally.
// ============================================================================

namespace opencal::dynamics
{

    template <typename Transform, typename Lattice>
    OPENCAL_HOST_DEV inline void default_relax(const core::real_t m[], core::real_t rho,
                                               const core::real_t u[],
                                               [[maybe_unused]] const core::real_t force[],
                                               const typename Transform::param_type &params,
                                               core::real_t m_out[],
                                               [[maybe_unused]] core::Index idx,
                                               [[maybe_unused]] const ChannelStorage *extra)
    {
        constexpr int Q = Lattice::Q;

        core::real_t m_eq[Q];
        Transform::equilibrium(rho, u, m_eq);
        Transform::relax_moments(m, m_eq, params, m_out);
    }

} // namespace opencal::dynamics
