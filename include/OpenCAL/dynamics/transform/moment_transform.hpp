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
    // D3Q19 (orthogonal D'Humières basis, Lallemand & Luo 2000 ordering)
    // =============================================================================
    template <> struct MomentTransform<core::lattice::D3Q19>
    {
        using Lattice = core::lattice::D3Q19;
        static constexpr int Q = 19;
        using real_t = core::real_t;
        using array_t = std::array<real_t, Q>;

        /// 正交 D'Humières 矩基：ρ, e, ε, jx, qx, jy, qy, jz, qz,
        /// 5 个无迹二阶应力矩，以及完整的更高阶补空间。行在无权内积下两两正交，
        /// 因而 M_inv = Mᵀ / ||M_row||² 精确可逆，且与离散平衡态一致。
        static constexpr std::array<std::array<real_t, Q>, Q> M = {{
                {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
                {30, 11, 11, 11, 11, 11, 11, -8, -8, -8, -8, -8, -8, -8, -8, -8, -8, -8, -8},
                {12, -4, -4, -4, -4, -4, -4, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
                {0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0},
                {0, 4, -4, 0, 0, 0, 0, -1, 1, -1, 1, -1, 1, -1, 1, 0, 0, 0, 0},
                {0, 0, 0, 1, -1, 0, 0, 1, 1, -1, -1, 0, 0, 0, 0, 1, -1, 1, -1},
                {0, 0, 0, 4, -4, 0, 0, -1, -1, 1, 1, 0, 0, 0, 0, -1, 1, -1, 1},
                {0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, 1, -1, -1, 1, 1, -1, -1},
                {0, 0, 0, 0, 0, 4, -4, 0, 0, 0, 0, -1, -1, 1, 1, -1, -1, 1, 1},
                {0, 2, 2, -1, -1, -1, -1, 1, 1, 1, 1, 1, 1, 1, 1, -2, -2, -2, -2},
                {0, 0, 0, 1, 1, -1, -1, 1, 1, 1, 1, -1, -1, -1, -1, 0, 0, 0, 0},
                {0, 0, 0, 0, 0, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 0, 0, 0, 0},
                {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0},
                {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, -1, -1, 1},
                {0, 0, 0, 0, 0, 0, 0, 1, 1, -1, -1, 0, 0, 0, 0, -1, 1, -1, 1},
                {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, -1, -1, -1, -1, 1, 1},
                {0, 0, 0, 0, 0, 0, 0, 1, -1, 1, -1, -1, 1, -1, 1, 0, 0, 0, 0},
                {0, 4, 4, -2, -2, -2, -2, -1, -1, -1, -1, -1, -1, -1, -1, 2, 2, 2, 2},
                {0, 0, 0, 2, 2, -2, -2, -1, -1, -1, -1, 1, 1, 1, 1, 0, 0, 0, 0},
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
        inline static array_t equilibrium(real_t rho, real_t jx, real_t jy, real_t jz)
        {
            array_t f{};
            const real_t inv_rho = real_t(1) / rho;
            const real_t ux = jx * inv_rho;
            const real_t uy = jy * inv_rho;
            const real_t uz = jz * inv_rho;
            const real_t usq = ux * ux + uy * uy + uz * uz;
            for (int i = 0; i < Q; ++i)
            {
                const real_t cx = static_cast<real_t>(Lattice::c_at(i, 0));
                const real_t cy = static_cast<real_t>(Lattice::c_at(i, 1));
                const real_t cz = static_cast<real_t>(Lattice::c_at(i, 2));
                const real_t cu = cx * ux + cy * uy + cz * uz;
                f[i] = Lattice::w_at(i) * rho *
                       (real_t(1) + real_t(3) * cu + real_t(4.5) * cu * cu -
                        real_t(1.5) * usq);
            }
            return to_moments(f);
        }
    };

    // =============================================================================
    // D3Q27 (orthogonal basis spanning all 27 moments)
    // =============================================================================
    template <> struct MomentTransform<core::lattice::D3Q27>
    {
        using Lattice = core::lattice::D3Q27;
        static constexpr int Q = 27;
        using real_t = core::real_t;
        using array_t = std::array<real_t, Q>;

        /// 正交 D'Humières 矩基：ρ, e, ε, jx, qx, jy, qy, jz, qz,
        /// 5 个无迹二阶应力矩，以及完整的更高阶补空间。行在无权内积下两两正交，
        /// 因而 M_inv = Mᵀ / ||M_row||² 精确可逆，且与离散平衡态一致。
        static constexpr std::array<std::array<real_t, Q>, Q> M = {{
                {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
                {2, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1},
                {4, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 1, 1, 1, 1, 1, 1, 1, 1},
                {0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1},
                {0, 4, -4, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0, -2, 2, -2, 2, -2, 2, -2, 2},
                {0, 0, 0, 1, -1, 0, 0, 1, 1, -1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, -1},
                {0, 0, 0, 4, -4, 0, 0, 1, 1, -1, -1, 0, 0, 0, 0, 1, -1, 1, -1, -2, -2, 2, 2, -2, -2, 2, 2},
                {0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, 1, -1, -1, 1, 1, -1, -1, 1, 1, 1, 1, -1, -1, -1, -1},
                {0, 0, 0, 0, 0, 4, -4, 0, 0, 0, 0, 1, 1, -1, -1, 1, 1, -1, -1, -2, -2, -2, -2, 2, 2, 2, 2},
                {0, 2, 2, -1, -1, -1, -1, 1, 1, 1, 1, 1, 1, 1, 1, -2, -2, -2, -2, 0, 0, 0, 0, 0, 0, 0, 0},
                {0, 0, 0, 1, 1, -1, -1, 1, 1, 1, 1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
                {0, 0, 0, 0, 0, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, -1, -1, 1, 1, -1, -1, 1},
                {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 1, -1, 1, -1, -1, 1, -1, 1},
                {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, -1, -1, 1, 1, 1, -1, -1, -1, -1, 1, 1},
                {0, 0, 0, 0, 0, 0, 0, 1, 1, -1, -1, 0, 0, 0, 0, -1, 1, -1, 1, 0, 0, 0, 0, 0, 0, 0, 0},
                {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, -1, -1, -1, -1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0},
                {0, 0, 0, 0, 0, 0, 0, 1, -1, 1, -1, -1, 1, -1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
                {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, -1, -1, 1, -1, 1, 1, -1},
                {0, 4, 4, -2, -2, -2, -2, -1, -1, -1, -1, -1, -1, -1, -1, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0},
                {0, 0, 0, 0, 0, 0, 0, 2, -2, -2, 2, 0, 0, 0, 0, 0, 0, 0, 0, -1, 1, 1, -1, -1, 1, 1, -1},
                {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, -2, -2, 2, 0, 0, 0, 0, -1, 1, -1, 1, 1, -1, 1, -1},
                {0, 0, 0, 2, 2, -2, -2, -1, -1, -1, -1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
                {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, -2, -2, 2, -1, -1, 1, 1, 1, 1, -1, -1},
                {0, 4, -4, 0, 0, 0, 0, -2, 2, -2, 2, -2, 2, -2, 2, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1},
                {0, 0, 0, 4, -4, 0, 0, -2, -2, 2, 2, 0, 0, 0, 0, -2, 2, -2, 2, 1, 1, -1, -1, 1, 1, -1, -1},
                {0, 0, 0, 0, 0, 4, -4, 0, 0, 0, 0, -2, -2, 2, 2, -2, -2, 2, 2, 1, 1, 1, 1, -1, -1, -1, -1},
                {8, -4, -4, -4, -4, -4, -4, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, -1, -1, -1, -1, -1, -1, -1, -1},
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
        inline static array_t equilibrium(real_t rho, real_t jx, real_t jy, real_t jz)
        {
            array_t f{};
            const real_t inv_rho = real_t(1) / rho;
            const real_t ux = jx * inv_rho;
            const real_t uy = jy * inv_rho;
            const real_t uz = jz * inv_rho;
            const real_t usq = ux * ux + uy * uy + uz * uz;
            for (int i = 0; i < Q; ++i)
            {
                const real_t cx = static_cast<real_t>(Lattice::c_at(i, 0));
                const real_t cy = static_cast<real_t>(Lattice::c_at(i, 1));
                const real_t cz = static_cast<real_t>(Lattice::c_at(i, 2));
                const real_t cu = cx * ux + cy * uy + cz * uz;
                f[i] = Lattice::w_at(i) * rho *
                       (real_t(1) + real_t(3) * cu + real_t(4.5) * cu * cu -
                        real_t(1.5) * usq);
            }
            return to_moments(f);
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
