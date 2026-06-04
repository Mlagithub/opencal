#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <array>

namespace opencal::lbm::dynamics {

/**
 * @brief Moment-space transform matrices for D2Q9 (orthogonal D'Humières basis).
 *
 * Reference: Lallemand & Luo (2000), "Theory of the lattice Boltzmann method:
 * Dispersion, dissipation, isotropy, Galilean invariance, and stability",
 * Phys. Rev. E 61, 6546.
 *
 * Direction order: 0(rest), 1(E), 2(N), 3(W), 4(S), 5(NE), 6(NW), 7(SW), 8(SE)
 *
 * Moment order: ρ, e, ε, jx, qx, jy, qy, pxx, pxy
 */
template <typename Lattice>
struct MomentTransform;

// =============================================================================
// D2Q9 specialization
// =============================================================================

template <>
struct MomentTransform<core::lattice::D2Q9> {
    static constexpr int Q = 9;
    using real_t = core::real_t;
    using array_t = std::array<real_t, Q>;

    /// Forward transform: f → m
    /// m[k] = Σ_i M[k][i] * f[i]
    static array_t to_moments(const array_t& f) {
        array_t m{};

        // Row 0: ρ = Σ f_i
        for (int i = 0; i < Q; ++i) m[0] += f[i];

        // Row 1: e = -4f0 - f1 - f2 - f3 - f4 + 2(f5+f6+f7+f8)
        m[1] = -4*f[0] - f[1] - f[2] - f[3] - f[4]
               + 2*(f[5] + f[6] + f[7] + f[8]);

        // Row 2: ε = 4f0 - 2(f1+f2+f3+f4) + (f5+f6+f7+f8)
        m[2] =  4*f[0] - 2*(f[1] + f[2] + f[3] + f[4])
               + (f[5] + f[6] + f[7] + f[8]);

        // Row 3: jx = f1 - f3 + f5 - f6 - f7 + f8
        m[3] = f[1] - f[3] + f[5] - f[6] - f[7] + f[8];

        // Row 4: qx = -2f1 + 2f3 + f5 - f6 - f7 + f8
        m[4] = -2*f[1] + 2*f[3] + f[5] - f[6] - f[7] + f[8];

        // Row 5: jy = f2 - f4 + f5 + f6 - f7 - f8
        m[5] = f[2] - f[4] + f[5] + f[6] - f[7] - f[8];

        // Row 6: qy = -2f2 + 2f4 + f5 + f6 - f7 - f8
        m[6] = -2*f[2] + 2*f[4] + f[5] + f[6] - f[7] - f[8];

        // Row 7: pxx = f1 - f2 + f3 - f4
        // (f5+f6+f7+f8 terms cancel in standard basis)
        m[7] = f[1] - f[2] + f[3] - f[4];

        // Row 8: pxy = f5 - f6 + f7 - f8
        m[8] = f[5] - f[6] + f[7] - f[8];

        return m;
    }

    /// Inverse transform: m → f
    /// f[i] = Σ_k M⁻¹[i][k] * m[k]
    ///
    /// The inverse matrix rows (normalized) are:
    static array_t to_populations(const array_t& m) {
        array_t f{};
        const real_t inv36 = 1.0 / 36.0;
        const real_t inv12 = 1.0 / 12.0;
        const real_t inv6  = 1.0 / 6.0;
        const real_t inv4  = 1.0 / 4.0;
        const real_t inv9  = 1.0 / 9.0;

        // f[0] = ( 4*m0 - 4*m1 + 4*m2) / 9
        f[0] = inv9 * (4*m[0] - 4*m[1] + 4*m[2]);

        // f[1] = ( 4*m0 - m1 - 2*m2 + 6*m3 - 6*m4 + 9*m7) / 36
        f[1] = inv36 * (4*m[0] - m[1] - 2*m[2] + 6*m[3] - 6*m[4] + 9*m[7]);

        // f[2] = ( 4*m0 - m1 - 2*m2 + 6*m5 - 6*m6 - 9*m7) / 36
        f[2] = inv36 * (4*m[0] - m[1] - 2*m[2] + 6*m[5] - 6*m[6] - 9*m[7]);

        // f[3] = ( 4*m0 - m1 - 2*m2 - 6*m3 + 6*m4 + 9*m7) / 36
        f[3] = inv36 * (4*m[0] - m[1] - 2*m[2] - 6*m[3] + 6*m[4] + 9*m[7]);

        // f[4] = ( 4*m0 - m1 - 2*m2 - 6*m5 + 6*m6 - 9*m7) / 36
        f[4] = inv36 * (4*m[0] - m[1] - 2*m[2] - 6*m[5] + 6*m[6] - 9*m[7]);

        // f[5] = ( 4*m0 + 2*m1 + m2 + 6*m3 + 3*m4 + 6*m5 + 3*m6 + 9*m8) / 36
        f[5] = inv36 * (4*m[0] + 2*m[1] + m[2] + 6*m[3] + 3*m[4] + 6*m[5] + 3*m[6] + 9*m[8]);

        // f[6] = ( 4*m0 + 2*m1 + m2 - 6*m3 - 3*m4 + 6*m5 + 3*m6 - 9*m8) / 36
        f[6] = inv36 * (4*m[0] + 2*m[1] + m[2] - 6*m[3] - 3*m[4] + 6*m[5] + 3*m[6] - 9*m[8]);

        // f[7] = ( 4*m0 + 2*m1 + m2 - 6*m3 - 3*m4 - 6*m5 - 3*m6 + 9*m8) / 36
        f[7] = inv36 * (4*m[0] + 2*m[1] + m[2] - 6*m[3] - 3*m[4] - 6*m[5] - 3*m[6] + 9*m[8]);

        // f[8] = ( 4*m0 + 2*m1 + m2 + 6*m3 + 3*m4 - 6*m5 - 3*m6 - 9*m8) / 36
        f[8] = inv36 * (4*m[0] + 2*m[1] + m[2] + 6*m[3] + 3*m[4] - 6*m[5] - 3*m[6] - 9*m[8]);

        return f;
    }

    /// Equilibrium moments given ρ and momentum j = (jx, jy).
    /// Following Lallemand & Luo (2000) Eq. 63 for the D'Humières basis.
    static array_t equilibrium(real_t rho, real_t jx, real_t jy) {
        array_t m_eq{};
        real_t j2 = (jx*jx + jy*jy) / rho;  // = ρ·|u|²
        m_eq[0] = rho;
        m_eq[1] = -2*rho + 3*j2;
        m_eq[2] = rho - 3*j2;
        m_eq[3] = jx;
        m_eq[4] = -jx;
        m_eq[5] = jy;
        m_eq[6] = -jy;
        m_eq[7] = (jx*jx - jy*jy) / rho;
        m_eq[8] = jx*jy / rho;
        return m_eq;
    }
};

} // namespace opencal::lbm::dynamics
