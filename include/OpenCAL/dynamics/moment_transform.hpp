#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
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

// =============================================================================
// D3Q19 specialization (D'Humières orthogonal basis, 19 moments)
// =============================================================================

template <>
struct MomentTransform<core::lattice::D3Q19> {
    using Lattice = core::lattice::D3Q19;
    static constexpr int Q = 19;
    using real_t = core::real_t;
    using array_t = std::array<real_t, Q>;

    /// Forward transform: f → m for D3Q19.
    static array_t to_moments(const array_t& f) {
        array_t m{};
        for (int i = 0; i < Q; ++i) m[0] += f[i];  // ρ

        real_t sa = f[1]+f[2]+f[3]+f[4]+f[5]+f[6];
        real_t sd = f[7]+f[8]+f[9]+f[10]+f[11]+f[12]+f[13]+f[14]+f[15]+f[16]+f[17]+f[18];
        m[1]  = -30*f[0] - 11*sa + 8*sd;            // e
        m[2]  =  12*f[0] -  4*sa + sd;               // ε

        m[3]  = f[1]-f[2] + f[7]-f[8]+f[9]-f[10]+f[11]-f[12]+f[13]-f[14];            // jx
        m[4]  = f[3]-f[4] + f[7]-f[8]-f[9]+f[10]+f[15]-f[16]+f[17]-f[18];            // jy
        m[5]  = f[5]-f[6] + f[11]-f[12]-f[13]+f[14]+f[15]-f[16]-f[17]+f[18];         // jz

        m[6]  = -4*(f[1]-f[2]) + (f[7]-f[8]+f[9]-f[10]+f[11]-f[12]+f[13]-f[14]);    // qx
        m[7]  = -4*(f[3]-f[4]) + (f[7]-f[8]-f[9]+f[10]+f[15]-f[16]+f[17]-f[18]);    // qy
        m[8]  = -4*(f[5]-f[6]) + (f[11]-f[12]-f[13]+f[14]+f[15]-f[16]-f[17]+f[18]); // qz

        m[9]  = 2*(f[1]+f[2]) - (f[3]+f[4]+f[5]+f[6]) + (f[7]+f[8]+f[9]+f[10]+f[11]+f[12]+f[13]+f[14]) - 2*(f[15]+f[16]+f[17]+f[18]);  // 3pxx
        m[10] = (f[3]+f[4]) - (f[5]+f[6]) + (f[7]+f[8]+f[9]+f[10]) - (f[11]+f[12]+f[13]+f[14]);  // pww
        m[11] = f[7]+f[8]-f[9]-f[10];   // pxy
        m[12] = f[15]+f[16]-f[17]-f[18]; // pyz
        m[13] = f[11]+f[12]-f[13]-f[14]; // pxz

        m[14] = -2*(f[1]+f[2]) + (f[3]+f[4]+f[5]+f[6]) + (f[7]+f[8]+f[9]+f[10]+f[11]+f[12]+f[13]+f[14]) - 2*(f[15]+f[16]+f[17]+f[18]); // 3πxx
        m[15] = -(f[3]+f[4]) + (f[5]+f[6]) + (f[7]+f[8]+f[9]+f[10]) - (f[11]+f[12]+f[13]+f[14]);   // πww
        m[16] = f[7]-f[8]-f[9]+f[10];    // mx
        m[17] = f[15]-f[16]-f[17]+f[18]; // my
        m[18] = f[11]-f[12]-f[13]+f[14]; // mz
        return m;
    }

    /// Inverse transform: m → f for D3Q19.
    static array_t to_populations(const array_t& m) {
        array_t f{};
        real_t r19=1.0/19.0, r6=1.0/6.0, r8=1.0/8.0, r12=1.0/12.0;
        real_t r18=1.0/18.0, r24=1.0/24.0, r36=1.0/36.0, r72=1.0/72.0;
        real_t r4=1.0/4.0;

        f[0]  = r19*(10*m[0] - 10*m[1] + m[2]);
        f[1]  = r18*(2*m[0]-m[1]-4*m[2]) + r6*(m[3]-m[6]) + r12*(m[9]-m[14]);
        f[2]  = r18*(2*m[0]-m[1]-4*m[2]) - r6*(m[3]-m[6]) + r12*(m[9]-m[14]);
        f[3]  = r18*(2*m[0]-m[1]-4*m[2]) + r6*(m[4]-m[7]) + r24*(m[10]-m[15]) - r36*m[9] - r72*m[14];
        f[4]  = r18*(2*m[0]-m[1]-4*m[2]) - r6*(m[4]-m[7]) + r24*(m[10]-m[15]) - r36*m[9] - r72*m[14];
        f[5]  = r18*(2*m[0]-m[1]-4*m[2]) + r6*(m[5]-m[8]) - r24*(m[10]-m[15]) - r36*m[9] - r72*m[14];
        f[6]  = r18*(2*m[0]-m[1]-4*m[2]) - r6*(m[5]-m[8]) - r24*(m[10]-m[15]) - r36*m[9] - r72*m[14];

        f[7]  = r36*(2*m[0]+m[1]+m[2]) + r8*(m[3]+m[4]+m[6]+m[7]) + r4*(m[11]+m[16]) + r24*(m[9]+m[14]) + r12*(m[10]+m[15]);
        f[8]  = r36*(2*m[0]+m[1]+m[2]) - r8*(m[3]+m[4]+m[6]+m[7]) + r4*(m[11]+m[16]) + r24*(m[9]+m[14]) + r12*(m[10]+m[15]);
        f[9]  = r36*(2*m[0]+m[1]+m[2]) + r8*(-m[3]+m[4]-m[6]+m[7]) - r4*(m[11]+m[16]) + r24*(m[9]+m[14]) + r12*(m[10]+m[15]);
        f[10] = r36*(2*m[0]+m[1]+m[2]) - r8*(-m[3]+m[4]-m[6]+m[7]) - r4*(m[11]+m[16]) + r24*(m[9]+m[14]) + r12*(m[10]+m[15]);

        f[11] = r36*(2*m[0]+m[1]+m[2]) + r8*(m[3]+m[5]+m[6]+m[8]) + r4*(m[13]+m[18]) + r24*(m[9]+m[14]) - r12*(m[10]+m[15]);
        f[12] = r36*(2*m[0]+m[1]+m[2]) - r8*(m[3]+m[5]+m[6]+m[8]) + r4*(m[13]+m[18]) + r24*(m[9]+m[14]) - r12*(m[10]+m[15]);
        f[13] = r36*(2*m[0]+m[1]+m[2]) + r8*(-m[3]+m[5]-m[6]+m[8]) - r4*(m[13]+m[18]) + r24*(m[9]+m[14]) - r12*(m[10]+m[15]);
        f[14] = r36*(2*m[0]+m[1]+m[2]) - r8*(-m[3]+m[5]-m[6]+m[8]) - r4*(m[13]+m[18]) + r24*(m[9]+m[14]) - r12*(m[10]+m[15]);

        f[15] = r36*(2*m[0]+m[1]+m[2]) + r8*(m[4]+m[5]+m[7]+m[8]) + r4*(m[12]+m[17]) - r12*m[9] - r6*m[14];
        f[16] = r36*(2*m[0]+m[1]+m[2]) - r8*(m[4]+m[5]+m[7]+m[8]) + r4*(m[12]+m[17]) - r12*m[9] - r6*m[14];
        f[17] = r36*(2*m[0]+m[1]+m[2]) + r8*(-m[4]+m[5]-m[7]+m[8]) - r4*(m[12]+m[17]) - r12*m[9] - r6*m[14];
        f[18] = r36*(2*m[0]+m[1]+m[2]) - r8*(-m[4]+m[5]-m[7]+m[8]) - r4*(m[12]+m[17]) - r12*m[9] - r6*m[14];
        return f;
    }

    /// Equilibrium moments for D3Q19: ρ, jx, jy, jz.
    static array_t equilibrium(real_t rho, real_t jx, real_t jy, real_t jz) {
        array_t m_eq{};
        real_t inv_rho = 1.0 / rho;
        real_t j2 = (jx*jx + jy*jy + jz*jz) * inv_rho;
        m_eq[0]  = rho;
        m_eq[1]  = -11*rho + 19*j2;
        m_eq[2]  = 3*rho - 5.5*j2;
        m_eq[3]  = jx; m_eq[4] = jy; m_eq[5] = jz;
        m_eq[6]  = -(2.0/3.0)*jx; m_eq[7] = -(2.0/3.0)*jy; m_eq[8] = -(2.0/3.0)*jz;
        m_eq[9]  = (2*jx*jx - jy*jy - jz*jz) * inv_rho;
        m_eq[10] = (jy*jy - jz*jz) * inv_rho;
        m_eq[11] = jx*jy * inv_rho; m_eq[12] = jy*jz * inv_rho; m_eq[13] = jx*jz * inv_rho;
        for (int k = 14; k < Q; ++k) m_eq[k] = 0;
        return m_eq;
    }
};

// =============================================================================
// D3Q27 specialization (D'Humières orthogonal basis, 27 moments, simplified)
// =============================================================================

template <>
struct MomentTransform<core::lattice::D3Q27> {
    using Lattice = core::lattice::D3Q27;
    static constexpr int Q = 27;
    using real_t = core::real_t;
    using array_t = std::array<real_t, Q>;

    /// Forward transform: f → m for D3Q27 (polynomial moments + ghost modes).
    static array_t to_moments(const array_t& f) {
        array_t m{};
        for (int i = 0; i < Q; ++i) m[0] += f[i]; // ρ

        real_t mx=0,my=0,mz=0, me=0,meps=0, mx2=0,my2=0,mz2=0,mxy=0,mxz=0,myz=0;
        real_t qx=0,qy=0,qz=0, mxxy=0,mxyy=0,mxxz=0,mxzz=0,myyz=0,myzz=0,mxyz=0;

        for (int i = 0; i < Q; ++i) {
            int cx=Lattice::cx[i], cy=Lattice::cy[i], cz=Lattice::cz[i];
            real_t fi=f[i]; int c2=cx*cx+cy*cy+cz*cz;
            mx+=fi*cx; my+=fi*cy; mz+=fi*cz;
            me+=fi*(3*c2-2); meps+=fi*((9*c2*c2-15*c2+2)*0.5);
            mx2+=fi*cx*cx; my2+=fi*cy*cy; mz2+=fi*cz*cz;
            mxy+=fi*cx*cy; mxz+=fi*cx*cz; myz+=fi*cy*cz;
            qx+=fi*cx*(5*c2-7); qy+=fi*cy*(5*c2-7); qz+=fi*cz*(5*c2-7);
            mxxy+=fi*cx*cx*cy; mxyy+=fi*cx*cy*cy; mxxz+=fi*cx*cx*cz;
            mxzz+=fi*cx*cz*cz; myyz+=fi*cy*cy*cz; myzz+=fi*cy*cz*cz;
            mxyz+=fi*cx*cy*cz;
        }

        m[0]=m[0]; m[1]=me; m[2]=meps;
        m[3]=mx; m[4]=qx; m[5]=my; m[6]=qy; m[7]=mz; m[8]=qz;
        m[9]=3*mx2-(mx2+my2+mz2); m[10]=3*mxy; m[11]=3*mxz; m[12]=3*myz;
        m[13]=3*(my2-mz2)*0.5; m[14]=mxyz;
        m[15]=mxxy; m[16]=mxxz; m[17]=mxyy; m[18]=myyz; m[19]=mxzz; m[20]=myzz;
        for (int k=21; k<Q; ++k) m[k]=0; // higher-order ghosts
        return m;
    }

    /// Inverse transform: m → f (via Hermite reconstruction of 2nd-order moments).
    static array_t to_populations(const array_t& m) {
        array_t f{};
        real_t rho=m[0], jx=m[3], jy=m[5], jz=m[7];
        real_t inv_rho=1.0/rho;
        constexpr real_t cs2=1.0/3.0, inv_cs2=3.0, inv_cs4=9.0;

        real_t pxx=m[9]/3.0, pxy=m[10]/3.0, pxz=m[11]/3.0, pyz=m[12]/3.0;
        real_t pyy=-0.5*pxx+m[13]/3.0, pzz=-0.5*pxx-m[13]/3.0;

        for (int i=0; i<Q; ++i) {
            int cx=Lattice::cx[i], cy=Lattice::cy[i], cz=Lattice::cz[i];
            real_t cu=cx*jx+cy*jy+cz*jz;
            real_t feq=Lattice::w[i]*(rho+inv_cs2*cu+0.5*inv_cs4*cu*cu*inv_rho-0.5*inv_cs2*rho*(jx*jx+jy*jy+jz*jz)*inv_rho*inv_rho);

            real_t Qxx=cx*cx-cs2, Qyy=cy*cy-cs2, Qzz=cz*cz-cs2;
            real_t Qxy=cx*cy, Qxz=cx*cz, Qyz=cy*cz;
            real_t f_neq=Lattice::w[i]*0.5*inv_cs4*(Qxx*pxx+Qyy*pyy+Qzz*pzz+2*(Qxy*pxy+Qxz*pxz+Qyz*pyz));
            f[i]=feq+f_neq;
        }
        return f;
    }

    static array_t equilibrium(real_t rho, real_t jx, real_t jy, real_t jz) {
        array_t m_eq{};
        real_t inv_rho=1.0/rho, ux=jx*inv_rho, uy=jy*inv_rho, uz=jz*inv_rho;
        real_t u2=ux*ux+uy*uy+uz*uz;
        m_eq[0]=rho; m_eq[1]=rho*(3*u2-2); m_eq[2]=rho*((9*u2*u2-15*u2+2)*0.5);
        m_eq[3]=jx; m_eq[4]=jx*(5*u2-7); m_eq[5]=jy; m_eq[6]=jy*(5*u2-7); m_eq[7]=jz; m_eq[8]=jz*(5*u2-7);
        m_eq[9]=rho*(3*ux*ux-u2); m_eq[10]=3*rho*ux*uy; m_eq[11]=3*rho*ux*uz; m_eq[12]=3*rho*uy*uz;
        m_eq[13]=3*rho*(uy*uy-uz*uz)*0.5; m_eq[14]=rho*ux*uy*uz;
        for (int k=15; k<Q; ++k) m_eq[k]=0;
        return m_eq;
    }
};

} // namespace opencal::lbm::dynamics
