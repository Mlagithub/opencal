#pragma once
// ============================================================================
//  mrt_relax_op.hpp — Shared MRT relaxation operator (CPU + GPU)
// ============================================================================

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/backend/gpu_dynamics.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>

namespace opencal::dynamics::relaxation {

template <typename Lattice>
struct MrtRelaxOp {
    OPENCAL_HOST_DEV void operator()(
        const core::real_t f_in[],
        core::real_t rho,
        const core::real_t u[],
        const void* d_params,
        core::real_t f_out[]) const
    {
        const auto* p = static_cast<const backend::DeviceMrtParams*>(d_params);
        constexpr int Q = Lattice::Q;
        constexpr int D = Lattice::D;

        if constexpr (Q == 9 && D == 2) {
            // ── D2Q9 MRT (Lallemand & Luo 2000) ──
            core::real_t f[9];
            #pragma unroll
            for (int i = 0; i < 9; ++i) f[i] = f_in[i];

            core::real_t m[9];
            m[0] = f[0]+f[1]+f[2]+f[3]+f[4]+f[5]+f[6]+f[7]+f[8];
            m[1] = -4*f[0] - f[1] - f[2] - f[3] - f[4]
                   + 2*(f[5] + f[6] + f[7] + f[8]);
            m[2] = 4*f[0] - 2*(f[1]+f[2]+f[3]+f[4]) + (f[5]+f[6]+f[7]+f[8]);
            m[3] = f[1] - f[3] + f[5] - f[6] - f[7] + f[8];
            m[4] = -2*(f[1] - f[3]) + f[5] - f[6] - f[7] + f[8];
            m[5] = f[2] - f[4] + f[5] + f[6] - f[7] - f[8];
            m[6] = -2*(f[2] - f[4]) + f[5] + f[6] - f[7] - f[8];
            m[7] = f[1] + f[3] - f[2] - f[4];
            m[8] = f[5] - f[6] + f[7] - f[8];

            core::real_t jx = rho * u[0], jy = rho * u[1];
            core::real_t inv_rho = core::real_t(1.0) / rho;
            core::real_t j2 = (jx*jx + jy*jy) * inv_rho;
            core::real_t m_eq[9];
            m_eq[0] = rho;
            m_eq[1] = core::real_t(-2.0)*rho + core::real_t(3.0)*j2;
            m_eq[2] = rho - core::real_t(3.0)*j2;
            m_eq[3] = jx;  m_eq[4] = -jx;
            m_eq[5] = jy;  m_eq[6] = -jy;
            m_eq[7] = (jx*jx - jy*jy) * inv_rho;
            m_eq[8] = jx*jy * inv_rho;

            #pragma unroll
            for (int k = 0; k < 9; ++k)
                m[k] -= p->s[k] * (m[k] - m_eq[k]);

            f_out[0] = (m[0] - m[1] + m[2]) / core::real_t(9.0);
            f_out[1] = m[0]/9 - m[1]/36 - m[2]/18 + m[3]/6 - m[4]/6 + m[7]/4;
            f_out[2] = m[0]/9 - m[1]/36 - m[2]/18 + m[5]/6 - m[6]/6 - m[7]/4;
            f_out[3] = m[0]/9 - m[1]/36 - m[2]/18 - m[3]/6 + m[4]/6 + m[7]/4;
            f_out[4] = m[0]/9 - m[1]/36 - m[2]/18 - m[5]/6 + m[6]/6 - m[7]/4;
            f_out[5] = m[0]/9 + m[1]/18 + m[2]/36 + m[3]/6 - m[4]/12 + m[5]/6 - m[6]/12 + m[8]/4;
            f_out[6] = m[0]/9 + m[1]/18 + m[2]/36 - m[3]/6 + m[4]/12 + m[5]/6 - m[6]/12 - m[8]/4;
            f_out[7] = m[0]/9 + m[1]/18 + m[2]/36 - m[3]/6 + m[4]/12 - m[5]/6 + m[6]/12 + m[8]/4;
            f_out[8] = m[0]/9 + m[1]/18 + m[2]/36 + m[3]/6 - m[4]/12 - m[5]/6 + m[6]/12 - m[8]/4;
        } else {
            // ── 3D MRT fallback: Regularized-style with s[] relaxation ──
            constexpr core::real_t cs_sq = Lattice::cs_sq;
            constexpr core::real_t inv_cs4 = core::real_t(1.0) / (cs_sq * cs_sq);

            core::real_t feq[Q];
            #pragma unroll
            for (int i = 0; i < Q; ++i)
                feq[i] = opencal::dynamics::compute_feq<Lattice>(i, rho, u);

            core::real_t Pi[3][3] = {};
            #pragma unroll
            for (int i = 0; i < Q; ++i) {
                core::real_t f_neq = f_in[i] - feq[i];
                #pragma unroll
                for (int a = 0; a < D; ++a) {
                    core::real_t ca = static_cast<core::real_t>(Lattice::c_at(i, a));
                    #pragma unroll
                    for (int b = 0; b < D; ++b) {
                        Pi[a][b] += ca * static_cast<core::real_t>(Lattice::c_at(i, b)) * f_neq;
                    }
                }
            }

            core::real_t omega_eff = p->s[1];
            if (omega_eff < core::real_t(0.001)) omega_eff = core::real_t(1.0);
            core::real_t one_minus_omega = core::real_t(1.0) - omega_eff;
            core::real_t scale = core::real_t(0.5) * inv_cs4;

            #pragma unroll
            for (int i = 0; i < Q; ++i) {
                core::real_t sum = 0;
                #pragma unroll
                for (int a = 0; a < D; ++a) {
                    core::real_t ca = static_cast<core::real_t>(Lattice::c_at(i, a));
                    #pragma unroll
                    for (int b = 0; b < D; ++b) {
                        core::real_t Q_ab = ca * static_cast<core::real_t>(Lattice::c_at(i, b));
                        if (a == b) Q_ab -= cs_sq;
                        sum += Q_ab * Pi[a][b];
                    }
                }
                core::real_t f_neq = Lattice::w_at(i) * scale * sum;
                f_out[i] = feq[i] + one_minus_omega * f_neq;
            }
        }
    }
};

} // namespace opencal::dynamics::relaxation
