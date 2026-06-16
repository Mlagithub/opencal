#pragma once
// ============================================================================
//  cumulant_relax_op.hpp — Shared Cumulant relaxation operator (CPU + GPU)
// ============================================================================

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/backend/gpu_dynamics.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>

namespace opencal::dynamics::relaxation {

template <typename Lattice>
struct CumulantRelaxOp {
    OPENCAL_HOST_DEV void operator()(
        const core::real_t f_in[],
        core::real_t rho,
        const core::real_t u[],
        const void* d_params,
        core::real_t f_out[]) const
    {
        const auto* p = static_cast<const backend::DeviceCumulantParams*>(d_params);
        constexpr int Q = Lattice::Q;
        constexpr int D = Lattice::D;
        constexpr core::real_t cs_sq = Lattice::cs_sq;
        core::real_t inv_rho = core::real_t(1.0) / rho;
        core::real_t omega_nu   = p->omega_nu;
        core::real_t omega_bulk = p->omega_bulk;

        if constexpr (D == 2) {
            core::real_t ux = u[0], uy = u[1];
            core::real_t k00 = 0, k10 = 0, k01 = 0, k20 = 0, k02 = 0, k11 = 0;

            #pragma unroll
            for (int i = 0; i < Q; ++i) {
                core::real_t fi = f_in[i];
                core::real_t cx = static_cast<core::real_t>(Lattice::c_at(i, 0));
                core::real_t cy = static_cast<core::real_t>(Lattice::c_at(i, 1));
                k00 += fi;
                k10 += fi * cx;  k01 += fi * cy;
                k20 += fi * cx * cx;  k02 += fi * cy * cy;
                k11 += fi * cx * cy;
            }

            core::real_t kc_10 = k10 - ux * k00, kc_01 = k01 - uy * k00;
            core::real_t kc_20 = k20 - 2*ux*k10 + ux*ux*k00;
            core::real_t kc_02 = k02 - 2*uy*k01 + uy*uy*k00;
            core::real_t kc_11 = k11 - ux*k01 - uy*k10 + ux*uy*k00;

            core::real_t C_20 = kc_20 * inv_rho - kc_10 * kc_10 * inv_rho * inv_rho;
            core::real_t C_02 = kc_02 * inv_rho - kc_01 * kc_01 * inv_rho * inv_rho;
            core::real_t C_11 = kc_11 * inv_rho - kc_10 * kc_01 * inv_rho * inv_rho;

            core::real_t C_20_p = C_20 - omega_nu * (C_20 - cs_sq);
            core::real_t C_02_p = C_02 - omega_nu * (C_02 - cs_sq);
            core::real_t C_11_p = C_11 - omega_nu * (C_11 - core::real_t(0));

            core::real_t kcp_20 = rho * C_20_p + kc_10 * kc_10 * inv_rho;
            core::real_t kcp_02 = rho * C_02_p + kc_01 * kc_01 * inv_rho;
            core::real_t kcp_11 = rho * C_11_p + kc_10 * kc_01 * inv_rho;

            core::real_t Pi_xx = kcp_20 - cs_sq * rho;
            core::real_t Pi_yy = kcp_02 - cs_sq * rho;
            core::real_t Pi_xy = kcp_11;

            constexpr core::real_t inv_cs4 = core::real_t(1.0) / (cs_sq * cs_sq);
            constexpr core::real_t half_inv_cs4 = core::real_t(0.5) * inv_cs4;

            #pragma unroll
            for (int i = 0; i < Q; ++i) {
                core::real_t feq = opencal::dynamics::compute_feq<Lattice>(i, rho, u);
                core::real_t cx = static_cast<core::real_t>(Lattice::c_at(i, 0));
                core::real_t cy = static_cast<core::real_t>(Lattice::c_at(i, 1));
                core::real_t Qxx = cx * cx - cs_sq;
                core::real_t Qyy = cy * cy - cs_sq;
                core::real_t Qxy = cx * cy;
                core::real_t f_neq = Lattice::w_at(i) * half_inv_cs4 *
                    (Qxx * Pi_xx + Qyy * Pi_yy + core::real_t(2.0) * Qxy * Pi_xy);
                f_out[i] = feq + f_neq;
            }
        } else {
            core::real_t ux = u[0], uy = u[1], uz = u[2];
            core::real_t kx = 0, ky = 0, kz = 0;
            core::real_t kxx = 0, kyy = 0, kzz = 0, kxy = 0, kxz = 0, kyz = 0;

            #pragma unroll
            for (int i = 0; i < Q; ++i) {
                core::real_t fi = f_in[i];
                core::real_t cx = static_cast<core::real_t>(Lattice::c_at(i, 0));
                core::real_t cy = static_cast<core::real_t>(Lattice::c_at(i, 1));
                core::real_t cz = static_cast<core::real_t>(Lattice::c_at(i, 2));
                kx += fi * cx;  ky += fi * cy;  kz += fi * cz;
                kxx += fi * cx * cx;  kyy += fi * cy * cy;  kzz += fi * cz * cz;
                kxy += fi * cx * cy;  kxz += fi * cx * cz;  kyz += fi * cy * cz;
            }

            core::real_t kc_xx = kxx - 2*ux*kx + ux*ux*rho;
            core::real_t kc_yy = kyy - 2*uy*ky + uy*uy*rho;
            core::real_t kc_zz = kzz - 2*uz*kz + uz*uz*rho;
            core::real_t kc_xy = kxy - ux*ky - uy*kx + ux*uy*rho;
            core::real_t kc_xz = kxz - ux*kz - uz*kx + ux*uz*rho;
            core::real_t kc_yz = kyz - uy*kz - uz*ky + uy*uz*rho;

            core::real_t C_xx = kc_xx * inv_rho, C_yy = kc_yy * inv_rho, C_zz = kc_zz * inv_rho;
            core::real_t C_xy = kc_xy * inv_rho, C_xz = kc_xz * inv_rho, C_yz = kc_yz * inv_rho;

            core::real_t C_tr = C_xx + C_yy + C_zz;
            core::real_t C_tr_eq = core::real_t(3.0) * cs_sq;
            core::real_t C_tr_p = C_tr - omega_bulk * (C_tr - C_tr_eq);

            core::real_t C_xx_p = C_xx - omega_nu * (C_xx - cs_sq);
            core::real_t C_yy_p = C_yy - omega_nu * (C_yy - cs_sq);
            core::real_t C_zz_p = C_zz - omega_nu * (C_zz - cs_sq);
            core::real_t C_xy_p = C_xy - omega_nu * C_xy;
            core::real_t C_xz_p = C_xz - omega_nu * C_xz;
            core::real_t C_yz_p = C_yz - omega_nu * C_yz;

            core::real_t C_tr_cur = C_xx_p + C_yy_p + C_zz_p;
            core::real_t trace_corr = (C_tr_p - C_tr_cur) / core::real_t(3.0);
            C_xx_p += trace_corr;  C_yy_p += trace_corr;  C_zz_p += trace_corr;

            core::real_t kcp_xx = rho * C_xx_p, kcp_yy = rho * C_yy_p, kcp_zz = rho * C_zz_p;
            core::real_t kcp_xy = rho * C_xy_p, kcp_xz = rho * C_xz_p, kcp_yz = rho * C_yz_p;

            core::real_t Pi_xx = kcp_xx - cs_sq * rho;
            core::real_t Pi_yy = kcp_yy - cs_sq * rho;
            core::real_t Pi_zz = kcp_zz - cs_sq * rho;

            constexpr core::real_t inv_cs4 = core::real_t(1.0) / (cs_sq * cs_sq);
            constexpr core::real_t half_inv_cs4 = core::real_t(0.5) * inv_cs4;

            #pragma unroll
            for (int i = 0; i < Q; ++i) {
                core::real_t feq = opencal::dynamics::compute_feq<Lattice>(i, rho, u);
                core::real_t cx = static_cast<core::real_t>(Lattice::c_at(i, 0));
                core::real_t cy = static_cast<core::real_t>(Lattice::c_at(i, 1));
                core::real_t cz = static_cast<core::real_t>(Lattice::c_at(i, 2));
                core::real_t Qxx = cx * cx - cs_sq, Qyy = cy * cy - cs_sq, Qzz = cz * cz - cs_sq;

                core::real_t f_neq = Lattice::w_at(i) * half_inv_cs4 *
                    (Qxx * Pi_xx + Qyy * Pi_yy + Qzz * Pi_zz
                     + core::real_t(2.0) * (cx * cy * kcp_xy + cx * cz * kcp_xz + cy * cz * kcp_yz));
                f_out[i] = feq + f_neq;
            }
        }
    }
};

} // namespace opencal::dynamics::relaxation
