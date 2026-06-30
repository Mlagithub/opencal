#pragma once
// ============================================================================
//  cumulant_transform.hpp — CumulantTransform (VelocityDependentTransform)
// ============================================================================
//
//  矩布局 (2D D2Q9, Q=9):
//    m[0..2] = C_20, C_02, C_11   (累积量 — shear 松弛, ω_nu)
//    m[3..4] = kc_10, kc_01       (中心一阶矩 — pass-through, C→kc 逆变换用)
//    m[5]    = rho                 (pass-through)
//    m[6..7] = ux, uy              (pass-through — to_populations 中 feq 用)
//    m[8]    = 0
//
//  矩布局 (3D D3Q19, Q=19):
//    m[0..2] = C_xx, C_yy, C_zz   (shear 松弛, ω_nu, eq=cs²)
//    m[3..5] = C_xy, C_xz, C_yz   (shear 松弛, ω_nu, eq=0)
//    m[6]    = C_tr                (trace bulk 松弛, ω_bulk, eq=3*cs²)
//    m[7]    = rho                 (pass-through)
//    m[8..10]= ux, uy, uz          (pass-through)
//    m[11..18] = 0
// ============================================================================

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/backend/gpu_dynamics.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <OpenCAL/dynamics/transform/moment_transform.hpp>

namespace opencal::dynamics {

template <typename Lattice>
struct CumulantTransform;

// ═══════════════════════════════════════════════════════════════════════
//  D2Q9
// ═══════════════════════════════════════════════════════════════════════
template <>
struct CumulantTransform<core::lattice::D2Q9> {
    using Lattice = core::lattice::D2Q9;
    using param_type = backend::DeviceCumulantParams;
    static constexpr bool is_velocity_dependent = true;
    static constexpr int Q = 9, D = 2;

    OPENCAL_HOST_DEV static void to_moments(
        const core::real_t f[], const core::real_t u[], core::real_t m[])
    {
        core::real_t ux = u[0], uy = u[1];
        core::real_t k00=0, k10=0, k01=0, k20=0, k02=0, k11=0;
        for (int i = 0; i < Q; ++i) {
            core::real_t fi = f[i];
            core::real_t cx = static_cast<core::real_t>(Lattice::c_at(i, 0));
            core::real_t cy = static_cast<core::real_t>(Lattice::c_at(i, 1));
            k00 += fi;  k10 += fi * cx;  k01 += fi * cy;
            k20 += fi * cx * cx;  k02 += fi * cy * cy;  k11 += fi * cx * cy;
        }

        core::real_t inv_rho = core::real_t(1) / k00;
        core::real_t kc_10  = k10 - ux * k00;
        core::real_t kc_01  = k01 - uy * k00;
        core::real_t kc_20  = k20 - 2*ux*k10 + ux*ux*k00;
        core::real_t kc_02  = k02 - 2*uy*k01 + uy*uy*k00;
        core::real_t kc_11  = k11 - ux*k01 - uy*k10 + ux*uy*k00;

        // Cumulants: C_{ab} = kc_{ab}/ρ − (lower-order correction)
        m[0] = kc_20 * inv_rho - kc_10 * kc_10 * inv_rho * inv_rho;  // C_20
        m[1] = kc_02 * inv_rho - kc_01 * kc_01 * inv_rho * inv_rho;  // C_02
        m[2] = kc_11 * inv_rho - kc_10 * kc_01 * inv_rho * inv_rho;  // C_11
        m[3] = kc_10;  m[4] = kc_01;   // auxiliary: central 1st moments
        m[5] = k00;                     // auxiliary: rho
        m[6] = ux;   m[7] = uy;        // auxiliary: velocity
        m[8] = 0;
    }

    OPENCAL_HOST_DEV static void equilibrium(
        core::real_t /*rho*/, const core::real_t* /*u*/, core::real_t m_eq[])
    {
        constexpr core::real_t cs_sq = Lattice::cs_sq;
        m_eq[0] = cs_sq;  m_eq[1] = cs_sq;  m_eq[2] = 0;
        for (int k = 3; k < Q; ++k) m_eq[k] = 0;
    }

    OPENCAL_HOST_DEV static void relax_moments(
        const core::real_t m[], const core::real_t m_eq[],
        const param_type& p, core::real_t m_out[])
    {
        for (int k = 0; k < Q; ++k) m_out[k] = m[k];
        m_out[0] = m[0] - p.omega_nu * (m[0] - m_eq[0]);
        m_out[1] = m[1] - p.omega_nu * (m[1] - m_eq[1]);
        m_out[2] = m[2] - p.omega_nu * (m[2] - m_eq[2]);
    }
    OPENCAL_HOST_DEV static void relax(
        const core::real_t m[], core::real_t rho, const core::real_t u[],
        const core::real_t force[], const param_type& params,
        core::real_t m_out[], core::Index idx, const ChannelStorage* channels)
    {
        default_relax<CumulantTransform, Lattice>(m, rho, u, force, params, m_out, idx, channels);
    }

    OPENCAL_HOST_DEV static void to_populations(
        const core::real_t m[], core::real_t f[])
    {
        constexpr core::real_t cs_sq = Lattice::cs_sq;
        core::real_t rho = m[5], inv_rho = core::real_t(1) / rho;
        core::real_t kc_10 = m[3], kc_01 = m[4];
        core::real_t ux = m[6], uy = m[7];
        core::real_t u_arr[2] = {ux, uy};

        // C → kc'
        core::real_t kcp_20 = rho * m[0] + kc_10 * kc_10 * inv_rho;
        core::real_t kcp_02 = rho * m[1] + kc_01 * kc_01 * inv_rho;
        core::real_t kcp_11 = rho * m[2] + kc_10 * kc_01 * inv_rho;

        core::real_t Pi_xx = kcp_20 - cs_sq * rho;
        core::real_t Pi_yy = kcp_02 - cs_sq * rho;
        core::real_t Pi_xy = kcp_11;

        core::real_t cs4 = cs_sq * cs_sq;
        core::real_t h = core::real_t(0.5) / cs4;
        for (int i = 0; i < Q; ++i) {
            core::real_t feq = opencal::dynamics::compute_feq<Lattice>(i, rho, u_arr);
            core::real_t cx = static_cast<core::real_t>(Lattice::c_at(i, 0));
            core::real_t cy = static_cast<core::real_t>(Lattice::c_at(i, 1));
            core::real_t Qxx = cx * cx - cs_sq, Qyy = cy * cy - cs_sq, Qxy = cx * cy;
            f[i] = feq + Lattice::w_at(i) * h * (Qxx * Pi_xx + Qyy * Pi_yy + 2 * Qxy * Pi_xy);
        }
    }

    OPENCAL_HOST_DEV static core::real_t get_shear_tau(const param_type& p) {
        return core::real_t(1) / p.omega_nu;
    }
    OPENCAL_HOST_DEV static void modify_shear_params(param_type& p, core::real_t tau_eff) {
        p.omega_nu = core::real_t(1) / tau_eff;
    }
    OPENCAL_HOST_DEV static param_type make_default_params(core::real_t omega) {
        return {omega, core::real_t(1.19), core::real_t(1), core::real_t(1)};
    }
};

// ═══════════════════════════════════════════════════════════════════════
//  D3Q19 / D3Q27 generic
// ═══════════════════════════════════════════════════════════════════════
template <typename Lat>
struct CumulantTransform {
    using Lattice = Lat;
    using param_type = backend::DeviceCumulantParams;
    static constexpr bool is_velocity_dependent = true;
    static constexpr int Q = Lattice::Q, D = Lattice::D;

    OPENCAL_HOST_DEV static void to_moments(
        const core::real_t f[], const core::real_t u[], core::real_t m[])
    {
        core::real_t ux = u[0], uy = u[1], uz = u[2];
        core::real_t rho = 0, kx = 0, ky = 0, kz = 0;
        core::real_t kxx = 0, kyy = 0, kzz = 0, kxy = 0, kxz = 0, kyz = 0;

        for (int i = 0; i < Q; ++i) {
            core::real_t fi = f[i];
            core::real_t cx = static_cast<core::real_t>(Lattice::c_at(i, 0));
            core::real_t cy = static_cast<core::real_t>(Lattice::c_at(i, 1));
            core::real_t cz = static_cast<core::real_t>(Lattice::c_at(i, 2));
            rho += fi;
            kx += fi * cx;  ky += fi * cy;  kz += fi * cz;
            kxx += fi * cx * cx;  kyy += fi * cy * cy;  kzz += fi * cz * cz;
            kxy += fi * cx * cy;  kxz += fi * cx * cz;  kyz += fi * cy * cz;
        }

        core::real_t inv_rho = core::real_t(1) / rho;
        // Central moments — 3D: kc_{ab} = k_{ab} − u_a u_b ρ
        core::real_t kc_xx = kxx - ux * ux * rho;
        core::real_t kc_yy = kyy - uy * uy * rho;
        core::real_t kc_zz = kzz - uz * uz * rho;
        core::real_t kc_xy = kxy - ux * uy * rho;
        core::real_t kc_xz = kxz - ux * uz * rho;
        core::real_t kc_yz = kyz - uy * uz * rho;

        // Cumulants — 3D: C = kc / ρ (no lower-order correction needed)
        m[0] = kc_xx * inv_rho;  m[1] = kc_yy * inv_rho;  m[2] = kc_zz * inv_rho;
        m[3] = kc_xy * inv_rho;  m[4] = kc_xz * inv_rho;  m[5] = kc_yz * inv_rho;
        m[6] = m[0] + m[1] + m[2];  // C_tr = trace (for bulk relaxation)
        m[7] = rho;
        m[8] = ux;  m[9] = uy;  m[10] = uz;
        for (int k = 11; k < Q; ++k) m[k] = 0;
    }

    OPENCAL_HOST_DEV static void equilibrium(
        core::real_t /*rho*/, const core::real_t* /*u*/, core::real_t m_eq[])
    {
        constexpr core::real_t cs_sq = Lattice::cs_sq;
        m_eq[0] = cs_sq;  m_eq[1] = cs_sq;  m_eq[2] = cs_sq;
        m_eq[3] = 0;      m_eq[4] = 0;      m_eq[5] = 0;
        m_eq[6] = 3 * cs_sq;  // trace equilibrium
        for (int k = 7; k < Q; ++k) m_eq[k] = 0;
    }

    OPENCAL_HOST_DEV static void relax_moments(
        const core::real_t m[], const core::real_t m_eq[],
        const param_type& p, core::real_t m_out[])
    {
        for (int k = 0; k < Q; ++k) m_out[k] = m[k];
        // Shear relaxation
        for (int k = 0; k < 6; ++k)
            m_out[k] = m[k] - p.omega_nu * (m[k] - m_eq[k]);
        // Bulk trace relaxation
        m_out[6] = m[6] - p.omega_bulk * (m[6] - m_eq[6]);
    }
    OPENCAL_HOST_DEV static void relax(
        const core::real_t m[], core::real_t rho, const core::real_t u[],
        const core::real_t force[], const param_type& params,
        core::real_t m_out[], core::Index idx, const ChannelStorage* channels)
    {
        default_relax<CumulantTransform, Lattice>(m, rho, u, force, params, m_out, idx, channels);
    }

    OPENCAL_HOST_DEV static void to_populations(
        const core::real_t m[], core::real_t f[])
    {
        constexpr core::real_t cs_sq = Lattice::cs_sq;
        core::real_t rho = m[7];
        core::real_t u_arr[3] = {m[8], m[9], m[10]};

        // Shear-relaxed cumulants
        core::real_t C_xx = m[0], C_yy = m[1], C_zz = m[2];
        core::real_t C_xy = m[3], C_xz = m[4], C_yz = m[5];
        core::real_t C_tr_p = m[6];  // bulk-relaxed trace
        core::real_t C_tr_cur = C_xx + C_yy + C_zz;
        core::real_t tr_corr = (C_tr_p - C_tr_cur) / core::real_t(3);
        C_xx += tr_corr;  C_yy += tr_corr;  C_zz += tr_corr;

        // kc' = ρ · C'
        core::real_t kcp_xx = rho * C_xx, kcp_yy = rho * C_yy, kcp_zz = rho * C_zz;
        core::real_t kcp_xy = rho * C_xy, kcp_xz = rho * C_xz, kcp_yz = rho * C_yz;

        core::real_t Pi_xx = kcp_xx - cs_sq * rho;
        core::real_t Pi_yy = kcp_yy - cs_sq * rho;
        core::real_t Pi_zz = kcp_zz - cs_sq * rho;

        core::real_t cs4  = cs_sq * cs_sq;
        core::real_t h    = core::real_t(0.5) / cs4;
        for (int i = 0; i < Q; ++i) {
            core::real_t feq = opencal::dynamics::compute_feq<Lattice>(i, rho, u_arr);
            core::real_t cx  = static_cast<core::real_t>(Lattice::c_at(i, 0));
            core::real_t cy  = static_cast<core::real_t>(Lattice::c_at(i, 1));
            core::real_t cz  = static_cast<core::real_t>(Lattice::c_at(i, 2));
            core::real_t Qxx = cx * cx - cs_sq, Qyy = cy * cy - cs_sq, Qzz = cz * cz - cs_sq;
            f[i] = feq + Lattice::w_at(i) * h
                * (Qxx * Pi_xx + Qyy * Pi_yy + Qzz * Pi_zz
                   + 2 * (cx * cy * kcp_xy + cx * cz * kcp_xz + cy * cz * kcp_yz));
        }
    }

    OPENCAL_HOST_DEV static core::real_t get_shear_tau(const param_type& p) {
        return core::real_t(1) / p.omega_nu;
    }
    OPENCAL_HOST_DEV static void modify_shear_params(param_type& p, core::real_t tau_eff) {
        p.omega_nu = core::real_t(1) / tau_eff;
    }
    OPENCAL_HOST_DEV static param_type make_default_params(core::real_t omega) {
        return {omega, core::real_t(1.19), core::real_t(1), core::real_t(1)};
    }
};

} // namespace opencal::dynamics
