#pragma once
// ============================================================================
//  central_moment_transform.hpp — CentralMomentTransform (VelocityDependent)
// ============================================================================
//
//  矩布局 (2D D2Q9, Q=9):
//    m[0..2] = k̃_20, k̃_02, k̃_11  (中心矩 — shear 松弛, s_nu)
//    m[3]    = rho              (pass-through)
//    m[4..5] = ux, uy           (pass-through)
//    m[6..8] = 0
//
//  矩布局 (3D D3Q19, Q=19):
//    m[0..5] = k̃_xx..k̃_yz  (shear 松弛, s_nu)
//    m[6]    = k̃_tr          (bulk 松弛, s_e=1.19)
//    m[7]    = rho            (pass-through)
//    m[8..10]= ux, uy, uz     (pass-through)
//    m[11..18] = 0
// ============================================================================

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/backend/gpu_dynamics.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <OpenCAL/dynamics/transform/moment_transform.hpp>

namespace opencal::dynamics {

template <typename Lattice>
struct CentralMomentTransform;

// ═══════════════════════════════════════════════════════════════════════
//  D2Q9
// ═══════════════════════════════════════════════════════════════════════
template <>
struct CentralMomentTransform<core::lattice::D2Q9> {
    using Lattice = core::lattice::D2Q9;
    using param_type = backend::DeviceBgkParams;  // only omega configurable
    static constexpr bool is_velocity_dependent = true;
    static constexpr int Q = 9, D = 2;
    static constexpr core::real_t s_e   = core::real_t(1.19);
    static constexpr core::real_t s_eps = core::real_t(1.4);
    static constexpr core::real_t s_q   = core::real_t(1.2);

    OPENCAL_HOST_DEV static void to_moments(
        const core::real_t f[], const core::real_t u[], core::real_t m[])
    {
        core::real_t ux = u[0], uy = u[1];
        core::real_t k00 = 0, k10 = 0, k01 = 0, k20 = 0, k02 = 0, k11 = 0;
        for (int i = 0; i < Q; ++i) {
            core::real_t fi = f[i];
            core::real_t cx = static_cast<core::real_t>(Lattice::c_at(i, 0));
            core::real_t cy = static_cast<core::real_t>(Lattice::c_at(i, 1));
            k00 += fi;  k10 += fi * cx;  k01 += fi * cy;
            k20 += fi * cx * cx;  k02 += fi * cy * cy;  k11 += fi * cx * cy;
        }
        m[0] = k20 - 2*ux*k10 + ux*ux*k00;   // k̃_20
        m[1] = k02 - 2*uy*k01 + uy*uy*k00;   // k̃_02
        m[2] = k11 - ux*k01 - uy*k10 + ux*uy*k00;  // k̃_11
        m[3] = k00;   // rho
        m[4] = ux;    m[5] = uy;
        for (int k = 6; k < Q; ++k) m[k] = 0;
    }

    OPENCAL_HOST_DEV static void equilibrium(
        core::real_t rho, const core::real_t* /*u*/, core::real_t m_eq[])
    {
        constexpr core::real_t cs_sq = Lattice::cs_sq;
        m_eq[0] = cs_sq * rho;  m_eq[1] = cs_sq * rho;  m_eq[2] = 0;
        for (int k = 3; k < Q; ++k) m_eq[k] = 0;
    }

    OPENCAL_HOST_DEV static void relax_moments(
        const core::real_t m[], const core::real_t m_eq[],
        const param_type& p, core::real_t m_out[])
    {
        core::real_t s_nu = p.omega;
        for (int k = 0; k < Q; ++k) m_out[k] = m[k];
        m_out[0] = m[0] - s_nu * (m[0] - m_eq[0]);
        m_out[1] = m[1] - s_nu * (m[1] - m_eq[1]);
        m_out[2] = m[2] - s_nu * (m[2] - m_eq[2]);
    }
    
    OPENCAL_HOST_DEV static void relax(
        const core::real_t m[], core::real_t rho, const core::real_t u[],
        const core::real_t force[], const param_type& params,
        core::real_t m_out[], core::Index idx, const ChannelStorage* channels)
    {
        default_relax<CentralMomentTransform, Lattice>(m, rho, u, force, params, m_out, idx, channels);
    }

    OPENCAL_HOST_DEV static void to_populations(
        const core::real_t m[], core::real_t f[])
    {
        constexpr core::real_t cs_sq = Lattice::cs_sq;
        core::real_t rho = m[3];
        core::real_t u_arr[2] = {m[4], m[5]};

        core::real_t Pi_xx = m[0] - cs_sq * rho;  // k̃'_20 - k̃_eq_20
        core::real_t Pi_yy = m[1] - cs_sq * rho;
        core::real_t Pi_xy = m[2];

        core::real_t cs4 = cs_sq * cs_sq;
        core::real_t h   = core::real_t(0.5) / cs4;
        for (int i = 0; i < Q; ++i) {
            core::real_t feq = opencal::dynamics::compute_feq<Lattice>(i, rho, u_arr);
            core::real_t cx = static_cast<core::real_t>(Lattice::c_at(i, 0));
            core::real_t cy = static_cast<core::real_t>(Lattice::c_at(i, 1));
            core::real_t Qxx = cx * cx - cs_sq, Qyy = cy * cy - cs_sq, Qxy = cx * cy;
            f[i] = feq + Lattice::w_at(i) * h * (Qxx * Pi_xx + Qyy * Pi_yy + 2 * Qxy * Pi_xy);
        }
    }

    OPENCAL_HOST_DEV static core::real_t get_shear_tau(const param_type& p) {
        return core::real_t(1) / p.omega;
    }
    OPENCAL_HOST_DEV static void modify_shear_params(param_type& p, core::real_t tau_eff) {
        p.omega = core::real_t(1) / tau_eff;
    }
    OPENCAL_HOST_DEV static param_type make_default_params(core::real_t omega) {
        return {omega, core::real_t(1) / omega, {}};
    }
};

// ═══════════════════════════════════════════════════════════════════════
//  D3Q19 / D3Q27 generic
// ═══════════════════════════════════════════════════════════════════════
template <typename Lat>
struct CentralMomentTransform {
    using Lattice = Lat;
    using param_type = backend::DeviceBgkParams;
    static constexpr bool is_velocity_dependent = true;
    static constexpr int Q = Lattice::Q, D = Lattice::D;
    static constexpr core::real_t s_e_val = core::real_t(1.19);

    OPENCAL_HOST_DEV static void to_moments(
        const core::real_t f[], const core::real_t u[], core::real_t m[])
    {
        core::real_t ux = u[0], uy = u[1], uz = u[2];
        core::real_t rho = 0;
        core::real_t kxx = 0, kyy = 0, kzz = 0, kxy = 0, kxz = 0, kyz = 0;

        for (int i = 0; i < Q; ++i) {
            core::real_t fi = f[i];
            core::real_t cx = static_cast<core::real_t>(Lattice::c_at(i, 0));
            core::real_t cy = static_cast<core::real_t>(Lattice::c_at(i, 1));
            core::real_t cz = static_cast<core::real_t>(Lattice::c_at(i, 2));
            rho += fi;
            kxx += fi * cx * cx;  kyy += fi * cy * cy;  kzz += fi * cz * cz;
            kxy += fi * cx * cy;  kxz += fi * cx * cz;  kyz += fi * cy * cz;
        }

        m[0] = kxx - ux * ux * rho;  m[1] = kyy - uy * uy * rho;  m[2] = kzz - uz * uz * rho;
        m[3] = kxy - ux * uy * rho;  m[4] = kxz - ux * uz * rho;  m[5] = kyz - uy * uz * rho;
        m[6] = m[0] + m[1] + m[2];  // k̃_tr
        m[7] = rho;
        m[8] = ux;  m[9] = uy;  m[10] = uz;
        for (int k = 11; k < Q; ++k) m[k] = 0;
    }

    OPENCAL_HOST_DEV static void equilibrium(
        core::real_t rho, const core::real_t* /*u*/, core::real_t m_eq[])
    {
        constexpr core::real_t cs_sq = Lattice::cs_sq;
        m_eq[0] = cs_sq * rho;  m_eq[1] = cs_sq * rho;  m_eq[2] = cs_sq * rho;
        m_eq[3] = 0;            m_eq[4] = 0;            m_eq[5] = 0;
        m_eq[6] = 3 * cs_sq * rho;
        for (int k = 7; k < Q; ++k) m_eq[k] = 0;
    }

    OPENCAL_HOST_DEV static void relax_moments(
        const core::real_t m[], const core::real_t m_eq[],
        const param_type& p, core::real_t m_out[])
    {
        core::real_t s_nu = p.omega;
        for (int k = 0; k < Q; ++k) m_out[k] = m[k];
        // Shear relaxation
        for (int k = 0; k < 6; ++k)
            m_out[k] = m[k] - s_nu * (m[k] - m_eq[k]);
        // Bulk trace relaxation
        m_out[6] = m[6] - s_e_val * (m[6] - m_eq[6]);
    }
    OPENCAL_HOST_DEV static void relax(
        const core::real_t m[], core::real_t rho, const core::real_t u[],
        const core::real_t force[], const param_type& params,
        core::real_t m_out[], core::Index idx, const ChannelStorage* channels)
    {
        default_relax<CentralMomentTransform, Lattice>(m, rho, u, force, params, m_out, idx, channels);
    }

    OPENCAL_HOST_DEV static void to_populations(
        const core::real_t m[], core::real_t f[])
    {
        constexpr core::real_t cs_sq = Lattice::cs_sq;
        core::real_t rho = m[7];
        core::real_t u_arr[3] = {m[8], m[9], m[10]};

        core::real_t kc_xx = m[0], kc_yy = m[1], kc_zz = m[2];
        core::real_t kc_xy = m[3], kc_xz = m[4], kc_yz = m[5];
        core::real_t kc_tr_p = m[6];
        core::real_t kc_tr_cur = kc_xx + kc_yy + kc_zz;
        core::real_t tr_corr = (kc_tr_p - kc_tr_cur) / core::real_t(3);
        kc_xx += tr_corr;  kc_yy += tr_corr;  kc_zz += tr_corr;

        core::real_t Pi_xx = kc_xx - cs_sq * rho;
        core::real_t Pi_yy = kc_yy - cs_sq * rho;
        core::real_t Pi_zz = kc_zz - cs_sq * rho;

        core::real_t cs4 = cs_sq * cs_sq;
        core::real_t h   = core::real_t(0.5) / cs4;
        for (int i = 0; i < Q; ++i) {
            core::real_t feq = opencal::dynamics::compute_feq<Lattice>(i, rho, u_arr);
            core::real_t cx  = static_cast<core::real_t>(Lattice::c_at(i, 0));
            core::real_t cy  = static_cast<core::real_t>(Lattice::c_at(i, 1));
            core::real_t cz  = static_cast<core::real_t>(Lattice::c_at(i, 2));
            core::real_t Qxx = cx * cx - cs_sq, Qyy = cy * cy - cs_sq, Qzz = cz * cz - cs_sq;
            f[i] = feq + Lattice::w_at(i) * h
                * (Qxx * Pi_xx + Qyy * Pi_yy + Qzz * Pi_zz
                   + 2 * (cx * cy * kc_xy + cx * cz * kc_xz + cy * cz * kc_yz));
        }
    }

    OPENCAL_HOST_DEV static core::real_t get_shear_tau(const param_type& p) {
        return core::real_t(1) / p.omega;
    }
    OPENCAL_HOST_DEV static void modify_shear_params(param_type& p, core::real_t tau_eff) {
        p.omega = core::real_t(1) / tau_eff;
    }
    OPENCAL_HOST_DEV static param_type make_default_params(core::real_t omega) {
        return {omega, core::real_t(1) / omega, {}};
    }
};

} // namespace opencal::dynamics
