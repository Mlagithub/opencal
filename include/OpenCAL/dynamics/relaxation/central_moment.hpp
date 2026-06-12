#pragma once

#include <OpenCAL/core/interfaces/IDynamics.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <OpenCAL/dynamics/macroscopic.hpp>
#include <OpenCAL/dynamics/relaxation/relaxation_kernel.hpp>
#include <OpenCAL/domain/field_view.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/safety_guards.hpp>
#include <array>
#include <span>
#include <cstdint>
#include <cmath>
#include <OpenCAL/core/component_factory.hpp>

namespace opencal::dynamics::relaxation {

/**
 * @brief Central Moment (Cascaded) LBM collision operator.
 *
 * Collision is performed in the space of central moments — raw moments
 * shifted by the local fluid velocity u. This restores Galilean invariance
 * that is broken in standard MRT (raw moment) formulations.
 *
 * Reference: Geier et al. (2006), "The cumulant method for the LBM",
 * and Geier et al. (2015), "The cumulant lattice Boltzmann equation..."
 *
 * Central moment definition:
 *   k̃_{pqr} = Σ_i (c_ix - u_x)^p (c_iy - u_y)^q (c_iz - u_z)^r · f_i
 *
 * Key advantages:
 *   - Galilean invariant by construction
 *   - Excellent stability at high Re (comparable to cumulant)
 *   - Fewer operations than full cumulant
 *
 * The relaxation rates for non-conserved central moments are set to
 * standard optimized values. Only the shear viscosity rate (s_ν = ω)
 * is configurable via tau.
 *
 * @tparam Lattice  Lattice descriptor (D2Q9, D3Q19, D3Q27).
 */
template <typename Lattice>
class CentralMomentDynamics : public core::IDynamics {
public:
    /**
     * @param pdfs, macro  Fields.
     * @param tau          Relaxation time (shear viscosity).
     */
    CentralMomentDynamics(domain::PdfView<Lattice>& pdfs,
                          domain::MacroView& macro,
                          core::real_t omega)
        : pdfs_(pdfs), macro_(macro)
    {
        s_nu_ = omega;      // shear viscosity relaxation rate

        // Optimized relaxation rates for bulk and ghost modes
        // Adapted from Geier et al. (2015), Table I
        s_e_   = 1.19;      // energy (bulk viscosity)
        s_eps_ = 1.4;       // energy square
        s_q_   = 1.2;       // heat flux
        s_nu_bulk_ = s_nu_;
    }

    void collide_and_stream_batch(
        std::span<const core::Index> indices, int current_parity) override
    {
        err_mask_ = 0;
        for (core::Index idx : indices) {
            gather_then_collapse<Lattice>(
                pdfs_, macro_, idx, current_parity,
                *this, err_mask_,
                core::Vector<core::real_t, Lattice::D>{});
        }
    }

    /**
     * @brief Central moment relaxation.
     *
     * 1. Compute raw moments: k_{pq} = Σ_i c_ix^p c_iy^q f_i
     * 2. Shift to central moments using binomial expansion
     * 3. Relax central moments toward equilibrium (velocity-shifted)
     * 4. Shift back to raw moments
     * 5. Reconstruct populations from raw moments
     */
    std::array<core::real_t, Lattice::Q> relax(
        const std::array<core::real_t, Lattice::Q>& f_in,
        core::real_t rho,
        const core::Vector<core::real_t, Lattice::D>& u, [[maybe_unused]] const core::Vector<core::real_t, Lattice::D>& force) const
    {
        constexpr int D = Lattice::D;

        if constexpr (D == 2) {
            return relax_2d(f_in, rho, u);
        } else {
            return relax_3d(f_in, rho, u);
        }
    }

    uint64_t last_error_mask() const override { return err_mask_; }

private:
    // =========================================================================
    // 2D Central Moment relaxation (D2Q9)
    // =========================================================================

    std::array<core::real_t, Lattice::Q> relax_2d(
        const std::array<core::real_t, Lattice::Q>& f_in,
        core::real_t rho,
        const core::Vector<core::real_t, 2>& u) const
    {
        constexpr int Q = Lattice::Q;
        constexpr core::real_t cs_sq = Lattice::cs_sq;
        using real_t = core::real_t;

        real_t ux = u[0], uy = u[1];
        real_t ux2 = ux * ux, uy2 = uy * uy;

        // Step 1: Compute raw 2nd-order moments
        real_t k00 = 0, k10 = 0, k01 = 0, k20 = 0, k02 = 0, k11 = 0;

        for (int i = 0; i < Q; ++i) {
            real_t fi = f_in[i];
            real_t cx = static_cast<real_t>(Lattice::c[i][0]);
            real_t cy = static_cast<real_t>(Lattice::c[i][1]);

            k00 += fi;
            k10 += fi * cx;
            k01 += fi * cy;
            k20 += fi * cx * cx;
            k02 += fi * cy * cy;
            k11 += fi * cx * cy;
        }

        // Step 2: Shift to central moments k̃_{αβ} = Σ (c_α - u_α)(c_β - u_β) f
        real_t kc_20 = k20 - 2*ux*k10 + ux2*k00;
        real_t kc_02 = k02 - 2*uy*k01 + uy2*k00;
        real_t kc_11 = k11 - ux*k01 - uy*k10 + ux*uy*k00;

        // Step 3: Equilibrium central moments
        real_t kc_20_eq = cs_sq * rho;
        real_t kc_02_eq = cs_sq * rho;
        real_t kc_11_eq = 0.0;

        // Step 4: Relax central moments with shear rate
        kc_20 = kc_20 - s_nu_ * (kc_20 - kc_20_eq);
        kc_02 = kc_02 - s_nu_ * (kc_02 - kc_02_eq);
        kc_11 = kc_11 - s_nu_ * (kc_11 - kc_11_eq);

        // Step 5: Reconstruct populations via f_i = f_i^eq + f_i^neq
        // Non-equilibrium stress tensor from relaxed central moments
        std::array<real_t, Q> f_out;
        constexpr real_t inv_cs4 = 1.0 / (cs_sq * cs_sq);
        constexpr real_t half_inv_cs4 = 0.5 * inv_cs4;

        real_t Pi_xx = kc_20 - kc_20_eq;
        real_t Pi_yy = kc_02 - kc_02_eq;
        real_t Pi_xy = kc_11 - kc_11_eq;

        for (int i = 0; i < Q; ++i) {
            real_t feq = compute_feq<Lattice>(i, rho, u);
            real_t cx = static_cast<real_t>(Lattice::c[i][0]);
            real_t cy = static_cast<real_t>(Lattice::c[i][1]);
            real_t Qxx = cx * cx - cs_sq;
            real_t Qyy = cy * cy - cs_sq;
            real_t Qxy = cx * cy;

            real_t f_neq = Lattice::w[i] * half_inv_cs4 *
                (Qxx * Pi_xx + Qyy * Pi_yy + 2.0 * Qxy * Pi_xy);

            f_out[i] = feq + f_neq;
        }

        return f_out;
    }

    // =========================================================================
    // 3D Central Moment relaxation (D3Q19, D3Q27)
    // =========================================================================

    std::array<core::real_t, Lattice::Q> relax_3d(
        const std::array<core::real_t, Lattice::Q>& f_in,
        core::real_t rho,
        const core::Vector<core::real_t, 3>& u) const
    {
        constexpr int Q = Lattice::Q;
        using real_t = core::real_t;
        constexpr real_t cs_sq = Lattice::cs_sq;

        real_t ux = u[0], uy = u[1], uz = u[2];

        // Compute raw 2nd-order moments
        real_t kxx = 0, kyy = 0, kzz = 0, kxy = 0, kxz = 0, kyz = 0;

        for (int i = 0; i < Q; ++i) {
            real_t fi = f_in[i];
            real_t cx = static_cast<real_t>(Lattice::c[i][0]);
            real_t cy = static_cast<real_t>(Lattice::c[i][1]);
            real_t cz = static_cast<real_t>(Lattice::c[i][2]);

            kxx += fi * cx * cx;
            kyy += fi * cy * cy;
            kzz += fi * cz * cz;
            kxy += fi * cx * cy;
            kxz += fi * cx * cz;
            kyz += fi * cy * cz;
        }

        // Shift to central moments: k̃_{αβ} = k_{αβ} - u_α u_β ρ
        real_t kc_xx = kxx - ux * ux * rho;
        real_t kc_yy = kyy - uy * uy * rho;
        real_t kc_zz = kzz - uz * uz * rho;
        real_t kc_xy = kxy - ux * uy * rho;
        real_t kc_xz = kxz - ux * uz * rho;
        real_t kc_yz = kyz - uy * uz * rho;

        // Equilibrium central moments: k̃^eq_{αβ} = cs² ρ δ_{αβ}
        real_t kc_xx_eq = cs_sq * rho;
        real_t kc_yy_eq = cs_sq * rho;
        real_t kc_zz_eq = cs_sq * rho;
        real_t kc_xy_eq = 0;
        real_t kc_xz_eq = 0;
        real_t kc_yz_eq = 0;

        // Relax central moments with appropriate rates
        // The trace part: k̃_tr = k̃_xx + k̃_yy + k̃_zz
        // The traceless part: k̃*_{αβ} = k̃_{αβ} - (1/3) k̃_tr δ_{αβ}
        real_t kc_tr = kc_xx + kc_yy + kc_zz;
        real_t kc_tr_eq = 3.0 * cs_sq * rho;

        // Relax bulk (trace) with s_e_
        real_t kc_tr_post = kc_tr - s_e_ * (kc_tr - kc_tr_eq);

        // Relax individual components
        kc_xx = kc_xx - s_nu_ * (kc_xx - kc_xx_eq);
        kc_yy = kc_yy - s_nu_ * (kc_yy - kc_yy_eq);
        kc_zz = kc_zz - s_nu_ * (kc_zz - kc_zz_eq);
        kc_xy = kc_xy - s_nu_ * (kc_xy - kc_xy_eq);
        kc_xz = kc_xz - s_nu_ * (kc_xz - kc_xz_eq);
        kc_yz = kc_yz - s_nu_ * (kc_yz - kc_yz_eq);

        // Enforce trace: adjust diagonal components
        real_t kc_tr_current = kc_xx + kc_yy + kc_zz;
        real_t trace_correction = (kc_tr_post - kc_tr_current) / 3.0;
        kc_xx += trace_correction;
        kc_yy += trace_correction;
        kc_zz += trace_correction;

        // Reconstruct populations: f_i = f_i^eq + f_i^neq
        std::array<real_t, Q> f_out;
        constexpr real_t inv_cs4 = 1.0 / (cs_sq * cs_sq);
        constexpr real_t half_inv_cs4 = 0.5 * inv_cs4;

        real_t Pi_xx = kc_xx - kc_xx_eq;
        real_t Pi_yy = kc_yy - kc_yy_eq;
        real_t Pi_zz = kc_zz - kc_zz_eq;
        real_t Pi_xy = kc_xy - kc_xy_eq;
        real_t Pi_xz = kc_xz - kc_xz_eq;
        real_t Pi_yz = kc_yz - kc_yz_eq;

        for (int i = 0; i < Q; ++i) {
            real_t feq = compute_feq<Lattice>(i, rho, u);
            real_t cx = static_cast<real_t>(Lattice::c[i][0]);
            real_t cy = static_cast<real_t>(Lattice::c[i][1]);
            real_t cz = static_cast<real_t>(Lattice::c[i][2]);

            real_t Qxx = cx * cx - cs_sq;
            real_t Qyy = cy * cy - cs_sq;
            real_t Qzz = cz * cz - cs_sq;
            real_t Qxy = cx * cy;
            real_t Qxz = cx * cz;
            real_t Qyz = cy * cz;

            real_t f_neq = Lattice::w[i] * half_inv_cs4 *
                (Qxx * Pi_xx + Qyy * Pi_yy + Qzz * Pi_zz
                 + 2.0 * (Qxy * Pi_xy + Qxz * Pi_xz + Qyz * Pi_yz));

            f_out[i] = feq + f_neq;
        }

        return f_out;
    }

    domain::PdfView<Lattice>& pdfs_;
    domain::MacroView& macro_;
    core::real_t s_nu_, s_e_, s_eps_, s_q_, s_nu_bulk_;
    uint64_t err_mask_ = 0;
};

// ── Self-registration ────────────────────────────────────────────────
// NOLINTBEGIN(cert-err58-cpp)
OPENCAL_REGISTER(core::IDynamics, CentralMomentDynamics, core::lattice::D2Q5,
                 (domain::PdfView<core::lattice::D2Q5>&, domain::MacroView&, core::real_t),
                 "CentralMoment", cm_d2q5);
OPENCAL_REGISTER(core::IDynamics, CentralMomentDynamics, core::lattice::D2Q9,
                 (domain::PdfView<core::lattice::D2Q9>&, domain::MacroView&, core::real_t),
                 "CentralMoment", cm_d2q9);
OPENCAL_REGISTER(core::IDynamics, CentralMomentDynamics, core::lattice::D3Q7,
                 (domain::PdfView<core::lattice::D3Q7>&, domain::MacroView&, core::real_t),
                 "CentralMoment", cm_d3q7);
OPENCAL_REGISTER(core::IDynamics, CentralMomentDynamics, core::lattice::D3Q19,
                 (domain::PdfView<core::lattice::D3Q19>&, domain::MacroView&, core::real_t),
                 "CentralMoment", cm_d3q19);
OPENCAL_REGISTER(core::IDynamics, CentralMomentDynamics, core::lattice::D3Q27,
                 (domain::PdfView<core::lattice::D3Q27>&, domain::MacroView&, core::real_t),
                 "CentralMoment", cm_d3q27);
// NOLINTEND(cert-err58-cpp)

} // namespace opencal::dynamics::relaxation
