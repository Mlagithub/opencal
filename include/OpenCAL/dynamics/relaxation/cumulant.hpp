#pragma once

#include <OpenCAL/core/interfaces/IDynamics.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <OpenCAL/dynamics/macroscopic.hpp>
#include <OpenCAL/dynamics/relaxation/relaxation_kernel.hpp>
#include <OpenCAL/dynamics/relaxation/cumulant_relax_op.hpp>
#include <OpenCAL/domain/field_view.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/safety_guards.hpp>
#ifdef OPENCAL_ENABLE_CUDA
#include <OpenCAL/backend/gpu_dynamics.hpp>
#endif
#include <array>
#include <cstdint>
#include <cmath>
#include <OpenCAL/core/component_factory.hpp>

namespace opencal::dynamics::relaxation {

/**
 * @brief Cumulant LBM collision operator.
 *
 * Collision is performed in cumulant space — the logarithm of the
 * moment-generating function's Taylor expansion. Cumulants are
 * statistically independent by construction, eliminating spurious
 * cross-coupling between modes that plagues MRT and central moment
 * formulations.
 *
 * Reference: Geier et al. (2015), "The cumulant lattice Boltzmann
 * equation in three dimensions: Theory and validation",
 * Computers & Mathematics with Applications 70(4), 507–547.
 *
 * Cumulant definition:
 *   C_{αβγ} = ∂^n ln( Σ_i exp(Ξ·c_i) f_i ) / ∂Ξ_x^α ∂Ξ_y^β ∂Ξ_z^γ |_{Ξ=0}
 *
 * where central moments are first computed (shifted by u), then
 * converted to cumulants via the standard moment-to-cumulant relations.
 *
 * Key advantages:
 *   - Statistically optimal: cumulants are uncorrelated
 *   - Best stability at ultra-high Reynolds numbers (Re > 10⁵)
 *   - Galilean invariant (via central moment shift)
 *
 * For D2Q9, the cumulants up to 4th order are relaxed.
 * For 3D (D3Q19/D3Q27), the 2nd-order cumulants (stress tensor) are
 * relaxed with appropriate rates.
 *
 * @tparam Lattice  Lattice descriptor (D2Q9, D3Q19, D3Q27).
 */
template <typename Lattice>
class CumulantDynamics : public core::IDynamics
#ifdef OPENCAL_ENABLE_CUDA
                       , public backend::IDeviceSyncable
#endif
{
public:
    /**
     * @param pdfs, macro  Fields.
     * @param tau          Relaxation time (shear viscosity).
     */
    CumulantDynamics(domain::PdfView<Lattice>& pdfs,
                     domain::MacroView& macro,
                     core::real_t omega)
        : pdfs_(pdfs), macro_(macro)
    {
        omega_nu_ = omega;           // shear viscosity rate
        omega_bulk_ = 1.19;           // bulk viscosity rate
        omega_3_ = 1.0;              // 3rd-order cumulant rate
        omega_4_ = 1.0;              // 4th-order cumulant rate
    }

    void collide_and_stream_batch(
        core::span<const core::Index> indices, int current_parity) override
    {
        err_mask_ = 0;
        for (core::Index idx : indices) {
            gather_then_collapse<Lattice>(
                pdfs_, macro_, idx, current_parity,
                *this, err_mask_,
                core::Vector<core::real_t, Lattice::D>{});
        }
    }

    /// Cumulant relaxation — delegates to shared CumulantRelaxOp (Phase 1 unified path).
    std::array<core::real_t, Lattice::Q> relax(
        const std::array<core::real_t, Lattice::Q>& f_in,
        core::real_t rho,
        const core::Vector<core::real_t, Lattice::D>& u,
        [[maybe_unused]] const core::Vector<core::real_t, Lattice::D>& force) const
    {
        backend::DeviceCumulantParams params{omega_nu_, omega_bulk_, omega_3_, omega_4_};
        std::array<core::real_t, Lattice::Q> f_out;
        CumulantRelaxOp<Lattice>{}(f_in.data(), rho, u.data_ptr(), &params, f_out.data());
        return f_out;
    }

    uint64_t last_error_mask() const override { return err_mask_; }

    // ── IDeviceSyncable ──
#ifdef OPENCAL_ENABLE_CUDA
    bool device_params_dirty() const override { return params_dirty_; }
    void clear_device_params_dirty() override { params_dirty_ = false; }

    backend::DeviceCumulantParams device_params() const {
        backend::DeviceCumulantParams p{};
        p.omega_nu   = omega_nu_;
        p.omega_bulk = omega_bulk_;
        p.omega_3    = omega_3_;
        p.omega_4    = omega_4_;
        return p;
    }
#endif

    void set_body_force(const core::Vector<core::real_t, 3>& /*F*/) override {
        params_dirty_ = true;
    }

private:
    // =========================================================================
    // 2D Cumulant relaxation (D2Q9)
    // =========================================================================

    std::array<core::real_t, Lattice::Q> relax_2d(
        const std::array<core::real_t, Lattice::Q>& f_in,
        core::real_t rho,
        const core::Vector<core::real_t, 2>& u) const
    {
        constexpr int Q = Lattice::Q;
        using real_t = core::real_t;
        constexpr real_t cs_sq = Lattice::cs_sq;

        real_t ux = u[0], uy = u[1];
        real_t ux2 = ux * ux, uy2 = uy * uy;

        // Compute raw moments up to 4th order
        real_t k00 = 0, k10 = 0, k01 = 0;
        real_t k20 = 0, k02 = 0, k11 = 0;
        real_t k21 = 0, k12 = 0;

        for (int i = 0; i < Q; ++i) {
            real_t fi = f_in[i];
            real_t cx = static_cast<real_t>(Lattice::c[i][0]);
            real_t cy = static_cast<real_t>(Lattice::c[i][1]);
            real_t cx2 = cx * cx, cy2 = cy * cy;

            k00 += fi;
            k10 += fi * cx;   k01 += fi * cy;
            k20 += fi * cx2;  k02 += fi * cy2;
            k11 += fi * cx * cy;
            k21 += fi * cx2 * cy;
            k12 += fi * cx * cy2;
        }

        // Shift to central moments k̃_{pq} = Σ(cx-ux)^p(cy-uy)^q f_i
        real_t kc_10 = k10 - ux * k00;
        real_t kc_01 = k01 - uy * k00;

        real_t kc_20 = k20 - 2*ux*k10 + ux2*k00;
        real_t kc_02 = k02 - 2*uy*k01 + uy2*k00;
        real_t kc_11 = k11 - ux*k01 - uy*k10 + ux*uy*k00;

        real_t kc_21 = k21 - 2*ux*k11 - uy*k20 + ux2*k01 + 2*ux*uy*k10 - ux2*uy*k00;
        real_t kc_12 = k12 - 2*uy*k11 - ux*k02 + uy2*k10 + 2*ux*uy*k01 - ux*uy2*k00;

        // Convert central moments to cumulants
        // C_{pq} from k̃_{pq} using moment-to-cumulant relations
        // For small Mach: C_{pq} ≈ k̃_{pq} / ρ (2nd order)
        // Exact cumulants include product corrections
        real_t inv_rho = 1.0 / rho;
        real_t inv_rho2 = inv_rho * inv_rho;
        real_t inv_rho3 = inv_rho * inv_rho * inv_rho;

        // Cumulants (exact moment-to-cumulant relations)
        // C_20 = (k̃_20 k̃_00 - k̃_10²) / k̃_00² = k̃_20/ρ (since k̃_10 ≈ 0)
        real_t C_20 = kc_20 * inv_rho - kc_10 * kc_10 * inv_rho2;
        real_t C_02 = kc_02 * inv_rho - kc_01 * kc_01 * inv_rho2;
        real_t C_11 = kc_11 * inv_rho - kc_10 * kc_01 * inv_rho2;

        // C_21 = (k̃_21 ρ - k̃_20 k̃_01 - 2 k̃_11 k̃_10) / ρ² + 2 k̃_10² k̃_01 / ρ³
        real_t C_21 = kc_21 * inv_rho
                     - (kc_20 * kc_01 + 2 * kc_11 * kc_10) * inv_rho2
                     + 2 * kc_10 * kc_10 * kc_01 * inv_rho3;

        real_t C_12 = kc_12 * inv_rho
                     - (kc_02 * kc_10 + 2 * kc_11 * kc_01) * inv_rho2
                     + 2 * kc_01 * kc_01 * kc_10 * inv_rho3;

        // Equilibrium cumulants
        // C_{pq}^eq: only diagonal 2nd-order cumulants are non-zero
        real_t C_20_eq = cs_sq;    // = cs²
        real_t C_02_eq = cs_sq;
        real_t C_11_eq = 0.0;
        real_t C_21_eq = 0.0;
        real_t C_12_eq = 0.0;

        // Relax cumulants
        real_t C_20_p = C_20 - omega_nu_ * (C_20 - C_20_eq);
        real_t C_02_p = C_02 - omega_nu_ * (C_02 - C_02_eq);
        real_t C_11_p = C_11 - omega_nu_ * (C_11 - C_11_eq);

        // 3rd-order cumulants: relax but not used for 2nd-order reconstruction
        (void)(C_21 - omega_3_ * (C_21 - C_21_eq));
        (void)(C_12 - omega_3_ * (C_12 - C_12_eq));

        // Convert post-collision cumulants back to central moments
        real_t kcp_20 = rho * C_20_p + kc_10 * kc_10 * inv_rho;
        real_t kcp_02 = rho * C_02_p + kc_01 * kc_01 * inv_rho;
        real_t kcp_11 = rho * C_11_p + kc_10 * kc_01 * inv_rho;

        // Reconstruct populations: f_i = f_i^eq + f_i^neq,post
        std::array<real_t, Q> f_out;
        constexpr real_t inv_cs4 = 1.0 / (cs_sq * cs_sq);
        constexpr real_t half_inv_cs4 = 0.5 * inv_cs4;

        // Post-collision non-equilibrium stress from cumulants
        real_t Pi_xx = kcp_20 - cs_sq * rho;
        real_t Pi_yy = kcp_02 - cs_sq * rho;
        real_t Pi_xy = kcp_11;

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
    // 3D Cumulant relaxation (D3Q19, D3Q27)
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
        real_t inv_rho = 1.0 / rho;

        // Compute raw 2nd-order moments
        real_t kxx = 0, kyy = 0, kzz = 0, kxy = 0, kxz = 0, kyz = 0;
        real_t kx = 0, ky = 0, kz = 0;

        for (int i = 0; i < Q; ++i) {
            real_t fi = f_in[i];
            real_t cx = static_cast<real_t>(Lattice::c[i][0]);
            real_t cy = static_cast<real_t>(Lattice::c[i][1]);
            real_t cz = static_cast<real_t>(Lattice::c[i][2]);

            kx += fi * cx;
            ky += fi * cy;
            kz += fi * cz;
            kxx += fi * cx * cx;
            kyy += fi * cy * cy;
            kzz += fi * cz * cz;
            kxy += fi * cx * cy;
            kxz += fi * cx * cz;
            kyz += fi * cy * cz;
        }

        // Central moments: k̃_{αβ} = k_{αβ} - u_α k_β - u_β k_α + u_α u_β ρ
        // (simplified since k_α/ρ ≈ u_α in the central frame)
        real_t kc_xx = kxx - 2*ux*kx + ux*ux*rho;
        real_t kc_yy = kyy - 2*uy*ky + uy*uy*rho;
        real_t kc_zz = kzz - 2*uz*kz + uz*uz*rho;
        real_t kc_xy = kxy - ux*ky - uy*kx + ux*uy*rho;
        real_t kc_xz = kxz - ux*kz - uz*kx + ux*uz*rho;
        real_t kc_yz = kyz - uy*kz - uz*ky + uy*uz*rho;

        // Cumulants from central moments
        // C_{αβ} = k̃_{αβ}/ρ - (k̃_α k̃_β)/ρ²
        real_t C_xx = kc_xx * inv_rho;
        real_t C_yy = kc_yy * inv_rho;
        real_t C_zz = kc_zz * inv_rho;
        real_t C_xy = kc_xy * inv_rho;
        real_t C_xz = kc_xz * inv_rho;
        real_t C_yz = kc_yz * inv_rho;

        // Equilibrium cumulants
        real_t C_xx_eq = cs_sq, C_yy_eq = cs_sq, C_zz_eq = cs_sq;
        real_t C_xy_eq = 0, C_xz_eq = 0, C_yz_eq = 0;

        // Relax cumulants
        // Trace (bulk) relaxation
        real_t C_tr = C_xx + C_yy + C_zz;
        real_t C_tr_eq = 3.0 * cs_sq;
        real_t C_tr_p = C_tr - omega_bulk_ * (C_tr - C_tr_eq);

        // Deviatoric relaxation
        real_t C_xx_p = C_xx - omega_nu_ * (C_xx - C_xx_eq);
        real_t C_yy_p = C_yy - omega_nu_ * (C_yy - C_yy_eq);
        real_t C_zz_p = C_zz - omega_nu_ * (C_zz - C_zz_eq);
        real_t C_xy_p = C_xy - omega_nu_ * (C_xy - C_xy_eq);
        real_t C_xz_p = C_xz - omega_nu_ * (C_xz - C_xz_eq);
        real_t C_yz_p = C_yz - omega_nu_ * (C_yz - C_yz_eq);

        // Enforce trace on post-collision cumulants
        real_t C_tr_current = C_xx_p + C_yy_p + C_zz_p;
        real_t trace_corr = (C_tr_p - C_tr_current) / 3.0;
        C_xx_p += trace_corr;
        C_yy_p += trace_corr;
        C_zz_p += trace_corr;

        // Convert back to central moments
        real_t kcp_xx = rho * C_xx_p;
        real_t kcp_yy = rho * C_yy_p;
        real_t kcp_zz = rho * C_zz_p;
        real_t kcp_xy = rho * C_xy_p;
        real_t kcp_xz = rho * C_xz_p;
        real_t kcp_yz = rho * C_yz_p;

        // Reconstruct populations
        std::array<real_t, Q> f_out;
        constexpr real_t inv_cs4 = 1.0 / (cs_sq * cs_sq);
        constexpr real_t half_inv_cs4 = 0.5 * inv_cs4;

        real_t Pi_xx = kcp_xx - cs_sq * rho;
        real_t Pi_yy = kcp_yy - cs_sq * rho;
        real_t Pi_zz = kcp_zz - cs_sq * rho;
        real_t Pi_xy = kcp_xy;
        real_t Pi_xz = kcp_xz;
        real_t Pi_yz = kcp_yz;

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
    core::real_t omega_nu_, omega_bulk_, omega_3_, omega_4_;
    uint64_t err_mask_ = 0;
    mutable bool params_dirty_ = false;
};

// ── Self-registration ────────────────────────────────────────────────
// NOLINTBEGIN(cert-err58-cpp)
OPENCAL_REGISTER(core::IDynamics, CumulantDynamics, core::lattice::D2Q5,
                 (domain::PdfView<core::lattice::D2Q5>&, domain::MacroView&, core::real_t),
                 "Cumulant", cumulant_d2q5);
OPENCAL_REGISTER(core::IDynamics, CumulantDynamics, core::lattice::D2Q9,
                 (domain::PdfView<core::lattice::D2Q9>&, domain::MacroView&, core::real_t),
                 "Cumulant", cumulant_d2q9);
OPENCAL_REGISTER(core::IDynamics, CumulantDynamics, core::lattice::D3Q7,
                 (domain::PdfView<core::lattice::D3Q7>&, domain::MacroView&, core::real_t),
                 "Cumulant", cumulant_d3q7);
OPENCAL_REGISTER(core::IDynamics, CumulantDynamics, core::lattice::D3Q19,
                 (domain::PdfView<core::lattice::D3Q19>&, domain::MacroView&, core::real_t),
                 "Cumulant", cumulant_d3q19);
OPENCAL_REGISTER(core::IDynamics, CumulantDynamics, core::lattice::D3Q27,
                 (domain::PdfView<core::lattice::D3Q27>&, domain::MacroView&, core::real_t),
                 "Cumulant", cumulant_d3q27);
// NOLINTEND(cert-err58-cpp)

} // namespace opencal::dynamics::relaxation
