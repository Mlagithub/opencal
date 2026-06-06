#pragma once

#include <OpenCAL/core/interfaces/IDynamics.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <OpenCAL/dynamics/macroscopic.hpp>
#include <OpenCAL/dynamics/relaxation/relaxation_kernel.hpp>
#include <OpenCAL/domain/field.hpp>
#include <OpenCAL/domain/neighbor_index.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/safety_guards.hpp>
#include <array>
#include <span>
#include <cstdint>
#include <cmath>
#include <type_traits>

namespace opencal::dynamics::sgs {

/**
 * @brief Compile-time SGS turbulence decorator for LBM collision operators.
 *
 * Wraps any collision model with a subgrid-scale eddy viscosity model,
 * producing a spatially-varying effective relaxation time:
 *
 *   τ_eff(x,t) = τ + 3 · ν_t(x,t)
 *
 * where ν_t is computed from the resolved strain rate via the SGS model,
 * and the factor 3 comes from the lattice scaling ν = cs²(τ - 1/2) with
 * cs² = 1/3 → τ_eff = τ + ν_t / cs² = τ + 3·ν_t.
 *
 * The strain rate tensor is estimated from the non-equilibrium stress:
 *   Π_{αβ}^neq = Σ_i c_{iα} c_{iβ} (f_i - f_i^eq)
 *   S_{αβ} ≈ -Π_{αβ}^neq / (2 ρ cs² τ)
 *
 * Template parameters:
 * @tparam Lattice     Lattice descriptor (D2Q9, D3Q19, D3Q27).
 * @tparam SgsModel    SGS model type (SmagorinskySgs, WaleSgs, etc.).
 *
 * Usage:
 * @code
 *   auto base_bgk = std::make_shared<BgkDynamics<D3Q19>>(pdfs, macro, omega, Nx, Ny, Nz);
 *   // For SGS, wrap with decorator:
 *   SmagorinskySgs smag(0.1);   // Cs = 0.1
 *   auto sgs_dyn = std::make_shared<SgsDecorator<D3Q19, SmagorinskySgs>>(
 *       pdfs, macro, tau, Nx, Ny, Nz, smag);
 * @endcode
 *
 * The decorator implements its own collide_and_stream_batch using the
 * shared gather_then_collapse kernel, and provides a relax() method
 * that computes the SGS contribution before applying BGK relaxation.
 */
template <typename Lattice, typename SgsModel>
class SgsDecorator : public core::IDynamics {
public:
    /**
     * @param pdfs, macro  Fields.
     * @param tau           Base relaxation time (laminar).
     * @param Nx,Ny,Nz     Grid dimensions.
     * @param sgs_model    SGS model instance.
     */
    SgsDecorator(domain::PdfView<Lattice>& pdfs,
                 domain::MacroView& macro,
                 core::real_t tau,
                 core::Index Nx, core::Index Ny, core::Index Nz,
                 const SgsModel& sgs_model = SgsModel{},
                 bool per_x = false, bool per_y = false, bool per_z = false,
                 core::Vector<core::real_t, Lattice::D> body_force = {})
        : pdfs_(pdfs), macro_(macro),
          tau0_(tau),
          Nx_(Nx), Ny_(Ny), Nz_(Nz),
          sgs_(sgs_model),
          per_x_(per_x), per_y_(per_y), per_z_(per_z),
          body_force_(body_force)
    {}

    // =========================================================================
    // Level 1: Core fused collide-and-stream
    // =========================================================================

    void collide_and_stream_batch(
        std::span<const core::Index> indices, int current_parity) override
    {
        err_mask_ = 0;
        for (core::Index idx : indices) {
            relaxation::gather_then_collapse<Lattice>(
                pdfs_, macro_, idx, current_parity,
                Nx_, Ny_, Nz_, *this, err_mask_,
                core::Vector<core::real_t, Lattice::D>{},
                per_x_, per_y_, per_z_);
        }
    }

    // =========================================================================
    // Collapse-phase contract: f_in, rho, u → f_out (BGK + SGS)
    // =========================================================================

    /**
     * @brief BGK relaxation with SGS-modified eddy viscosity.
     *
     * 1. Compute f_i^eq and non-equilibrium stress Π_{αβ}^neq.
     * 2. Estimate strain rate: S_{αβ} ≈ -Π_{αβ}^neq / (2 ρ cs² τ₀).
     * 3. Compute ν_t from SGS model.
     * 4. Compute effective omega: ω_eff = 1 / (τ₀ + 3·ν_t).
     * 5. BGK relax: f_out[i] = f_in[i] - ω_eff · (f_in[i] - f_i^eq).
     */
    std::array<core::real_t, Lattice::Q> relax(
        const std::array<core::real_t, Lattice::Q>& f_in,
        core::real_t rho,
        const core::Vector<core::real_t, Lattice::D>& u, [[maybe_unused]] const core::Vector<core::real_t, Lattice::D>& force) const
    {
        constexpr int Q = Lattice::Q;
        constexpr int D = Lattice::D;
        constexpr core::real_t cs_sq = Lattice::cs_sq;

        // Body force velocity shift
        core::Vector<core::real_t, D> u_eq = u;
        for (int d = 0; d < D; ++d)
            u_eq[d] += tau0_ * body_force_[d] / rho;

        // Step 1: Compute f_eq and non-equilibrium stress Π_{αβ}^neq
        std::array<core::real_t, Q> feq;
        core::real_t Pi_xx = 0, Pi_yy = 0, Pi_zz = 0;
        core::real_t Pi_xy = 0, Pi_xz = 0, Pi_yz = 0;

        for (int i = 0; i < Q; ++i) {
            feq[i] = compute_feq<Lattice>(i, rho, u_eq);
            core::real_t f_neq = f_in[i] - feq[i];
            core::real_t cx = static_cast<core::real_t>(Lattice::cx[i]);
            core::real_t cy = static_cast<core::real_t>(Lattice::cy[i]);

            Pi_xx += cx * cx * f_neq;
            Pi_yy += cy * cy * f_neq;
            Pi_xy += cx * cy * f_neq;

            if constexpr (D >= 3) {
                core::real_t cz = static_cast<core::real_t>(Lattice::cz[i]);
                Pi_zz += cz * cz * f_neq;
                Pi_xz += cx * cz * f_neq;
                Pi_yz += cy * cz * f_neq;
            }
        }

        // Step 2: Estimate strain rate from non-equilibrium stress
        // S_{αβ} ≈ -Π_{αβ}^neq / (2 ρ cs² τ₀)
        core::real_t scale = -0.5 / (rho * cs_sq * tau0_);

        core::real_t S_xx = Pi_xx * scale;
        core::real_t S_yy = Pi_yy * scale;
        core::real_t S_zz = Pi_zz * scale;
        core::real_t S_xy = Pi_xy * scale;
        core::real_t S_xz = Pi_xz * scale;
        core::real_t S_yz = Pi_yz * scale;

        // Step 3: Compute eddy viscosity from SGS model
        core::real_t nu_t = sgs_.compute_nu_t(S_xx, S_yy, S_zz, S_xy, S_xz, S_yz);

        // Step 4: Compute effective relaxation frequency
        // τ_eff = τ₀ + 3·ν_t   (since ν = cs²(τ-1/2) and cs²=1/3)
        core::real_t tau_eff = tau0_ + 3.0 * nu_t;

        // Clamp tau_eff to stability limit
        if (tau_eff < 0.5001) tau_eff = 0.5001;

        core::real_t omega_eff = 1.0 / tau_eff;

        // Step 5: BGK relaxation with effective omega
        std::array<core::real_t, Q> f_out;
        for (int i = 0; i < Q; ++i) {
            f_out[i] = f_in[i] - omega_eff * (f_in[i] - feq[i]);
        }

        return f_out;
    }

    // =========================================================================
    // Stability guard reporting
    // =========================================================================

    uint64_t last_error_mask() const override { return err_mask_; }

    // =========================================================================
    // Accessors
    // =========================================================================

    /// Get the base (laminar) relaxation time.
    core::real_t base_tau() const { return tau0_; }

    /// Set the base relaxation time.
    void set_base_tau(core::real_t tau) { tau0_ = tau; }

    /// Access the SGS model.
    SgsModel& sgs_model() { return sgs_; }
    const SgsModel& sgs_model() const { return sgs_; }

private:
    domain::PdfView<Lattice>& pdfs_;
    domain::MacroView& macro_;
    core::real_t tau0_;
    core::Index Nx_, Ny_, Nz_;
    SgsModel sgs_;
    bool per_x_ = false, per_y_ = false, per_z_ = false;
    core::Vector<core::real_t, Lattice::D> body_force_{};
    uint64_t err_mask_ = 0;
};

} // namespace opencal::dynamics::sgs
