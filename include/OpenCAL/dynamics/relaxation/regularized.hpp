#pragma once

#include <OpenCAL/core/interfaces/IDynamics.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <OpenCAL/dynamics/macroscopic.hpp>
#include <OpenCAL/dynamics/relaxation/relaxation_kernel.hpp>
#include <OpenCAL/domain/field.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/safety_guards.hpp>
#include <array>
#include <span>
#include <cstdint>
#include <OpenCAL/core/component_factory.hpp>

namespace opencal::dynamics::relaxation {

/**
 * @brief Regularized LBM collision operator (Latt & Chopard 2006).
 *
 * Projects the non-equilibrium distribution onto the strain-rate tensor
 * via Hermite expansion, removing "ghost" non-hydrodynamic modes that
 * cause numerical instability at high Re.
 *
 *   f_i^neq ≈ (w_i / (2·cs⁴)) · Q_{i,αβ} · Π_{αβ}^neq
 *
 * where Q_{i,αβ} = c_{iα}·c_{iβ} - cs²·δ_{αβ} is the traceless
 * Hermite tensor, and Π_{αβ}^neq is the non-equilibrium stress.
 *
 *   f_out[i] = f_i^eq + (1 - ω) · f_i^neq
 *
 * Advantages over BGK:
 *   - Suppresses Galilean-invariance-breaking ghost modes
 *   - Significantly more stable at Re > 1000
 *   - Same computational cost as BGK + stress reconstruction
 *
 * @tparam Lattice  Lattice descriptor (D2Q9, D3Q19, D3Q27).
 */
template <typename Lattice>
class RegularizedDynamics : public core::IDynamics {
public:
    /**
     * @param pdfs, macro  Fields.
     * @param omega        Relaxation frequency (1 / τ).
     * @param Nx,Ny,Nz     Grid dimensions.
     */
    RegularizedDynamics(domain::PdfView<Lattice>& pdfs,
                        domain::MacroView& macro,
                        core::real_t omega,
                        core::Index Nx, core::Index Ny, core::Index Nz = 1,
                        bool per_x = false, bool per_y = false, bool per_z = false,
                        core::Vector<core::real_t, Lattice::D> body_force = {})
        : pdfs_(pdfs), macro_(macro), omega_(omega),
          Nx_(Nx), Ny_(Ny), Nz_(Nz),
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
            gather_then_collapse<Lattice>(
                pdfs_, macro_, idx, current_parity,
                Nx_, Ny_, Nz_, *this, err_mask_,
                core::Vector<core::real_t, Lattice::D>{},
                per_x_, per_y_, per_z_);
        }
    }

    // =========================================================================
    // Collapse-phase contract: f_in, rho, u → f_out (Regularized)
    // =========================================================================

    /**
     * @brief Regularized relaxation.
     *
     * 1. Compute f_i^eq from rho, u.
     * 2. Compute non-equilibrium stress Π_{αβ}^neq = Σ_i c_{iα}c_{iβ} (f_i - f_i^eq).
     * 3. Reconstruct f_i^neq via Hermite projection.
     * 4. Relax: f_out = f_eq + (1 - ω) · f_neq.
     */
    std::array<core::real_t, Lattice::Q> relax(
        const std::array<core::real_t, Lattice::Q>& f_in,
        core::real_t rho,
        const core::Vector<core::real_t, Lattice::D>& u, [[maybe_unused]] const core::Vector<core::real_t, Lattice::D>& force) const
    {
        constexpr int Q = Lattice::Q;
        constexpr int D = Lattice::D;
        constexpr core::real_t cs_sq = Lattice::cs_sq;
        constexpr core::real_t inv_cs4 = 1.0 / (cs_sq * cs_sq);
        constexpr core::real_t half_w_inv_cs4 = 0.5 * inv_cs4;

        // Body force velocity shift for equilibrium
        core::Vector<core::real_t, D> u_eq = u;
        core::real_t tau = 1.0 / omega_;
        for (int d = 0; d < D; ++d)
            u_eq[d] += tau * body_force_[d] / rho;

        // Step 1: Compute f_i^eq and f_i^neq = f_i - f_i^eq
        std::array<core::real_t, Q> feq;
        for (int i = 0; i < Q; ++i) {
            feq[i] = compute_feq<Lattice>(i, rho, u_eq);
        }

        // Step 2: Compute non-equilibrium stress tensor Π_{αβ}^neq
        core::real_t Pi_xx = 0, Pi_yy = 0, Pi_zz = 0;
        core::real_t Pi_xy = 0, Pi_xz = 0, Pi_yz = 0;

        for (int i = 0; i < Q; ++i) {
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

        // Step 3: Reconstruct f_i^neq via Hermite projection and relax
        std::array<core::real_t, Q> f_out;
        core::real_t one_minus_omega = 1.0 - omega_;

        for (int i = 0; i < Q; ++i) {
            core::real_t cx = static_cast<core::real_t>(Lattice::cx[i]);
            core::real_t cy = static_cast<core::real_t>(Lattice::cy[i]);

            // Traceless Hermite tensor: Q_{i,αβ} = c_{iα}·c_{iβ} - cs²·δ_{αβ}
            core::real_t Q_xx = cx * cx - cs_sq;
            core::real_t Q_yy = cy * cy - cs_sq;
            core::real_t Q_xy = cx * cy;

            core::real_t f_neq;
            if constexpr (D == 2) {
                // In 2D: Π_neq trace constraint gives Q_zz contribution
                // Use full contraction over available dimensions
                f_neq = Lattice::w[i] * half_w_inv_cs4 *
                    (Q_xx * Pi_xx + Q_yy * Pi_yy + 2.0 * Q_xy * Pi_xy);
            } else {
                core::real_t cz = static_cast<core::real_t>(Lattice::cz[i]);
                core::real_t Q_zz = cz * cz - cs_sq;
                core::real_t Q_xz = cx * cz;
                core::real_t Q_yz = cy * cz;
                f_neq = Lattice::w[i] * half_w_inv_cs4 *
                    (Q_xx * Pi_xx + Q_yy * Pi_yy + Q_zz * Pi_zz
                     + 2.0 * (Q_xy * Pi_xy + Q_xz * Pi_xz + Q_yz * Pi_yz));
            }

            f_out[i] = feq[i] + one_minus_omega * f_neq;
        }

        return f_out;
    }

    // =========================================================================
    // Stability guard reporting
    // =========================================================================

    uint64_t last_error_mask() const override { return err_mask_; }

    // 自注册
    inline static const bool _registered = [] {
        return core::ComponentFactory<core::IDynamics,
            domain::PdfView<Lattice>&, domain::MacroView&,
            core::real_t,
            core::Index, core::Index, core::Index
        >::instance().regist("Regularized", [](auto& p, auto& m, auto omega, auto Nx, auto Ny, auto Nz) {
            return std::make_unique<RegularizedDynamics>(p, m, omega, Nx, Ny, Nz);
        });
    }();

private:
    domain::PdfView<Lattice>& pdfs_;
    domain::MacroView& macro_;
    core::real_t omega_;
    core::Index Nx_, Ny_, Nz_;
    bool per_x_ = false, per_y_ = false, per_z_ = false;
    core::Vector<core::real_t, Lattice::D> body_force_{};
    uint64_t err_mask_ = 0;
};

} // namespace opencal::dynamics::relaxation
