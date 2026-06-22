#pragma once

#include <OpenCAL/core/interfaces/IDynamics.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/domain/field_view.hpp>
#include <OpenCAL/domain/force_field.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <memory>
#include <OpenCAL/dynamics/macroscopic.hpp>
#include <array>
#include <vector>
#include <cmath>
#include <cstdint>

namespace opencal::dynamics::multiphase {

/**
 * @brief Shan-Chen pseudopotential multiphase LBM dynamics.
 *
 * Wraps a BGK collision operator and adds the interparticle force
 * via the pre_collision_hook (Phase A).  The interaction force is:
 *
 *   F(x,t) = −G · ψ(x,t) · Σ_i w_i · ψ(x + c_i·Δt, t) · c_i
 *
 * Wall wetting is controlled via wall_psi (pseudopotential assigned
 * to solid nodes).  Gravity is applied as a uniform body force added
 * to the total force vector DURING the pre_collision_hook (so it
 * survives the scheduler's ForceView::clear()).
 *
 * @tparam Lattice  Fluid lattice descriptor (D2Q9, D3Q19, D3Q27).
 * @tparam EOS      Equation of state (ShanChenEOS, CarnahanStarlingEOS, etc.).
 */
template <typename Lattice, typename EOS>
class PseudopotentialDynamics : public core::IDynamics {
public:
    PseudopotentialDynamics(domain::PdfView<Lattice>& pdfs,
                     domain::MacroView& macro,
                     const domain::FlagField& flag_field,
                     std::shared_ptr<core::IDynamics> base_dyn,
                     const EOS& eos,
                     core::real_t G)
        : pdfs_(pdfs), macro_(macro), flag_field_(flag_field),
          base_dyn_(std::move(base_dyn)), eos_(eos), G_(G)
    {}

    // =========================================================================
    // Level 1: Core collision (delegated to BGK)
    // =========================================================================

    void collide_and_stream_batch(
        core::span<const core::Index> indices, int current_parity) override
    {
        base_dyn_->collide_and_stream_batch(indices, current_parity);
    }

    void collide_one(core::Index idx, int current_parity) override
    {
        base_dyn_->collide_one(idx, current_parity);
    }

    // =========================================================================
    // Level 2: Pre-collision hook — Shan-Chen force + gravity
    // =========================================================================

    bool needs_pre_collision_hook() const override { return true; }

    /**
     * @brief Compute Shan-Chen interparticle force, wall interaction,
     *        and gravity — write to ForceView.
     *
     * Runs AFTER scheduler's ForceView::clear() in Phase A,
     * so the written force survives to be consumed by Phase B collision.
     */
    void pre_collision_hook(
        core::span<const core::Index> indices, int /*parity*/) override
    {
        if (!force_field_) return;

        constexpr int Q = Lattice::Q;
        constexpr int D = Lattice::D;
        const core::Index N = macro_.num_nodes();

        // Step 0: Compute ψ(ρ) for ALL nodes (fluid + solid)
        // Solid nodes get wall_psi (controlled wetting)
        psi_.resize(N);
        for (core::Index idx = 0; idx < N; ++idx) {
            if (flag_field_.get_flag(idx) == core::NodeFlag::FLUID) {
                psi_[idx] = compute_psi(macro_.rho(idx));
            } else {
                psi_[idx] = wall_psi_;
            }
        }

        // Step 1: Compute interaction force for fluid nodes
        for (core::Index idx : indices) {
            core::real_t psi_x = psi_[idx];
            if (psi_x <= 0.0) continue;

            core::Vector<core::real_t, D> F{};

            for (int i = 0; i < Q; ++i) {
                // Skip rest direction
                bool is_rest = true;
                for (int d = 0; d < D; ++d)
                    if (Lattice::c[i][d] != 0) { is_rest = false; break; }
                if (is_rest) continue;

                auto opt_nb = domain::BlockDomain::neighbor_static<Lattice>(
                    idx, i, pdfs_.nx(), pdfs_.ny(), pdfs_.nz(),
                    pdfs_.per_x(), pdfs_.per_y(), pdfs_.per_z());

                core::real_t psi_nb = 0.0;
                if (opt_nb) {
                    psi_nb = psi_[*opt_nb];
                }

                core::real_t coeff = G_ * psi_x * Lattice::w[i] * psi_nb;
                for (int d = 0; d < D; ++d)
                    F[d] -= coeff * static_cast<core::real_t>(Lattice::c[i][d]);
            }

            // Step 2: Add gravity (uniform body force, applied HERE so
            // it survives the scheduler's ForceView::clear())
            if (gravity_dir_ < D) F[gravity_dir_] += gravity_;

            // Step 3: Force clipping for Guo-scheme stability.
            // Guo requires |F| * tau / rho < c_s.  Clip to safe margin.
            core::real_t F_sq = 0;
            for (int d = 0; d < D; ++d) F_sq += F[d] * F[d];
            core::real_t F_mag = std::sqrt(F_sq);
            core::real_t rho_x = macro_.rho(idx);
            if (rho_x < core::real_t(1e-6)) rho_x = core::real_t(1e-6);
            core::real_t F_max = core::real_t(0.15) * rho_x;
            if (F_mag > F_max) {
                core::real_t scale = F_max / F_mag;
                for (int d = 0; d < D; ++d) F[d] *= scale;
            }

            core::Vector<core::real_t, 3> F3;
            F3[0] = static_cast<core::real_t>(F[0]);
            F3[1] = static_cast<core::real_t>(F[1]);
            F3[2] = (D >= 3) ? static_cast<core::real_t>(F[2]) : core::real_t{0};
            force_field_->set_force(idx, F3);
        }
    }

    // =========================================================================
    // Stability
    // =========================================================================

    uint64_t last_error_mask() const override { return base_dyn_->last_error_mask(); }

    // =========================================================================
    // Configuration
    // =========================================================================

    void set_force_field(const domain::ForceView* ff) override { force_field_ = const_cast<domain::ForceView*>(ff); }
    void set_G(core::real_t G) { G_ = G; }
    core::real_t G() const { return G_; }

    /// Set wall pseudopotential (controls contact angle).
    /// ψ_wall = ψ(ρ_liquid) → hydrophilic (0°)
    /// ψ_wall = ψ(ρ_vapor)  → hydrophobic (180°)
    /// ψ_wall = 0.5*(ψ_l + ψ_v) → neutral (~90°)
    void set_wall_psi(core::real_t wp) { wall_psi_ = wp; }
    core::real_t wall_psi() const { return wall_psi_; }

    /// Set gravity body force (applied in pre_collision_hook).
    /// Positive = upward in the gravity_dir.
    void set_gravity(core::real_t g, int dir = 1) {
        gravity_ = g;
        gravity_dir_ = dir;
    }
    core::real_t gravity() const { return gravity_; }

    EOS& eos() { return eos_; }
    const EOS& eos() const { return eos_; }
    std::shared_ptr<core::IDynamics> base_dyn() { return base_dyn_; }

private:
    core::real_t compute_psi(core::real_t rho) const {
        if constexpr (requires { eos_.psi(rho, G_); }) {
            return eos_.psi(rho, G_);
        } else {
            return eos_.psi(rho);
        }
    }

    domain::PdfView<Lattice>& pdfs_;
    domain::MacroView& macro_;
    const domain::FlagField& flag_field_;
    std::shared_ptr<core::IDynamics> base_dyn_;
    EOS eos_;
    core::real_t G_;

    domain::ForceView* force_field_ = nullptr;
    core::real_t wall_psi_ = 0.0;       ///< pseudopotential at solid walls
    core::real_t gravity_ = 0.0;         ///< uniform body force magnitude
    int gravity_dir_ = 1;                ///< 0=x, 1=y (default: downward)

    mutable std::vector<core::real_t> psi_;
};

} // namespace opencal::dynamics::multiphase
