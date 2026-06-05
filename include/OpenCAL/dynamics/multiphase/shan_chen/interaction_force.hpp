#pragma once

#include <OpenCAL/core/interfaces/IDynamics.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/domain/field.hpp>
#include <OpenCAL/domain/force_field.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/neighbor_index.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/dynamics/relaxation/bgk.hpp>
#include <OpenCAL/dynamics/macroscopic.hpp>
#include <array>
#include <span>
#include <vector>
#include <cmath>
#include <cstdint>

namespace opencal::lbm::dynamics::multiphase {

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
 * survives the scheduler's ForceField::clear()).
 *
 * @tparam Lattice  Fluid lattice descriptor (D2Q9, D3Q19, D3Q27).
 * @tparam EOS      Equation of state (ShanChenEOS, CarnahanStarlingEOS, etc.).
 */
template <typename Lattice, typename EOS>
class ShanChenDynamics : public core::IDynamics {
public:
    ShanChenDynamics(domain::PdfField<Lattice>& pdfs,
                     domain::MacroField& macro,
                     const domain::FlagField& flag_field,
                     core::Index Nx, core::Index Ny, core::Index Nz,
                     dynamics::relaxation::BgkDynamics<Lattice>& bgk_dyn,
                     const EOS& eos,
                     core::real_t G)
        : pdfs_(pdfs), macro_(macro), flag_field_(flag_field),
          Nx_(Nx), Ny_(Ny), Nz_(Nz),
          bgk_(bgk_dyn), eos_(eos), G_(G)
    {}

    // =========================================================================
    // Level 1: Core collision (delegated to BGK)
    // =========================================================================

    void collide_and_stream_batch(
        std::span<const core::Index> indices, int current_parity) override
    {
        bgk_.collide_and_stream_batch(indices, current_parity);
    }

    std::array<core::real_t, Lattice::Q> relax(
        const std::array<core::real_t, Lattice::Q>& f_in,
        core::real_t rho,
        const core::Vector<core::real_t, Lattice::D>& u) const
    {
        return bgk_.relax(f_in, rho, u);
    }

    // =========================================================================
    // Level 2: Pre-collision hook — Shan-Chen force + gravity
    // =========================================================================

    bool needs_pre_collision_hook() const override { return true; }

    /**
     * @brief Compute Shan-Chen interparticle force, wall interaction,
     *        and gravity — write to ForceField.
     *
     * Runs AFTER scheduler's ForceField::clear() in Phase A,
     * so the written force survives to be consumed by Phase B collision.
     */
    void pre_collision_hook(
        std::span<const core::Index> indices, int /*parity*/) override
    {
        if (!force_field_ || !force_field_->active()) return;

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
                int cx = Lattice::cx[i];
                int cy = Lattice::cy[i];
                int cz = 0;
                if constexpr (D >= 3) { cz = Lattice::cz[i]; }
                if (cx == 0 && cy == 0 && cz == 0) continue;

                auto opt_nb = domain::neighbor_index<Lattice>(
                    idx, i, Nx_, Ny_, Nz_);

                core::real_t psi_nb = 0.0;
                if (opt_nb) {
                    psi_nb = psi_[*opt_nb];
                }

                core::real_t w = Lattice::w[i];
                F[0] -= G_ * psi_x * w * psi_nb * static_cast<core::real_t>(cx);
                F[1] -= G_ * psi_x * w * psi_nb * static_cast<core::real_t>(cy);
                if constexpr (D >= 3) {
                    F[2] -= G_ * psi_x * w * psi_nb * static_cast<core::real_t>(cz);
                }
            }

            // Step 2: Add gravity (uniform body force, applied HERE so
            // it survives the scheduler's ForceField::clear())
            if (gravity_dir_ == 0)      F[0] += gravity_;
            else if (gravity_dir_ == 1) F[1] += gravity_;
            else if constexpr (D >= 3)  F[2] += gravity_;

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

    uint64_t last_error_mask() const override { return bgk_.last_error_mask(); }

    // =========================================================================
    // Configuration
    // =========================================================================

    void set_force_field(domain::ForceField* ff) { force_field_ = ff; }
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
    dynamics::relaxation::BgkDynamics<Lattice>& bgk() { return bgk_; }

private:
    core::real_t compute_psi(core::real_t rho) const {
        if constexpr (requires { eos_.psi(rho, G_); }) {
            return eos_.psi(rho, G_);
        } else {
            return eos_.psi(rho);
        }
    }

    domain::PdfField<Lattice>& pdfs_;
    domain::MacroField& macro_;
    const domain::FlagField& flag_field_;
    core::Index Nx_, Ny_, Nz_;
    dynamics::relaxation::BgkDynamics<Lattice>& bgk_;
    EOS eos_;
    core::real_t G_;

    domain::ForceField* force_field_ = nullptr;
    core::real_t wall_psi_ = 0.0;       ///< pseudopotential at solid walls
    core::real_t gravity_ = 0.0;         ///< uniform body force magnitude
    int gravity_dir_ = 1;                ///< 0=x, 1=y (default: downward)

    mutable std::vector<core::real_t> psi_;
};

} // namespace opencal::lbm::dynamics::multiphase
