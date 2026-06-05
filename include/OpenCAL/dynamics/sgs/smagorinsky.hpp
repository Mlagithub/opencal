#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <cmath>

namespace opencal::lbm::dynamics::sgs {

/**
 * @brief Smagorinsky subgrid-scale (SGS) turbulence model.
 *
 * The simplest and most widely-used eddy viscosity model:
 *
 *   ν_t = (C_s · Δ)² · |S̄|
 *
 * where:
 *   - C_s is the Smagorinsky constant (default 0.1)
 *   - Δ is the filter width (typically grid spacing = 1 in LB units)
 *   - |S̄| = √(2 S_{αβ} S_{αβ}) is the resolved strain rate magnitude
 *
 * Reference: Smagorinsky (1963), "General circulation experiments with
 * the primitive equations", Monthly Weather Review 91(3), 99–164.
 *
 * The strain rate tensor is obtained from the non-equilibrium stress:
 *   S_{αβ} ≈ -Π_{αβ}^neq / (2 ρ cs² τ)
 */
class SmagorinskySgs {
public:
    /**
     * @param Cs        Smagorinsky constant (typical range: 0.1–0.2).
     * @param filter_w  Filter width in lattice units (default 1.0).
     */
    explicit SmagorinskySgs(core::real_t Cs = 0.1, core::real_t filter_w = 1.0)
        : Cs_(Cs), filter_w_(filter_w), Cs2_delta2_(Cs * Cs * filter_w * filter_w)
    {}

    /**
     * @brief Compute eddy viscosity from the strain rate tensor.
     *
     * @param S_xx, S_yy, ...  Resolved strain rate tensor components.
     * @return Eddy viscosity ν_t in lattice units.
     */
    /// Unified SGS interface: 6 strain-rate components (diagonals then off-diagonals).
    core::real_t compute_nu_t(
        core::real_t S_xx, core::real_t S_yy, core::real_t S_zz,
        core::real_t S_xy, core::real_t S_xz, core::real_t S_yz) const
    {
        // |S| = √(2 S_{αβ} S_{αβ})
        core::real_t S_mag_sq = 2.0 * (
            S_xx * S_xx + S_yy * S_yy + S_zz * S_zz
            + 2.0 * (S_xy * S_xy + S_xz * S_xz + S_yz * S_yz)
        );
        core::real_t S_mag = std::sqrt(S_mag_sq);

        return Cs2_delta2_ * S_mag;
    }

    /// Set the Smagorinsky constant.
    void set_Cs(core::real_t Cs) {
        Cs_ = Cs;
        Cs2_delta2_ = Cs_ * Cs_ * filter_w_ * filter_w_;
    }

    /// Smagorinsky constant.
    core::real_t Cs() const { return Cs_; }

    /// Filter width.
    core::real_t filter_width() const { return filter_w_; }

private:
    core::real_t Cs_;
    core::real_t filter_w_;
    core::real_t Cs2_delta2_;  // precomputed (C_s · Δ)²
};

} // namespace opencal::lbm::dynamics::sgs
