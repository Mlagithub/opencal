#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <cmath>

namespace opencal::lbm::dynamics::sgs {

/**
 * @brief Wall-Adapting Local Eddy-viscosity (WALE) SGS model.
 *
 * An improvement over Smagorinsky that:
 *   - Automatically yields ν_t ∝ y³ near walls (correct asymptotic behavior)
 *   - Produces zero eddy viscosity in pure shear (no spurious dissipation)
 *   - Does not require explicit wall-distance computation or dynamic procedure
 *
 *   ν_t = (C_w · Δ)² · (S^d_{ij} S^d_{ij})^{3/2}
 *         / [ (S_{ij} S_{ij})^{5/2} + (S^d_{ij} S^d_{ij})^{5/4} ]
 *
 * where S^d_{ij} is the traceless symmetric part of the square of the
 * velocity gradient tensor:
 *   S^d_{ij} = (1/2)(ḡ_{ij}² + ḡ_{ji}²) - (1/3)δ_{ij} ḡ_{kk}²
 *   ḡ_{ij} = ∂u_i/∂x_j
 *
 * Reference: Nicoud & Ducros (1999), "Subgrid-scale stress modelling
 * based on the square of the velocity gradient tensor",
 * Flow, Turbulence and Combustion 62(3), 183–200.
 */
class WaleSgs {
public:
    /**
     * @param Cw        WALE constant (typical range: 0.3–0.5).
     * @param filter_w  Filter width in lattice units (default 1.0).
     */
    explicit WaleSgs(core::real_t Cw = 0.5, core::real_t filter_w = 1.0)
        : Cw_(Cw), filter_w_(filter_w), Cw2_delta2_(Cw * Cw * filter_w * filter_w)
    {}

    /**
     * @brief Compute eddy viscosity from the velocity gradient tensor.
     *
     * In LBM, the velocity gradient can be approximated from the
     * non-equilibrium stress: ḡ_{αβ} = ∂u_α/∂x_β ≈ -Π_{αβ}^neq / (ρ cs² τ)
     *
     * @param g_xx, g_xy, ...  Velocity gradient tensor components ḡ_{αβ}.
     * @return Eddy viscosity ν_t in lattice units.
     */
    core::real_t compute_nu_t(
        core::real_t g_xx, core::real_t g_xy, core::real_t g_xz,
        core::real_t g_yx, core::real_t g_yy, core::real_t g_yz,
        core::real_t g_zx, core::real_t g_zy, core::real_t g_zz) const
    {
        // Compute S^d_{ij} = (1/2)(g²_{ij} + g²_{ji}) - (1/3)δ_{ij} g²_{kk}
        // where g²_{ij} = Σ_k g_{ik} g_{kj}

        // g²_{ij} = Σ_k g_{ik} g_{kj}
        core::real_t g2_xx = g_xx*g_xx + g_xy*g_yx + g_xz*g_zx;
        core::real_t g2_xy = g_xx*g_xy + g_xy*g_yy + g_xz*g_zy;
        core::real_t g2_xz = g_xx*g_xz + g_xy*g_yz + g_xz*g_zz;
        core::real_t g2_yx = g_yx*g_xx + g_yy*g_yx + g_yz*g_zx;
        core::real_t g2_yy = g_yx*g_xy + g_yy*g_yy + g_yz*g_zy;
        core::real_t g2_yz = g_yx*g_xz + g_yy*g_yz + g_yz*g_zz;
        core::real_t g2_zx = g_zx*g_xx + g_zy*g_yx + g_zz*g_zx;
        core::real_t g2_zy = g_zx*g_xy + g_zy*g_yy + g_zz*g_zy;
        core::real_t g2_zz = g_zx*g_xz + g_zy*g_yz + g_zz*g_zz;

        // S^d_{ij} = (1/2)(g²_{ij} + g²_{ji}) - (1/3)δ_{ij} g²_{kk}
        core::real_t g2_trace = g2_xx + g2_yy + g2_zz;
        core::real_t trace_over_3 = g2_trace / 3.0;

        core::real_t Sd_xx = 0.5 * (g2_xx + g2_xx) - trace_over_3;
        core::real_t Sd_yy = 0.5 * (g2_yy + g2_yy) - trace_over_3;
        core::real_t Sd_zz = 0.5 * (g2_zz + g2_zz) - trace_over_3;
        core::real_t Sd_xy = 0.5 * (g2_xy + g2_yx);
        core::real_t Sd_xz = 0.5 * (g2_xz + g2_zx);
        core::real_t Sd_yz = 0.5 * (g2_yz + g2_zy);

        // S^d_{ij} S^d_{ij}
        core::real_t Sd_Sd = Sd_xx*Sd_xx + Sd_yy*Sd_yy + Sd_zz*Sd_zz
                            + 2.0*(Sd_xy*Sd_xy + Sd_xz*Sd_xz + Sd_yz*Sd_yz);

        // S_{ij} S_{ij} from the symmetric part of g
        core::real_t S_xx = g_xx;
        core::real_t S_yy = g_yy;
        core::real_t S_zz = g_zz;
        core::real_t S_xy = 0.5 * (g_xy + g_yx);
        core::real_t S_xz = 0.5 * (g_xz + g_zx);
        core::real_t S_yz = 0.5 * (g_yz + g_zy);

        core::real_t S_S = S_xx*S_xx + S_yy*S_yy + S_zz*S_zz
                          + 2.0*(S_xy*S_xy + S_xz*S_xz + S_yz*S_yz);

        // ν_t = (C_w Δ)² · (S^d_{ij} S^d_{ij})^{3/2}
        //       / [(S_{ij} S_{ij})^{5/2} + (S^d_{ij} S^d_{ij})^{5/4}]
        core::real_t num = Cw2_delta2_ * std::pow(Sd_Sd, 1.5);
        core::real_t den = std::pow(S_S, 2.5) + std::pow(Sd_Sd, 1.25);

        // Guard against division by zero
        if (den < 1e-30) return 0.0;

        return num / den;
    }

    /**
     * @brief Simplified 2D interface.
     *
     * For 2D simulations, the z-components are zero.
     */
    core::real_t compute_nu_t_2d(
        core::real_t g_xx, core::real_t g_xy,
        core::real_t g_yx, core::real_t g_yy) const
    {
        return compute_nu_t(g_xx, g_xy, 0.0, g_yx, g_yy, 0.0, 0.0, 0.0, 0.0);
    }

    void set_Cw(core::real_t Cw) {
        Cw_ = Cw;
        Cw2_delta2_ = Cw_ * Cw_ * filter_w_ * filter_w_;
    }

    core::real_t Cw() const { return Cw_; }

private:
    core::real_t Cw_;
    core::real_t filter_w_;
    core::real_t Cw2_delta2_;  // precomputed (C_w · Δ)²
};

} // namespace opencal::lbm::dynamics::sgs
