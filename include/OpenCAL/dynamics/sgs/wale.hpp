#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/math/tensor.hpp>
#include <cmath>

namespace opencal::dynamics::sgs {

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
    /// Unified SGS interface: symmetric strain-rate tensor.
    template <int D>
    core::real_t compute_nu_t(const core::Tensor2<D, core::real_t>& S) const
    {
        // Build velocity gradient tensor: g_αβ ≈ −2·S_αβ (incompressible)
        auto g = S * (-2.0);

        // g² = g · g (matrix multiplication)
        auto g2 = g.matmul(g);

        // S^d = g².sym() − (1/3) tr(g²) I
        auto Sd = g2.sym();
        core::real_t tr_over_3 = g2.trace() / 3.0;
        for (int i = 0; i < D; ++i) Sd(i, i) -= tr_over_3;

        // S^d : S^d
        core::real_t Sd_Sd = Sd.norm_sq();

        // S : S (norm squared of symmetric part of velocity gradient)
        auto S_sym = g.sym();
        core::real_t S_S = S_sym.norm_sq();

        // ν_t = (C_w Δ)² · (S^d : S^d)^{3/2} / [(S : S)^{5/2} + (S^d : S^d)^{5/4}]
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
    /// 2D convenience: convert velocity gradient to strain rate, then call unified API.
    core::real_t compute_nu_t_2d(
        core::real_t g_xx, core::real_t g_xy,
        core::real_t g_yx, core::real_t g_yy) const
    {
        core::real_t S_xx = -0.5*g_xx, S_yy = -0.5*g_yy;
        core::real_t S_xy = -0.25*(g_xy+g_yx);
        core::Tensor2<2, core::real_t> S{};
        S(0, 0) = S_xx; S(0, 1) = S_xy;
        S(1, 0) = S_xy; S(1, 1) = S_yy;
        return compute_nu_t<2>(S);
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

} // namespace opencal::dynamics::sgs
