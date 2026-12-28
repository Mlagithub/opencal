#pragma once
// ============================================================================
//  wale_sgs.hpp — WALE SGS 模型 (CPU + GPU)
// ============================================================================
//  Nicoud & Ducros (1999):
//    ν_t = (C_w·Δ)² · (S^d:S^d)^{3/2} / [(S:S)^{5/2} + (S^d:S^d)^{5/4}]
//
//  满足 SgsModel 概念: compute_nu_t(S) → ν_t
//  其中 S 为对称应变率张量，速度梯度 g_αβ ≈ -2·S_αβ (不可压近似)
// ============================================================================

#include <OpenCAL/core/lattice/lattice_macros.hpp>
#include <OpenCAL/core/math/tensor.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/dynamics/collision_concepts.hpp>
#include <OpenCAL/dynamics/sgs/sgs_constants.hpp>

#include <cmath>

namespace opencal::dynamics
{

    class WaleSgs
    {
      public:
        OPENCAL_HOST_DEV WaleSgs()
            : Cw_(kDefaultWaleCw), filter_w_(1.0), Cw2_delta2_(kDefaultWaleCw * kDefaultWaleCw)
        {
        }
        explicit OPENCAL_HOST_DEV WaleSgs(core::real_t Cw, core::real_t filter_w = 1.0)
            : Cw_(Cw), filter_w_(filter_w), Cw2_delta2_(Cw * Cw * filter_w * filter_w)
        {
        }

        static constexpr SgsVariant variant = SgsVariant::Wale;

        template <int D>
        OPENCAL_HOST_DEV core::real_t compute_nu_t(const core::Tensor2<D, core::real_t> &S) const
        {
            // 速度梯度: g_αβ ≈ -2·S_αβ (不可压近似)
            auto g = S * core::real_t(-2);

            // g² = g · g
            auto g2 = g.matmul(g);

            // S^d = g².sym() - (1/3) tr(g²) I
            auto Sd = g2.sym();
            core::real_t tr_over_3 = g2.trace() / core::real_t(3);
            for (int i = 0; i < D; ++i)
                Sd(i, i) -= tr_over_3;

            core::real_t Sd_Sd = Sd.norm_sq();

            // S_sym = g.sym()
            auto S_sym = g.sym();
            core::real_t S_S = S_sym.norm_sq();

            // WALE formula.  The fractional powers are written with multiply/sqrt
            // combinations because std::pow has no device-callable form: with
            // r = sqrt(Sd_Sd), Sd_Sd^(3/2) = Sd_Sd * r and Sd_Sd^(5/4) = Sd_Sd * sqrt(r).
            const core::real_t r = sgs_sqrt(Sd_Sd);
            const core::real_t num = Cw2_delta2_ * Sd_Sd * r;
            const core::real_t den = S_S * S_S * sgs_sqrt(S_S) + Sd_Sd * sgs_sqrt(r);

            if (den < core::real_t(1e-30))
                return core::real_t(0);
            return num / den;
        }

        core::real_t Cw() const
        {
            return Cw_;
        }
        core::real_t coefficient() const
        {
            return Cw_;
        }
        void set_Cw(core::real_t Cw)
        {
            Cw_ = Cw;
            Cw2_delta2_ = Cw_ * Cw_ * filter_w_ * filter_w_;
        }

      private:
        core::real_t Cw_ = kDefaultWaleCw;
        core::real_t filter_w_ = 1.0;
        core::real_t Cw2_delta2_ = kDefaultWaleCw * kDefaultWaleCw;
    };

} // namespace opencal::dynamics
