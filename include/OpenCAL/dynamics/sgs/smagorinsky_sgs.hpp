#pragma once
// ============================================================================
//  smagorinsky_sgs.hpp — Smagorinsky SGS 模型 (CPU + GPU)
// ============================================================================
//  满足 SgsModel 概念: compute_nu_t(S) → ν_t = (C_s·Δ)² · |S|

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/tensor.hpp>
#include <OpenCAL/dynamics/collision_concepts.hpp>
#include <cmath>

namespace opencal::dynamics {

class SmagorinskySgs {
public:
    OPENCAL_HOST_DEV SmagorinskySgs() : Cs_(0.1), filter_w_(1.0), Cs2_delta2_(0.01) {}
    explicit SmagorinskySgs(core::real_t Cs, core::real_t filter_w = 1.0)
        : Cs_(Cs), filter_w_(filter_w), Cs2_delta2_(Cs * Cs * filter_w * filter_w)
    {}

    static constexpr SgsVariant variant = SgsVariant::Smagorinsky;

    template <int D>
    OPENCAL_HOST_DEV core::real_t compute_nu_t(const core::Tensor2<D, core::real_t>& S) const
    {
        core::real_t S_mag_sq = core::real_t(2) * S.norm_sq();
        return Cs2_delta2_ * std::sqrt(S_mag_sq);
    }

    core::real_t Cs() const { return Cs_; }
    void set_Cs(core::real_t Cs) {
        Cs_ = Cs;
        Cs2_delta2_ = Cs_ * Cs_ * filter_w_ * filter_w_;
    }

private:
    core::real_t Cs_ = 0.1;
    core::real_t filter_w_ = 1.0;
    core::real_t Cs2_delta2_ = 0.01;
};

} // namespace opencal::dynamics
