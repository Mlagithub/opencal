#pragma once

#include <OpenCAL/core/interfaces/IDynamics.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <OpenCAL/dynamics/macroscopic.hpp>
#include <OpenCAL/dynamics/relaxation/relaxation_kernel.hpp>
#include <OpenCAL/domain/field_view.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/math/tensor.hpp>
#include <OpenCAL/core/safety_guards.hpp>
#ifdef OPENCAL_ENABLE_CUDA
#include <OpenCAL/backend/gpu_dynamics.hpp>
#endif
#include <array>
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
class RegularizedDynamics : public core::IDynamics
#ifdef OPENCAL_ENABLE_CUDA
                           , public backend::IDeviceSyncable
#endif
{
public:
    /**
     * @param pdfs, macro  Fields.
     * @param omega        Relaxation frequency (1 / τ).
     */
    RegularizedDynamics(domain::PdfView<Lattice>& pdfs,
                        domain::MacroView& macro,
                        core::real_t omega,
                        core::Vector<core::real_t, Lattice::D> body_force = {})
        : pdfs_(pdfs), macro_(macro), omega_(omega),
          body_force_(body_force)
    {}

    // =========================================================================
    // Level 1: Core fused collide-and-stream
    // =========================================================================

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
        core::real_t tau = 1.0 / omega_;
        core::Vector<core::real_t, D> u_eq = u + tau * body_force_ / rho;

        // Step 1: Compute f_i^eq and f_i^neq = f_i - f_i^eq
        std::array<core::real_t, Q> feq;
        for (int i = 0; i < Q; ++i) {
            feq[i] = compute_feq<Lattice>(i, rho, u_eq);
        }

        // Step 2: Compute non-equilibrium stress tensor Π_{αβ}^neq
        core::Tensor2<D, core::real_t> Pi;

        for (int i = 0; i < Q; ++i) {
            core::real_t f_neq = f_in[i] - feq[i];
            for (int a = 0; a < D; ++a) {
                core::real_t ca = static_cast<core::real_t>(Lattice::c[i][a]);
                for (int b = 0; b < D; ++b) {
                    Pi(a, b) += ca * static_cast<core::real_t>(Lattice::c[i][b]) * f_neq;
                }
            }
        }
        // Step 3: Reconstruct f_i^neq via Hermite projection and relax
        std::array<core::real_t, Q> f_out;
        core::real_t one_minus_omega = 1.0 - omega_;

        for (int i = 0; i < Q; ++i) {
            // D-parameterized Hermite reconstruction:
            // f_neq = w_i / (2·cs⁴) · Σ_{α,β} (c_{iα}c_{iβ} - cs²·δ_{αβ}) · Π_{αβ}^neq
            core::real_t sum = 0;
            for (int a = 0; a < D; ++a) {
                core::real_t ca = static_cast<core::real_t>(Lattice::c[i][a]);
                for (int b = 0; b < D; ++b) {
                    core::real_t cb = static_cast<core::real_t>(Lattice::c[i][b]);
                    core::real_t Q_ab = ca * cb;
                    if (a == b) Q_ab -= cs_sq;
                    sum += Q_ab * Pi(a, b);
                }
            }
            core::real_t f_neq = Lattice::w[i] * half_w_inv_cs4 * sum;

            f_out[i] = feq[i] + one_minus_omega * f_neq;
        }

        return f_out;
    }

    // =========================================================================
    // Stability guard reporting
    // =========================================================================

    uint64_t last_error_mask() const override { return err_mask_; }

    // =========================================================================
    // Configuration Injection
    // =========================================================================

    void set_body_force(const core::Vector<core::real_t, 3>& F) override {
        for (int d = 0; d < Lattice::D; ++d) body_force_[d] = F[d];
        params_dirty_ = true;
    }

#ifdef OPENCAL_ENABLE_CUDA
    bool device_params_dirty() const override { return params_dirty_; }
    void clear_device_params_dirty() override { params_dirty_ = false; }
#endif

private:
    domain::PdfView<Lattice>& pdfs_;
    domain::MacroView& macro_;
    core::real_t omega_;
    core::Vector<core::real_t, Lattice::D> body_force_{};
    uint64_t err_mask_ = 0;
    mutable bool params_dirty_ = false;
};

// ── Self-registration ────────────────────────────────────────────────
// NOLINTBEGIN(cert-err58-cpp)
OPENCAL_REGISTER(core::IDynamics, RegularizedDynamics, core::lattice::D2Q5,
                 (domain::PdfView<core::lattice::D2Q5>&, domain::MacroView&, core::real_t),
                 "Regularized", reg_d2q5);
OPENCAL_REGISTER(core::IDynamics, RegularizedDynamics, core::lattice::D2Q9,
                 (domain::PdfView<core::lattice::D2Q9>&, domain::MacroView&, core::real_t),
                 "Regularized", reg_d2q9);
OPENCAL_REGISTER(core::IDynamics, RegularizedDynamics, core::lattice::D3Q7,
                 (domain::PdfView<core::lattice::D3Q7>&, domain::MacroView&, core::real_t),
                 "Regularized", reg_d3q7);
OPENCAL_REGISTER(core::IDynamics, RegularizedDynamics, core::lattice::D3Q19,
                 (domain::PdfView<core::lattice::D3Q19>&, domain::MacroView&, core::real_t),
                 "Regularized", reg_d3q19);
OPENCAL_REGISTER(core::IDynamics, RegularizedDynamics, core::lattice::D3Q27,
                 (domain::PdfView<core::lattice::D3Q27>&, domain::MacroView&, core::real_t),
                 "Regularized", reg_d3q27);
// NOLINTEND(cert-err58-cpp)

} // namespace opencal::dynamics::relaxation
