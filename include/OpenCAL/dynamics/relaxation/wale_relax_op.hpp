#pragma once
// ============================================================================
//  wale_relax_op.hpp — Shared WALE SGS relaxation (CPU + GPU)
// ============================================================================
//  Phase 2: Computes eddy viscosity from velocity gradient tensor invariants,
//  then applies BGK relaxation with omega_eff = 1 / (tau_0 + 3 * nu_t).
//
//  Reuses the generic launch_generic_collision_kernel — no separate WALE kernel.

#include <OpenCAL/core/lattice/lattice_macros.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/tensor.hpp>
#include <OpenCAL/backend/gpu_dynamics.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>

namespace opencal::dynamics::relaxation {

template <typename Lattice>
struct WaleRelaxOp {
    OPENCAL_HOST_DEV void operator()(
        const core::real_t f_in[],
        core::real_t rho,
        const core::real_t u[],       // already Guo-shifted by kernel
        const void* d_params,
        core::real_t f_out[]) const
    {
        const auto* p = static_cast<const backend::DeviceWaleParams*>(d_params);
        constexpr int Q = Lattice::Q;
        constexpr int D = Lattice::D;
        constexpr core::real_t cs_sq = Lattice::cs_sq;

        core::real_t Cw        = p->Cw;
        core::real_t base_tau  = p->base_tau;

        // ── Equilibrium ──
        core::real_t feq[Q];
        #pragma unroll
        for (int i = 0; i < Q; ++i)
            feq[i] = opencal::dynamics::compute_feq<Lattice>(i, rho, u);

        // ── Non-equilibrium stress Π_{αβ} ──
        core::real_t Pi[3][3] = {};
        #pragma unroll
        for (int i = 0; i < Q; ++i) {
            core::real_t f_neq = f_in[i] - feq[i];
            #pragma unroll
            for (int a = 0; a < D; ++a) {
                core::real_t ca = static_cast<core::real_t>(Lattice::c_at(i, a));
                #pragma unroll
                for (int b = 0; b < D; ++b) {
                    Pi[a][b] += ca * static_cast<core::real_t>(Lattice::c_at(i, b)) * f_neq;
                }
            }
        }

        // ── Strain rate: S_{αβ} ≈ -Π_{αβ} / (2 ρ cs² τ₀) ──
        core::real_t nscale = core::real_t(-0.5) / (rho * cs_sq * base_tau);
        core::Tensor2<D, core::real_t> S{};
        #pragma unroll
        for (int a = 0; a < D; ++a) {
            #pragma unroll
            for (int b = 0; b < D; ++b) {
                S(a, b) = Pi[a][b] * nscale;
            }
        }

        // ── WALE SGS calculation ──
        // Build velocity gradient tensor: g_αβ ≈ −2·S_αβ (incompressible)
        core::Tensor2<D, core::real_t> g = S * core::real_t(-2.0);

        // g² = g · g (matrix multiplication)
        core::Tensor2<D, core::real_t> g2 = g.matmul(g);

        // S^d = g².sym() − (1/3) tr(g²) I
        core::Tensor2<D, core::real_t> Sd = g2.sym();
        core::real_t tr_over_3 = g2.trace() / core::real_t(3.0);
        #pragma unroll
        for (int i = 0; i < D; ++i) Sd(i, i) -= tr_over_3;

        // S^d : S^d
        core::real_t Sd_Sd = Sd.norm_sq();

        // S : S (norm squared of symmetric part of velocity gradient)
        core::Tensor2<D, core::real_t> S_sym = g.sym();
        core::real_t S_S = S_sym.norm_sq();

        // ν_t = (C_w Δ)² · (S^d : S^d)^{3/2} / [(S : S)^{5/2} + (S^d : S^d)^{5/4}]
        core::real_t num = Cw * Cw * std::pow(Sd_Sd, core::real_t(1.5));
        core::real_t den = std::pow(S_S, core::real_t(2.5)) + std::pow(Sd_Sd, core::real_t(1.25));

        core::real_t nu_t = 0.0;
        if (den >= core::real_t(1e-30)) {
            nu_t = num / den;
        }

        // ── Effective ω: τ_eff = τ₀ + 3ν_t ──
        core::real_t tau_eff = base_tau + core::real_t(3.0) * nu_t;
        if (tau_eff < core::real_t(0.5001)) tau_eff = core::real_t(0.5001);
        if (tau_eff > core::real_t(100.0))  tau_eff = core::real_t(100.0);
        core::real_t omega_eff = core::real_t(1.0) / tau_eff;

        // ── BGK relaxation with eddy viscosity ──
        #pragma unroll
        for (int i = 0; i < Q; ++i) {
            f_out[i] = f_in[i] - omega_eff * (f_in[i] - feq[i]);
        }
    }
};

} // namespace opencal::dynamics::relaxation
