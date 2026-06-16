#pragma once
// ============================================================================
//  smagorinsky_relax_op.hpp — Shared Smagorinsky SGS relaxation (CPU + GPU)
// ============================================================================
//  Phase 2: Computes eddy viscosity from non-equilibrium stress, then applies
//  BGK relaxation with omega_eff = 1 / (tau_0 + 3 * nu_t).
//
//  Reuses the generic launch_generic_collision_kernel — no separate SGS kernel.

#include <OpenCAL/core/lattice/lattice_macros.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/backend/gpu_dynamics.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>

namespace opencal::dynamics::relaxation {

template <typename Lattice>
struct SmagorinskyRelaxOp {
    OPENCAL_HOST_DEV void operator()(
        const core::real_t f_in[],
        core::real_t rho,
        const core::real_t u[],       // already Guo-shifted by kernel
        const void* d_params,
        core::real_t f_out[]) const
    {
        const auto* p = static_cast<const backend::DeviceSmagorinskyParams*>(d_params);
        constexpr int Q = Lattice::Q;
        constexpr int D = Lattice::D;
        constexpr core::real_t cs_sq = Lattice::cs_sq;

        core::real_t Cs        = p->Cs;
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

        // |S| = √(2 S_{αβ} S_{αβ})
        core::real_t S_mag_sq = 0;
        #pragma unroll
        for (int a = 0; a < D; ++a) {
            #pragma unroll
            for (int b = 0; b < D; ++b) {
                core::real_t S_ab = Pi[a][b] * nscale;
                S_mag_sq += core::real_t(2.0) * S_ab * S_ab;
            }
        }
        core::real_t S_mag = sqrtf(static_cast<float>(S_mag_sq));

        // ── Eddy viscosity: ν_t = (Cs·Δ)² · |S|  (Δ = 1) ──
        core::real_t Cs2 = Cs * Cs;
        core::real_t nu_t = Cs2 * static_cast<core::real_t>(S_mag);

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
