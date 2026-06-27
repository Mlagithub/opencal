#pragma once
// ============================================================================
//  zcs_force.hpp — ZCS consistent-conservative force distribution (Eq 186-187)
// ============================================================================
//
//  Reference: Zhan, Chai, Shi (2022), arXiv:2111.00847v1
//
//  The ZCS force distribution includes an additional u·∇ρ term compared
//  to the standard Guo force:
//
//    F_i = ω_i [u·∇ρ + c_i·F/c_s²
//               + (M_2F - c_s² u·∇ρ I):(c_i c_i - c_s² I)/(2c_s⁴)]   (Eq 186)
//
//  Following Remark 3 ("second way"), the term M_2F is simplified:
//    M_2F ≈ uF + Fu                                                    (Remark 3)
//
//  This simplification introduces O(Ma Δt + Ma²) error, which is
//  acceptable for low-Mach-number incompressible flows.
//
//  The force is applied as a post-collision source term with
//  factor (1 - ω/2), consistent with the standard Guo scheme:
//    g_i_out += (1 - ω/2) · F_i                                        (Eq 173)
//
//  Usage (via AddForce combinator):
//    using ZcsFluid = AddForce<ZcsBgkCollision<D2Q9>,
//                              ZcsForce<D2Q9>, D2Q9>;
// ============================================================================

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/lattice/lattice_macros.hpp>
#include <OpenCAL/dynamics/collision_concepts.hpp>
#include <OpenCAL/dynamics/extra_data_view.hpp>
#include <OpenCAL/dynamics/extra_data_handles.hpp>

namespace opencal::dynamics {

template <typename Lattice>
struct ZcsForce {
    static constexpr int D = Lattice::D;

    static constexpr ForceMode mode = ForceMode::VelocityShift;
    static constexpr ForceVariant variant = ForceVariant::Zcs;
    static constexpr bool has_post_collision_source_term = true;

    /// Velocity shift (same as Guo): u_eff = u + 0.5 * F / ρ.
    OPENCAL_HOST_DEV static void compute_effective_velocity(
        const core::real_t u[],
        const core::real_t force[],
        core::real_t rho,
        core::real_t /*tau*/,
        core::real_t u_eff[])
    {
        #pragma unroll
        for (int d = 0; d < D; ++d) {
            u_eff[d] = u[d] + core::real_t(0.5) * force[d] / rho;
        }
    }

    /// ZCS force source term: F_i with u·∇ρ and M_2F contributions.
    ///
    /// @param f_in     Pre-collision distribution (unused, kept for interface compatibility)
    /// @param rho      Macroscopic density ρ(φ)
    /// @param u        Fluid effective velocity u_eff
    /// @param force    Total external force F (surface tension + gravity + ...)
    /// @param omega    Relaxation frequency ω
    /// @param f_out    Post-collision distribution (force added in-place)
    /// @param idx      Flat node index (unused)
    /// @param extra    ExtraDataView for reading ∇ρ (may be nullptr)
    OPENCAL_HOST_DEV static void compute_source_term(
        const core::real_t /*f_in*/[],
        core::real_t rho,
        const core::real_t u[],
        const core::real_t force[],
        core::real_t omega,
        core::real_t f_out[],
        [[maybe_unused]] core::Index idx = 0,
        [[maybe_unused]] const ExtraDataView* extra = nullptr)
    {
        core::real_t cs2 = Lattice::cs_sq;
        core::real_t cs4 = cs2 * cs2;

        // ── Resolve ∇ρ from ExtraDataView ──
        core::real_t grad_rho[D] = {};
        if (extra) {
            for (int d = 0; d < D; ++d) {
                const core::real_t* ptr = extra->scalar_in_ptr(
                    extra_handles::GRAD_RHO + d);
                if (ptr) grad_rho[d] = ptr[idx];
            }
        }

        // ── u·∇ρ and u·F ──
        core::real_t u_dot_grad_rho = 0;
        core::real_t u_dot_F = 0;
        #pragma unroll
        for (int d = 0; d < D; ++d) {
            u_dot_grad_rho += u[d] * grad_rho[d];
            u_dot_F += u[d] * force[d];
        }

        // ── Prefactor: (1 - ω/2) — standard LBM force factor ──
        core::real_t prefactor = core::real_t(1) - core::real_t(0.5) * omega;

        #pragma unroll
        for (int i = 0; i < Lattice::Q; ++i) {
            core::real_t w_i = Lattice::w_at(i);

            // c_i·F / c_s²
            core::real_t c_dot_F = 0;
            #pragma unroll
            for (int d = 0; d < D; ++d) {
                c_dot_F += static_cast<core::real_t>(Lattice::c_at(i, d)) * force[d];
            }

            // (uF+Fu - c_s² u·∇ρ I):(c_i c_i - c_s² I) / (2c_s⁴)
            core::real_t M2_cc = 0;    // (uF+Fu):(c_i c_i)
            core::real_t M2_trace = 0; // (uF+Fu):I
            #pragma unroll
            for (int a = 0; a < D; ++a) {
                core::real_t ua = u[a];
                #pragma unroll
                for (int b = 0; b < D; ++b) {
                    core::real_t M2_ab = ua * force[b] + force[a] * u[b];
                    core::real_t ca = static_cast<core::real_t>(Lattice::c_at(i, a));
                    core::real_t cb = static_cast<core::real_t>(Lattice::c_at(i, b));
                    M2_cc += M2_ab * ca * cb;
                    if (a == b) M2_trace += M2_ab;
                }
            }

            // (u·∇ρ)I:(c_i c_i) = u·∇ρ · |c_i|²
            // (u·∇ρ)I:I = u·∇ρ · D
            core::real_t ci2 = 0;
            #pragma unroll
            for (int d = 0; d < D; ++d) {
                core::real_t cd = static_cast<core::real_t>(Lattice::c_at(i, d));
                ci2 += cd * cd;
            }

            core::real_t dev = M2_cc - cs2 * u_dot_grad_rho * ci2
                             - cs2 * M2_trace
                             + cs4 * u_dot_grad_rho * core::real_t(D);

            core::real_t F_i = w_i * (
                  u_dot_grad_rho
                + c_dot_F / cs2
                + dev / (core::real_t(2) * cs4)
            );

            f_out[i] += prefactor * F_i;
        }
    }
};

} // namespace opencal::dynamics
