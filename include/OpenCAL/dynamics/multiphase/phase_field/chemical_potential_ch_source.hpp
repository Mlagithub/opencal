#pragma once
// ============================================================================
//  chemical_potential_ch_source.hpp — Cahn-Hilliard source term
// ============================================================================
//
//  For the Cahn-Hilliard equation:
//    ∂_t φ + ∇·(φu) = ∇·(M ∇μ)
//    μ = df/dφ − κ∇²φ
//
//  The BGK collision provides M∇²φ diffusion via relaxation (τ_φ = M/cs²+0.5).
//  This source provides the remainder M∇²(df/dφ) − κM∇⁴φ, or equivalently
//  the full CH flux M∇μ.
//
//  Source distribution (derived from Chapman-Enskog):
//    S_i = w_i · (−M·ω/cs²) · (c_i · ∇μ)
//
//  Macroscopic effect: ∂_α(τ Σ c_iα S_i) = −M ∂_α(∇_α μ) = −M∇²μ
//  Combined with BGK: ∂_t φ + ∇·(φu) = M∇²φ − M∇²μ = ∇·(M(∇φ − ∇μ))
//  Since μ = df/dφ − κ∇²φ: ∇φ − ∇μ = ∇φ − ∇(df/dφ) + κ∇³φ
//  This recovers the Cahn-Hilliard equation.
//
//  Reference: Zhan, Chai, Shi (2022), arXiv:2111.00847v1, Eq. 80, 166
//
//  ∇μ is computed by PhaseFieldCoupling and stored in ExtraDataView
//  at handles GRAD_MU + d (d = 0..D-1).
// ============================================================================

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/dynamics/collision_concepts.hpp>
#include <OpenCAL/dynamics/extra_data_view.hpp>
#include <OpenCAL/dynamics/extra_data_handles.hpp>

namespace opencal::dynamics {

template <typename Lattice>
struct ChemicalPotentialCHSource {
    static constexpr bool is_scalar = true;
    static constexpr ForceVariant variant = ForceVariant::ChemicalPotential;

    core::real_t M;  // Cahn-Hilliard mobility

    OPENCAL_HOST_DEV ChemicalPotentialCHSource() : M(core::real_t(0.1)) {}
    explicit OPENCAL_HOST_DEV ChemicalPotentialCHSource(core::real_t M_) : M(M_) {}

    /// Apply Cahn-Hilliard flux source.
    ///
    /// @param force[]  Pre-computed ∇μ vector (gradient of chemical potential).
    ///                 For CH, ∇μ is read from ExtraDataView via GRAD_MU handles.
    /// @param omega    Relaxation frequency ω_φ = 1/τ_φ
    /// @param idx      Flat node index.
    /// @param extra    ExtraDataView for reading ∇μ (may be nullptr).
    OPENCAL_HOST_DEV void apply_source_term(
        const core::real_t /*f_in*/[],
        core::real_t /*phi*/,
        const core::real_t /*u*/[],
        const core::real_t force[],
        core::real_t omega,
        core::real_t f_out[],
        [[maybe_unused]] core::Index idx = 0,
        [[maybe_unused]] const ExtraDataView* extra = nullptr) const
    {
        constexpr int Q = Lattice::Q;
        constexpr int D = Lattice::D;
        core::real_t cs2 = Lattice::cs_sq;

        // Prefactor: −M · ω / cs²
        core::real_t prefactor = -M * omega / cs2;

        // Resolve ∇μ vector: prefer ExtraDataView (GRAD_MU), fall back to force[].
        const core::real_t* grad_mu[D];
        if (extra) {
            for (int d = 0; d < D; ++d) {
                grad_mu[d] = extra->scalar_in_ptr(extra_handles::GRAD_MU + d);
            }
        }

        #pragma unroll
        for (int i = 0; i < Q; ++i) {
            core::real_t c_dot_gm = 0;
            #pragma unroll
            for (int d = 0; d < D; ++d) {
                core::real_t gm_d = (extra && grad_mu[d])
                    ? grad_mu[d][idx]
                    : force[d];
                c_dot_gm += static_cast<core::real_t>(Lattice::c_at(i, d)) * gm_d;
            }
            f_out[i] += Lattice::w_at(i) * prefactor * c_dot_gm;
        }
    }
};

} // namespace opencal::dynamics
