#pragma once
// ============================================================================
//  chemical_potential_source.hpp — Allen-Cahn sharpening flux source
// ============================================================================
//
//  For the conserved Allen-Cahn equation:
//    ∂_t φ + ∇·(φu) = M [∇²φ − ∇·(λ n)]
//
//  The BGK collision (with τ_φ = M/cs² + 0.5) provides the M ∇²φ diffusion.
//  This source term provides the remaining Allen-Cahn sharpening flux −M ∇·(λ n).
//
//  The force[] array carries the pre-computed vector λ n = λ ∇φ/|∇φ|, where
//    λ = √(2β/κ) (φ − φ_A)(φ_B − φ)       (for φ ∈ [φ_A, φ_B])
//    n = ∇φ / |∇φ|
//
//  Source distribution:
//    S_i = − (M · ω_φ / cs²) · w_i · (c_i · (λ n))
//
//  Macroscopic effect (via Chapman-Enskog):
//    τ ∇·(Σ c_i S_i) = −M τ ω ∇·(λ n) = −M ∇·(λ n)   ✓
//    Σ S_i = 0  (conservative — preserves total φ)     ✓
//
//  Usage (via AddSource combinator):
//    using PFCol = AddSource<BgkCollision<D2Q5>,
//                           ChemicalPotentialSource<D2Q5>, D2Q5>;
//    PFCol collision{omega, ChemicalPotentialSource<D2Q5>{M}};
// ============================================================================

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/dynamics/collision_concepts.hpp>

namespace opencal::dynamics {

template <typename Lattice>
struct ChemicalPotentialSource {
    static constexpr bool is_scalar = true;
    static constexpr ForceVariant variant = ForceVariant::ChemicalPotential;

    core::real_t M;  // Allen-Cahn mobility

    OPENCAL_HOST_DEV ChemicalPotentialSource() : M(core::real_t(0.1)) {}
    explicit OPENCAL_HOST_DEV ChemicalPotentialSource(core::real_t M_) : M(M_) {}

    /// Apply Allen-Cahn sharpening flux source.
    ///
    /// @param force[]  Pre-computed λ n vector (λ times interface normal).
    ///                 force[d] = λ · n_d = λ · (∂_d φ) / |∇φ|
    /// @param omega    Relaxation frequency ω_φ = 1/τ_φ
    OPENCAL_HOST_DEV void apply_source_term(
        const core::real_t /*f_in*/[],
        core::real_t /*phi*/,
        const core::real_t /*u*/[],
        const core::real_t force[],
        core::real_t omega,
        core::real_t f_out[]) const
    {
        constexpr int Q = Lattice::Q;
        constexpr int D = Lattice::D;
        core::real_t cs2 = Lattice::cs_sq;

        // Prefactor: −M · ω / cs²
        core::real_t prefactor = -M * omega / cs2;

        #pragma unroll
        for (int i = 0; i < Q; ++i) {
            core::real_t c_dot_ln = 0;
            #pragma unroll
            for (int d = 0; d < D; ++d) {
                c_dot_ln += static_cast<core::real_t>(Lattice::c_at(i, d)) * force[d];
            }
            f_out[i] += Lattice::w_at(i) * prefactor * c_dot_ln;
        }
    }
};

} // namespace opencal::dynamics
