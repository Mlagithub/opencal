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
#include <OpenCAL/dynamics/channel.hpp>
#include <OpenCAL/dynamics/collision_concepts.hpp>

namespace opencal::dynamics
{

    template <typename Lattice> struct ChemicalPotentialSource
    {
        static constexpr bool is_scalar = true;
        static constexpr ForceVariant variant = ForceVariant::ChemicalPotential;

        core::real_t M; // Allen-Cahn mobility

        OPENCAL_HOST_DEV ChemicalPotentialSource() : M(core::real_t(0.1))
        {
        }
        explicit OPENCAL_HOST_DEV ChemicalPotentialSource(core::real_t M_) : M(M_)
        {
        }

        /// Apply Allen-Cahn sharpening flux source.
        ///
        /// @param force[]  Pre-computed λ n vector (λ times interface normal).
        ///                 force[d] = λ · n_d = λ · (∂_d φ) / |∇φ|.
        ///                 When the channel is bound, λ n is read from
        ///                 ChannelStorage instead.
        /// @param omega    Relaxation frequency ω_φ = 1/τ_φ
        /// @param idx      Flat node index.
        /// @param channels ChannelStorage for reading λ n (may be nullptr).
        OPENCAL_HOST_DEV void apply_source_term(
            const core::real_t /*f_in*/[], core::real_t /*phi*/, const core::real_t /*u*/[],
            const core::real_t force[], core::real_t omega, core::real_t f_out[],
            [[maybe_unused]] core::Index idx = 0,
            [[maybe_unused]] const ChannelStorage *channels = nullptr) const
        {
            constexpr int Q = Lattice::Q;
            constexpr int D = Lattice::D;
            core::real_t cs2 = Lattice::cs_sq;
            core::real_t prefactor = -M * omega / cs2;

            // Resolve λn from channels (each component d occupies its own slot
            // allocated by the channel registry), falling back to force[] if the
            // channel is not bound.
            core::real_t lambda_n[D];
            if (channels)
            {
                for (int d = 0; d < D; ++d)
                {
                    const core::real_t *ptr = channels->in_ptr<channel::LambdaN<D>>(d);
                    lambda_n[d] = ptr ? ptr[idx] : force[d];
                }
            }
            else
            {
                for (int d = 0; d < D; ++d)
                    lambda_n[d] = force[d];
            }

#pragma unroll
            for (int i = 0; i < Q; ++i)
            {
                core::real_t c_dot_ln = 0;
#pragma unroll
                for (int d = 0; d < D; ++d)
                {
                    core::real_t ln_d = lambda_n[d];
                    if (std::isnan(ln_d) || std::isinf(ln_d))
                        ln_d = core::real_t(0);
                    c_dot_ln += static_cast<core::real_t>(Lattice::c_at(i, d)) * ln_d;
                }
                core::real_t source = Lattice::w_at(i) * prefactor * c_dot_ln;
                if (std::isnan(source) || std::isinf(source))
                    source = core::real_t(0);
                f_out[i] += source;
            }
        }
    };

} // namespace opencal::dynamics
