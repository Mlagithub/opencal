#pragma once
// ============================================================================
//  chemical_potential_source.hpp — ChemicalPotentialSource 标量源项
// ============================================================================
//
//  用于 Allen-Cahn 序参数方程 LBE 的标量源项:
//
//    g_out[i] = g_in[i] - ω_φ·(g_in[i] - g_eq[i]) + S_i(μ)
//
//    S_i(μ) = w_i · M · μ / cs²
//
//  与 GuoForce / EdmForce 对标: 两者都是 AddSource 的 SourceScheme 参数,
//  但 ChemicalPotentialSource 操作标量 μ (化学势), 而非矢量力 F。
//
//  实例成员 M (Allen-Cahn mobility) 通过 AddSource 的 source_scheme_ 成员访问。
//
//  用法 (通过 AddSource 组合子):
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

    /// 应用标量化学势源项: f_out[i] += w_i * M * mu / cs²
    OPENCAL_HOST_DEV void apply_source_term(
        const core::real_t /*f_in*/[],
        core::real_t /*phi*/,
        const core::real_t /*u*/[],
        core::real_t mu,
        core::real_t /*omega*/,
        core::real_t f_out[]) const
    {
        constexpr int Q = Lattice::Q;
        core::real_t cs2 = Lattice::cs_sq;
        core::real_t M_over_cs2 = M / cs2;

        #pragma unroll
        for (int i = 0; i < Q; ++i) {
            f_out[i] += Lattice::w_at(i) * M_over_cs2 * mu;
        }
    }
};

} // namespace opencal::dynamics
