#pragma once
// ============================================================================
//  edm_force.hpp — EdmForce 力方案 (CPU + GPU)
// ============================================================================
//
//  Kupershtokh et al. (2009) Exact Difference Method:
//    Δf_i = f_eq(ρ, u + F/ρ) - f_eq(ρ, u)
//
//  SourceTerm 模式:
//    碰撞后: f_out += Δf (不修改碰撞过程中的速度)
//    无碰撞后源项标志 (EDM 就是源项本身)
// ============================================================================

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <OpenCAL/dynamics/collision_concepts.hpp>

namespace opencal::dynamics {

template <typename Lattice>
struct EdmForce {
    static constexpr ForceMode mode = ForceMode::SourceTerm;
    static constexpr ForceVariant variant = ForceVariant::Edm;
    static constexpr bool has_post_collision_source_term = false; // EDM 本身就是源项

    // SourceTerm 模式: 不需要 compute_effective_velocity

    /// EDM 源项: Δf_i = f_eq(ρ, u + F/ρ) - f_eq(ρ, u)
    OPENCAL_HOST_DEV static void compute_source_term(
        const core::real_t /*f_pre*/[],
        core::real_t rho,
        const core::real_t u[],
        const core::real_t force[],
        core::real_t /*omega*/,
        core::real_t f_post[],
        [[maybe_unused]] core::Index idx = 0,
        [[maybe_unused]] const ChannelStorage* extra = nullptr)
    {
        constexpr int Q = Lattice::Q;
        constexpr int D = Lattice::D;

        // u_new = u + F / ρ
        core::real_t u_new[D];
        core::real_t inv_rho = core::real_t(1) / rho;
        for (int d = 0; d < D; ++d)
            u_new[d] = u[d] + force[d] * inv_rho;

        // Δf_i = f_eq(ρ, u_new) - f_eq(ρ, u)
        for (int i = 0; i < Q; ++i) {
            f_post[i] += opencal::dynamics::compute_feq<Lattice>(i, rho, u_new)
                       - opencal::dynamics::compute_feq<Lattice>(i, rho, u);
        }
    }
};

} // namespace opencal::dynamics
