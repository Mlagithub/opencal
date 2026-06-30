#pragma once
// ============================================================================
//  guo_force.hpp — GuoForce 力方案 (CPU + GPU)
// ============================================================================
//
//  Guo et al. (2002), Phys. Rev. E 65, 046308.
//
//  VelocityShift 模式:
//    u_eff = u + tau * F / rho
//    f_out = collide(f_in, u_eff) + (1-ω/2)·w_i·[(c_i-u)·F/cs² + (c_i·u)(c_i·F)/cs⁴]
// ============================================================================

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/dynamics/collision_concepts.hpp>

namespace opencal::dynamics {

template <typename Lattice>
struct GuoForce {
    static constexpr ForceMode mode = ForceMode::VelocityShift;
    static constexpr ForceVariant variant = ForceVariant::Guo;
    static constexpr bool has_post_collision_source_term = true;

    // 速度偏移: u → u + tau * F / rho
    OPENCAL_HOST_DEV static void compute_effective_velocity(
        const core::real_t u[],
        const core::real_t force[],
        core::real_t rho,
        core::real_t /*tau*/,
        core::real_t u_eff[])
    {
        for (int d = 0; d < Lattice::D; ++d)
            u_eff[d] = u[d] + core::real_t(0.5) * force[d] / rho;
    }

    // 碰撞后源项: S_i = (1-ω/2)·w_i·[(c_i-u)·F/cs² + (c_i·u)(c_i·F)/cs⁴]
    // 所有项统一乘以 (1-ω/2)
    OPENCAL_HOST_DEV static void compute_source_term(
        const core::real_t /*f_pre*/[],
        core::real_t /*rho*/,
        const core::real_t u[],
        const core::real_t force[],
        core::real_t omega,
        core::real_t f_post[],
        [[maybe_unused]] core::Index idx = 0,
        [[maybe_unused]] const ChannelStorage* extra = nullptr)
    {
        constexpr int Q = Lattice::Q;
        constexpr int D = Lattice::D;
        core::real_t cs2 = Lattice::cs_sq;
        core::real_t cs4 = cs2 * cs2;
        core::real_t prefactor = core::real_t(1) - core::real_t(0.5) * omega;

        for (int i = 0; i < Q; ++i) {
            core::real_t cu = 0, cF = 0, c_minus_u_dot_F = 0;
            for (int d = 0; d < D; ++d) {
                core::real_t cd = static_cast<core::real_t>(Lattice::c_at(i, d));
                cu += cd * u[d];
                cF += cd * force[d];
                c_minus_u_dot_F += (cd - u[d]) * force[d];
            }
            f_post[i] += prefactor * Lattice::w_at(i)
                       * (c_minus_u_dot_F / cs2 + cu * cF / cs4);
        }
    }
};

} // namespace opencal::dynamics
