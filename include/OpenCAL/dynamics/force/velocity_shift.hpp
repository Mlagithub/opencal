#pragma once
// ============================================================================
//  velocity_shift.hpp — VelocityShift 力方案 (CPU + GPU)
// ============================================================================
//
//  最简单的力方案: u_eff = u + tau * F / rho
//  无碰撞后源项 — 仅通过修改有效速度来施加力。
//
//  适用场景: 简单体积力 (重力, 浮力); 多相流中力已通过其他方式处理时。
// ============================================================================

#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/dynamics/collision_concepts.hpp>

namespace opencal::dynamics
{

    template <typename Lattice> struct VelocityShiftForce
    {
        static constexpr ForceMode mode = ForceMode::VelocityShift;
        static constexpr ForceVariant variant = ForceVariant::VelocityShift;
        static constexpr bool has_post_collision_source_term = false;

        /// 速度偏移: u_eff = u + tau * F / rho
        OPENCAL_HOST_DEV static void compute_effective_velocity(const core::real_t u[],
                                                                const core::real_t force[],
                                                                core::real_t rho, core::real_t tau,
                                                                core::real_t u_eff[])
        {
            for (int d = 0; d < Lattice::D; ++d)
                u_eff[d] = u[d] + tau * force[d] / rho;
        }

        // SourceTerm 模式不需要 compute_source_term (由 VelocityShift 路径处理)
    };

} // namespace opencal::dynamics
