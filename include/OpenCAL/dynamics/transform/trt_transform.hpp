#pragma once
// ============================================================================
//  trt_transform.hpp — TRT (双松弛时间) 变换
// ============================================================================
//  固定变换 — 将分布分解为对称(+)和反对称(−)部分。
//  s[0..Q/2-1] = omega_plus (体粘度), s[Q/2..Q-1] = omega_minus (剪切)

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/backend/gpu_dynamics.hpp>
#include <OpenCAL/dynamics/transform/moment_transform.hpp>

namespace opencal::dynamics {

template <typename Lat>
struct TrtTransform {
    using Lattice = Lat;
    using param_type = backend::DeviceTrtParams;
    static constexpr bool is_velocity_dependent = false;

    static constexpr int Q = Lattice::Q;

    // 分布 → 对称/反对称矩
    OPENCAL_HOST_DEV static void to_moments(const core::real_t f[], core::real_t m[])
    {
        for (int i = 0; i < Q; ++i) m[i] = 0;  // 零初始化
        for (int i = 0; i < Q; ++i) {
            int opp = Lattice::opp_at(i);
            if (i <= opp) {
                m[i] = core::real_t(0.5) * (f[i] + f[opp]);             // 对称
                int anti = Q/2 + i;
                if (anti < Q)
                    m[anti] = core::real_t(0.5) * (f[i] - f[opp]);     // 反对称
            }
        }
    }

    // 对称/反对称矩 → 分布
    OPENCAL_HOST_DEV static void to_populations(const core::real_t m[], core::real_t f[])
    {
        for (int i = 0; i < Q; ++i) {
            int opp = Lattice::opp_at(i);
            if (i <= opp) {
                int anti = Q/2 + i;
                if (anti < Q) {
                    f[i]   = m[i] + m[anti];
                    f[opp] = m[i] - m[anti];
                } else {
                    f[i] = f[opp] = m[i];  // 回退: 纯对称
                }
            }
        }
    }

    // 平衡态 (在矩空间中是对称的, 反对称部分 = 0)
    OPENCAL_HOST_DEV static void equilibrium(
        core::real_t rho, const core::real_t u[], core::real_t m_eq[])
    {
        core::real_t feq[Q];
        for (int i = 0; i < Q; ++i)
            feq[i] = opencal::dynamics::compute_feq<Lattice>(i, rho, u);
        to_moments(feq, m_eq);
    }

    // 构造默认参数 (CPU 路径)
    OPENCAL_HOST_DEV static param_type make_default_params(core::real_t omega) {
        param_type p{};
        p.omega_plus  = core::real_t(1.0) / core::real_t(0.55);  // 体粘度
        p.omega_minus = omega;  // 剪切粘度
        return p;
    }

    // 逐矩松弛 (TRT: 前半部 omega_plus, 后半部 omega_minus)
    OPENCAL_HOST_DEV static void relax_moments(
        const core::real_t m[], const core::real_t m_eq[],
        const param_type& p, core::real_t m_out[])
    {
        for (int k = 0; k < Q/2; ++k)
            m_out[k] = m[k] - p.omega_plus * (m[k] - m_eq[k]);
        for (int k = Q/2; k < Q; ++k)
            m_out[k] = m[k] - p.omega_minus * (m[k] - m_eq[k]);
    }
    OPENCAL_HOST_DEV static void relax(
        const core::real_t m[], core::real_t rho, const core::real_t u[],
        const core::real_t force[], const param_type& params,
        core::real_t m_out[], core::Index idx, const ChannelStorage* channels)
    {
        default_relax<TrtTransform, Lattice>(m, rho, u, force, params, m_out, idx, channels);
    }

    // 剪切感知: omega_minus 控制剪切粘度
    OPENCAL_HOST_DEV static core::real_t get_shear_tau(const param_type& p) {
        return core::real_t(1) / p.omega_minus;
    }
    OPENCAL_HOST_DEV static void modify_shear_params(param_type& p, core::real_t tau_eff) {
        p.omega_minus = core::real_t(1) / tau_eff;
        // p.omega_plus 不受 SGS 影响
    }
};

} // namespace opencal::dynamics
