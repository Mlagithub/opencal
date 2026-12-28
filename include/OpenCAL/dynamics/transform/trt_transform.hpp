#pragma once
// ============================================================================
//  trt_transform.hpp — TRT (双松弛时间) 变换
// ============================================================================
//  固定变换 — 将分布分解为对称(+)和反对称(−)部分。
//  m[0..n_sym-1] = omega_plus  (对称/应力槽，控制剪切粘度 ν)
//  m[n_sym..Q-1] = omega_minus (反对称/动量槽，固定魔术参数)

#include <OpenCAL/backend/gpu_dynamics.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <OpenCAL/dynamics/transform/moment_transform.hpp>

#include <array>

namespace opencal::dynamics
{

    template <typename Lat> struct TrtTransform
    {
        using Lattice = Lat;
        using param_type = backend::DeviceTrtParams;
        static constexpr bool is_velocity_dependent = false;

        static constexpr int Q = Lattice::Q;

        /// Pair representatives are the indices i with i <= opp(i).  Symmetric
        /// parts occupy m[0..n_sym-1]; antisymmetric parts of the moving pairs
        /// occupy m[n_sym..Q-1].  Explicit tables keep the rest particle and the
        /// moving pairs in separate slots; a fixed Q/2 offset overlaps them for
        /// lattices whose index order does not place representatives first.
        static constexpr int n_sym = (Q + 1) / 2;

        static constexpr std::array<int, Q> make_sym_index()
        {
            std::array<int, Q> table{};
            int next = 0;
            for (int i = 0; i < Q; ++i)
            {
                const int opp = Lattice::opp_at(i);
                if (i <= opp)
                {
                    table[i] = next;
                    table[opp] = next;
                    ++next;
                }
            }
            return table;
        }

        static constexpr std::array<int, Q> make_anti_index()
        {
            std::array<int, Q> table{};
            int next = n_sym;
            for (int i = 0; i < Q; ++i)
            {
                const int opp = Lattice::opp_at(i);
                if (i < opp)
                {
                    table[i] = next;
                    table[opp] = next;
                    ++next;
                }
            }
            return table;
        }

        // 分布 → 对称/反对称矩
        OPENCAL_HOST_DEV static void to_moments(const core::real_t f[], core::real_t m[])
        {
            constexpr std::array<int, Q> sym_index = make_sym_index();
            constexpr std::array<int, Q> anti_index = make_anti_index();
            for (int k = 0; k < Q; ++k)
                m[k] = core::real_t(0);
            for (int i = 0; i < Q; ++i)
            {
                const int opp = Lattice::opp_at(i);
                if (i > opp)
                    continue;
                m[sym_index[i]] = core::real_t(0.5) * (f[i] + f[opp]);
                if (i != opp)
                    m[anti_index[i]] = core::real_t(0.5) * (f[i] - f[opp]);
            }
        }

        // 对称/反对称矩 → 分布
        OPENCAL_HOST_DEV static void to_populations(const core::real_t m[], core::real_t f[])
        {
            constexpr std::array<int, Q> sym_index = make_sym_index();
            constexpr std::array<int, Q> anti_index = make_anti_index();
            for (int i = 0; i < Q; ++i)
            {
                const int opp = Lattice::opp_at(i);
                if (i > opp)
                    continue;
                const core::real_t sym = m[sym_index[i]];
                if (i == opp)
                {
                    f[i] = sym;
                }
                else
                {
                    const core::real_t anti = m[anti_index[i]];
                    f[i] = sym + anti;
                    f[opp] = sym - anti;
                }
            }
        }

        // 平衡态 (在矩空间中是对称的, 反对称部分 = 0)
        OPENCAL_HOST_DEV static void equilibrium(core::real_t rho, const core::real_t u[],
                                                 core::real_t m_eq[])
        {
            core::real_t feq[Q];
            for (int i = 0; i < Q; ++i)
                feq[i] = opencal::dynamics::compute_feq<Lattice>(i, rho, u);
            to_moments(feq, m_eq);
        }

        // 构造默认参数 (CPU 路径)
        //  omega_plus 作用于对称/应力槽，因此由它决定剪切粘度 ν = cs²(1/ω₊ − 1/2)。
        //  omega_minus 作用于反对称/动量槽，取固定魔术参数 1/0.55。
        OPENCAL_HOST_DEV static param_type make_default_params(core::real_t omega)
        {
            param_type p{};
            p.omega_plus = omega;                                 // 剪切/应力
            p.omega_minus = core::real_t(1) / core::real_t(0.55); // 动量/奇槽
            return p;
        }

        // 逐矩松弛 (TRT: 对称槽 omega_plus, 反对称槽 omega_minus)
        OPENCAL_HOST_DEV static void relax_moments(const core::real_t m[],
                                                   const core::real_t m_eq[], const param_type &p,
                                                   core::real_t m_out[])
        {
            for (int k = 0; k < n_sym; ++k)
                m_out[k] = m[k] - p.omega_plus * (m[k] - m_eq[k]);
            for (int k = n_sym; k < Q; ++k)
                m_out[k] = m[k] - p.omega_minus * (m[k] - m_eq[k]);
        }
        OPENCAL_HOST_DEV static void relax(const core::real_t m[], core::real_t rho,
                                           const core::real_t u[], const core::real_t force[],
                                           const param_type &params, core::real_t m_out[],
                                           core::Index idx, const ChannelStorage *channels)
        {
            default_relax<TrtTransform, Lattice>(m, rho, u, force, params, m_out, idx, channels);
        }

        // 剪切感知: 对称/应力槽的 omega_plus 控制剪切粘度
        OPENCAL_HOST_DEV static core::real_t get_shear_tau(const param_type &p)
        {
            return core::real_t(1) / p.omega_plus;
        }
        OPENCAL_HOST_DEV static void modify_shear_params(param_type &p, core::real_t tau_eff)
        {
            p.omega_plus = core::real_t(1) / tau_eff;
            // p.omega_minus 不受 SGS 影响
        }

        /// The antisymmetric (momentum) slots relax with omega_minus, so that is
        /// the momentum-response rate the Guo source uses for its contribution.
        OPENCAL_HOST_DEV static core::real_t source_momentum_omega(const param_type &p)
        {
            return p.omega_minus;
        }
    };

} // namespace opencal::dynamics
