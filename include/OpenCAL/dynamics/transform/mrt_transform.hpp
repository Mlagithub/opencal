#pragma once
#include <OpenCAL/backend/gpu_dynamics.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/dynamics/transform/moment_transform.hpp>

#include <array>

namespace opencal::dynamics
{

    template <typename Lattice> struct MrtTransform;

    // ── D2Q9 — delegates to_moments/to_populations to MomentTransform<D2Q9> ──
    //  Only overrides: equilibrium (raw-array interface), make_default_params
    //  (Lallemand & Luo rates), relax_moments, and relax().
    template <> struct MrtTransform<core::lattice::D2Q9>
    {
        using Lattice = core::lattice::D2Q9;
        using param_type = backend::DeviceMrtParams;
        static constexpr bool is_velocity_dependent = false;
        static constexpr int Q = 9;

        // ── Forward to MomentTransform (single source of truth for M/M⁻¹) ──
        OPENCAL_HOST_DEV static void to_moments(const core::real_t f[], core::real_t m[])
        {
            std::array<core::real_t, Q> fa, ma;
            for (int i = 0; i < Q; ++i)
                fa[i] = f[i];
            ma = dynamics::MomentTransform<Lattice>::to_moments(fa);
            for (int i = 0; i < Q; ++i)
                m[i] = ma[i];
        }
        OPENCAL_HOST_DEV static void to_populations(const core::real_t m[], core::real_t f[])
        {
            std::array<core::real_t, Q> ma, fa;
            for (int i = 0; i < Q; ++i)
                ma[i] = m[i];
            fa = dynamics::MomentTransform<Lattice>::to_populations(ma);
            for (int i = 0; i < Q; ++i)
                f[i] = fa[i];
        }
        OPENCAL_HOST_DEV static void equilibrium(core::real_t rho, const core::real_t u[],
                                                 core::real_t m_eq[])
        {
            core::real_t jx = rho * u[0], jy = rho * u[1], j2 = (jx * jx + jy * jy) / rho;
            m_eq[0] = rho;
            m_eq[1] = -2 * rho + 3 * j2;
            m_eq[2] = rho - 3 * j2;
            m_eq[3] = jx;
            m_eq[4] = -jx;
            m_eq[5] = jy;
            m_eq[6] = -jy;
            m_eq[7] = (jx * jx - jy * jy) / rho;
            m_eq[8] = jx * jy / rho;
        }
        OPENCAL_HOST_DEV static param_type make_default_params(core::real_t omega)
        {
            // Lallemand & Luo (2000) 的标准 MRT 松弛率:
            // s_nu = omega (剪切松弛率)
            // s_q(s_nu) = 8*(2-s_nu)/(8-s_nu)  (三阶矩松弛率)
            auto s_q = [](core::real_t sn) -> core::real_t
            { return core::real_t(8) * (core::real_t(2) - sn) / (core::real_t(8) - sn); };
            param_type p{};
            p.s[0] = 0;                  // ρ — conserved
            p.s[1] = core::real_t(1.19); // e   (energy)
            p.s[2] = core::real_t(1.4);  // ε   (energy squared)
            p.s[3] = 0;                  // jx  — conserved (momentum)
            p.s[4] = s_q(omega);         // qx  (energy flux)
            p.s[5] = 0;                  // jy  — conserved (momentum)
            p.s[6] = s_q(omega);         // qy  (energy flux)
            p.s[7] = omega;              // pxx (shear)
            p.s[8] = omega;              // pxy (shear)
            return p;
        }
        OPENCAL_HOST_DEV static void relax_moments(const core::real_t m[],
                                                   const core::real_t m_eq[], const param_type &p,
                                                   core::real_t m_out[])
        {
            for (int k = 0; k < Q; ++k)
                m_out[k] = m[k] - p.s[k] * (m[k] - m_eq[k]);
        }
        OPENCAL_HOST_DEV static void relax(const core::real_t m[], core::real_t rho,
                                           const core::real_t u[], const core::real_t force[],
                                           const param_type &params, core::real_t m_out[],
                                           core::Index idx, const ChannelStorage *channels)
        {
            default_relax<MrtTransform, Lattice>(m, rho, u, force, params, m_out, idx, channels);
        }
        OPENCAL_HOST_DEV static core::real_t get_shear_tau(const param_type &p)
        {
            return 1.0 / p.s[7];
        }
        OPENCAL_HOST_DEV static void modify_shear_params(param_type &p, core::real_t te)
        {
            p.s[7] = p.s[8] = 1.0 / te;
        }
        /// Momentum is a conserved moment, so a shifted equilibrium does not move
        /// it; the source has to carry the whole force.
        OPENCAL_HOST_DEV static core::real_t source_momentum_omega(const param_type &)
        {
            return core::real_t(0);
        }
    };

    // ── D3Q19/D3Q27 通用 (包装现有 MomentTransform) ────────────────────
    template <typename Lat> struct MrtTransform
    {
        using Lattice = Lat;
        using param_type = backend::DeviceMrtParams;
        static constexpr bool is_velocity_dependent = false;
        static constexpr int Q = Lattice::Q;

        OPENCAL_HOST_DEV static void to_moments(const core::real_t f[], core::real_t m[])
        {
            std::array<core::real_t, Q> fa, ma;
            for (int i = 0; i < Q; ++i)
                fa[i] = f[i];
            ma = dynamics::MomentTransform<Lattice>::to_moments(fa);
            for (int i = 0; i < Q; ++i)
                m[i] = ma[i];
        }
        OPENCAL_HOST_DEV static void to_populations(const core::real_t m[], core::real_t f[])
        {
            std::array<core::real_t, Q> ma, fa;
            for (int i = 0; i < Q; ++i)
                ma[i] = m[i];
            fa = dynamics::MomentTransform<Lattice>::to_populations(ma);
            for (int i = 0; i < Q; ++i)
                f[i] = fa[i];
        }
        OPENCAL_HOST_DEV static void equilibrium(core::real_t rho, const core::real_t u[],
                                                 core::real_t m_eq[])
        {
            core::real_t jx = rho * u[0], jy = rho * u[1];
            std::array<core::real_t, Q> meq;
            if constexpr (Lattice::D == 2)
                meq = dynamics::MomentTransform<Lattice>::equilibrium(rho, jx, jy);
            else
            {
                core::real_t jz = rho * u[2];
                meq = dynamics::MomentTransform<Lattice>::equilibrium(rho, jx, jy, jz);
            }
            for (int i = 0; i < Q; ++i)
                m_eq[i] = meq[i];
        }
        OPENCAL_HOST_DEV static param_type make_default_params(core::real_t omega)
        {
            // Lallemand & Luo (2000) 参数化, 覆盖所有矩
            // (s=0 → 保留; s~=1 → 完全松弛至平衡态)
            auto s_q = [](core::real_t sn) -> core::real_t
            { return core::real_t(8) * (core::real_t(2) - sn) / (core::real_t(8) - sn); };
            param_type p{};
            constexpr int Q = Lattice::Q;

            // 基础矩 (0..8): 与 simulation.cpp MRT 初始化完全一致
            p.s[0] = 0;                  // ρ — conserved
            p.s[1] = core::real_t(1.19); // e   (energy)
            p.s[2] = core::real_t(1.4);  // ε   (energy squared)
            if constexpr (Q >= 19)
            {
                p.s[3] = 0;          // jx  — conserved
                p.s[4] = s_q(omega); // qx  (energy flux)
                p.s[5] = 0;          // jy  — conserved
                p.s[6] = s_q(omega); // qy  (energy flux)
                p.s[7] = 0;          // jz  — conserved
                p.s[8] = s_q(omega); // qz  (energy flux)
                // 剪切矩: 应力张量无迹分量 (D3Q19: 9..13, D3Q27: 9..15)
                int shear_end = (Q == 19) ? 13 : 15;
                for (int k = 9; k <= shear_end; ++k)
                    p.s[k] = omega;
                // 高阶矩: 合理的松弛率 (接近 1 但不为 0)
                for (int k = shear_end + 1; k < Q; ++k)
                    p.s[k] = s_q(omega);
            }
            else
            {
                // Q=7 (D3Q7) 或 Q=5 (D2Q5): 少量矩
                for (int k = 1; k < Q; ++k)
                    p.s[k] = omega;
            }
            return p;
        }
        OPENCAL_HOST_DEV static void relax_moments(const core::real_t m[],
                                                   const core::real_t m_eq[], const param_type &p,
                                                   core::real_t m_out[])
        {
            for (int k = 0; k < Q; ++k)
                m_out[k] = m[k] - p.s[k] * (m[k] - m_eq[k]);
        }
        OPENCAL_HOST_DEV static void relax(const core::real_t m[], core::real_t rho,
                                           const core::real_t u[], const core::real_t force[],
                                           const param_type &params, core::real_t m_out[],
                                           core::Index idx, const ChannelStorage *channels)
        {
            default_relax<MrtTransform, Lattice>(m, rho, u, force, params, m_out, idx, channels);
        }
        OPENCAL_HOST_DEV static core::real_t get_shear_tau(const param_type &p)
        {
            return 1.0 / p.s[9];
        }
        OPENCAL_HOST_DEV static void modify_shear_params(param_type &p, core::real_t te)
        {
            int end = (Q == 19) ? 13 : 15;
            for (int k = 9; k <= end; ++k)
                p.s[k] = 1.0 / te;
        }
        /// Momentum is a conserved moment, so a shifted equilibrium does not move
        /// it; the source has to carry the whole force.
        OPENCAL_HOST_DEV static core::real_t source_momentum_omega(const param_type &)
        {
            return core::real_t(0);
        }
    };

} // namespace opencal::dynamics
