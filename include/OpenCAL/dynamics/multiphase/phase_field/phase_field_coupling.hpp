#pragma once
// ============================================================================
//  phase_field_coupling.hpp — 相场 → NS 耦合预碰撞扫掠
// ============================================================================
//
//  实现 Zhan, Chai, Shi (2022) 的相场两相流耦合:
//
//  对于每个流体节点:
//    1. 读 φ → 计算 ∇²φ, ∇φ, μ = df/dφ − κ∇²φ
//    2. 写 μ 到序参数 ForceView (force[0]=μ), 供 PhaseField AddSource 消费
//    3. 写 ρ(φ) = ρ_A + (ρ_B−ρ_A)*(φ−φ_A)/(φ_B−φ_A) 到流体 MacroView
//    4. 写 F_s = μ∇φ + ρ·gravity 到流体 ForceView
//
//  注册为 scheduler 预碰撞扫掠 (Phase A), 在 ForceView::clear() 之后运行。
//
//  参考: BoussinesqForce (boussinesq_coupling.hpp) 的注册模式。
// ============================================================================

#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/force_field.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/dynamics/multiphase/phase_field/chemical_potential.hpp>
#include <OpenCAL/interfaces/ISweep.hpp>
#include <OpenCAL/representation/pdf/view.hpp>

#include <vector>

namespace opencal::dynamics::phase_field
{

    template <typename Lattice> class PhaseFieldCoupling : public core::ISweep
    {
      public:
        /// @param order_parameter  输入: 相场序参数 φ
        /// @param pf_force         输出: 序参数分布 ForceView (force[0]=μ)
        /// @param fluid_macro      输出: 流体 MacroView (写 ρ(φ))
        /// @param fluid_force      输出: 流体 ForceView (写 F_s+gravity)
        /// @param fluid_nodes      流体节点列表
        /// @param chem             化学势计算工具
        /// @param rho_A, rho_B     流体 A/B 密度
        /// @param phi_A, phi_B     序参数 A/B 值
        /// @param gravity          重力加速度向量 [gx, gy, gz]
        /// @param equation         "AllenCahn" or "CahnHilliard"
        PhaseFieldCoupling(const opencal::representation::pdf::ScalarView &order_parameter,
                           domain::ForceView &pf_force,
                           opencal::representation::pdf::MacroView &fluid_macro,
                           domain::ForceView &fluid_force,
                           core::span<const core::Index> fluid_nodes,
                           const ChemicalPotential<Lattice> &chem, core::real_t rho_A,
                           core::real_t rho_B, core::real_t phi_A, core::real_t phi_B,
                           core::Vector<core::real_t, 3> gravity = {0, 0, 0},
                           core::real_t mobility = 0.1, bool consistent_flux = false,
                           const std::string &equation = "AllenCahn");

        void execute(int current_parity, core::Index step) override;

        // --- Accessors ---
        void set_gravity(const core::Vector<core::real_t, 3> &g)
        {
            gravity_ = g;
        }

        /// Raw pointer access for ChannelStorage registration (ZCS mode).
        /// Returns nullptr if the component index is out of range.
        const core::real_t *m_phi_c_data(int d) const
        {
            switch (d)
            {
            case 0:
                return m_phi_c_x_.empty() ? nullptr : m_phi_c_x_.data();
            case 1:
                return m_phi_c_y_.empty() ? nullptr : m_phi_c_y_.data();
            case 2:
                return m_phi_c_z_.empty() ? nullptr : m_phi_c_z_.data();
            default:
                return nullptr;
            }
        }
        const core::real_t *grad_rho_data(int d) const
        {
            switch (d)
            {
            case 0:
                return grad_rho_x_.empty() ? nullptr : grad_rho_x_.data();
            case 1:
                return grad_rho_y_.empty() ? nullptr : grad_rho_y_.data();
            case 2:
                return grad_rho_z_.empty() ? nullptr : grad_rho_z_.data();
            default:
                return nullptr;
            }
        }
        /// ∇μ component accessors (for Cahn-Hilliard).
        const core::real_t *grad_mu_data(int d) const
        {
            switch (d)
            {
            case 0:
                return grad_mu_x_.empty() ? nullptr : grad_mu_x_.data();
            case 1:
                return grad_mu_y_.empty() ? nullptr : grad_mu_y_.data();
            case 2:
                return grad_mu_z_.empty() ? nullptr : grad_mu_z_.data();
            default:
                return nullptr;
            }
        }

      private:
        const opencal::representation::pdf::ScalarView &phi_;
        domain::ForceView &pf_force_;
        opencal::representation::pdf::MacroView &fluid_macro_;
        domain::ForceView &fluid_force_;
        std::vector<core::Index> fluid_nodes_;
        ChemicalPotential<Lattice> chem_;
        core::real_t rho_A_, rho_B_;
        core::real_t phi_A_, phi_B_;
        core::Vector<core::real_t, 3> gravity_{0, 0, 0};
        core::real_t mobility_;
        bool consistent_flux_;
        std::string equation_;      // "AllenCahn" or "CahnHilliard"
        core::real_t rho_mean_ = 0; // (ρ_A+ρ_B)/2 for RTI gravity offset

        // Per-node m^(φC) storage (SoA layout for ChannelStorage)
        std::vector<core::real_t> m_phi_c_x_;
        std::vector<core::real_t> m_phi_c_y_;
        std::vector<core::real_t> m_phi_c_z_;

        // Per-node ∇ρ storage (SoA layout for ChannelStorage)
        std::vector<core::real_t> grad_rho_x_;
        std::vector<core::real_t> grad_rho_y_;
        std::vector<core::real_t> grad_rho_z_;

        // Per-node ∇μ storage (SoA layout for ChannelStorage, Cahn-Hilliard)
        std::vector<core::real_t> grad_mu_x_;
        std::vector<core::real_t> grad_mu_y_;
        std::vector<core::real_t> grad_mu_z_;

        // Deprecated AoS m^(φC) — kept for consistent_flux_ computation
        std::vector<core::Vector<core::real_t, 3>> m_phi_c_;

        // 序参数视图对应的网格几何（含周期口径）
        domain::GridGeometry geometry_;

        /// 邻居索引：沿 lattice 方向 i 的一步邻点，非周期轴越界夹到域端点。
        core::Index neighbor_index(core::Index idx, int i) const;
    };

} // namespace opencal::dynamics::phase_field
