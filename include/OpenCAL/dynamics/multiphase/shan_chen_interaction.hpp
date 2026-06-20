#pragma once
// ============================================================================
//  shan_chen_interaction.hpp — Shan-Chen 伪势相互作用力
// ============================================================================
//
//  F_int(x) = −G · ψ(ρ(x)) · Σ_i w_i · ψ(ρ(x + c_i)) · c_i
//
//  其中 ψ(ρ) 由状态方程 (EOS) 定义。
//
//  使用方式:
//    ComposedDynamics<D2Q9, AddForce<Bgk, Guo>,
//        ShanChenInteraction<D2Q9, CarnahanStarlingEOS>>
//
//  参考: Shan & Chen (1993), Phys. Rev. E 47, 1815.
// ============================================================================

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/domain/field_view.hpp>

namespace opencal::dynamics {

template <typename Lattice, typename EOS>
struct ShanChenInteraction {
    core::real_t G;           // 相互作用强度 (负值 = 吸引, 典型 −3 ∼ −6)
    core::real_t wall_psi;    // 壁面伪势值 (用于润湿边界, 默认 0)
    EOS eos;

    ShanChenInteraction() : G(-3.0), wall_psi(0), eos{} {}
    ShanChenInteraction(core::real_t G_, EOS eos_ = {})
        : G(G_), wall_psi(0), eos(eos_) {}

    /// 逐节点计算 Shan-Chen 相互作用力
    void compute_node_force(
        domain::PdfView<Lattice>& pdfs,
        domain::ForceView& force_view,
        core::Index idx) const
    {
        constexpr int Q = Lattice::Q;
        constexpr int D = Lattice::D;

        // 当前节点的 ρ 和 ψ
        core::real_t rho_center = pdfs.compute_rho(idx);
        core::real_t psi_center = eos.psi(rho_center, std::abs(G));

        // 遍历邻居方向, 累积 F_int
        core::Vector<core::real_t, D> F{};
        for (int i = 0; i < Q; ++i) {
            core::Index neighbor = pdfs.neighbor_index(idx, i);
            core::real_t rho_neighbor = pdfs.compute_rho(neighbor);
            core::real_t psi_neighbor = eos.psi(rho_neighbor, std::abs(G));
            core::real_t weight = Lattice::w_at(i);
            for (int d = 0; d < D; ++d) {
                F[d] += weight * psi_neighbor
                      * static_cast<core::real_t>(Lattice::c_at(i, d));
            }
        }
        for (int d = 0; d < D; ++d) {
            F[d] *= -G * psi_center;
        }

        // 写入 ForceView (累加到已有体积力)
        force_view.add(idx, F);
    }
};

} // namespace opencal::dynamics
