#pragma once
// ============================================================================
//  free_energy_interaction.hpp — 自由能模型相互作用力
// ============================================================================
//
//  Ginzburg-Landau 双阱自由能:
//    f(ρ) = β·(ρ − ρ_v)²·(ρ − ρ_l)²
//    μ = df/dρ = 2β·(ρ − ρ_v)·(ρ − ρ_l)·(2ρ − ρ_v − ρ_l)
//
//  化学势驱动的力:
//    F = −ρ·∇μ',  其中 μ' = μ − κ·∇²ρ
//
//  使用方式:
//    ComposedDynamics<D2Q9, AddForce<Bgk, Guo>,
//        FreeEnergyInteraction<D2Q9>>
//
//  参考: Swift et al. (1996), Phys. Rev. E 54, 5041.
// ============================================================================

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/domain/field_view.hpp>

namespace opencal::dynamics {

template <typename Lattice>
struct FreeEnergyInteraction {
    core::real_t beta;    // 界面能系数 (越大 → 界面越薄, 张力越大)
    core::real_t rho_v;   // 气态平衡密度
    core::real_t rho_l;   // 液态平衡密度
    core::real_t kappa;   // 梯度能系数 (控制界面厚度)

    FreeEnergyInteraction()
        : beta(1.0), rho_v(0.05), rho_l(1.95), kappa(0.02) {}
    FreeEnergyInteraction(core::real_t b, core::real_t rv, core::real_t rl, core::real_t k)
        : beta(b), rho_v(rv), rho_l(rl), kappa(k) {}

    /// 化学势: μ = df/dρ (双阱自由能解析导数)
    core::real_t chemical_potential(core::real_t rho) const
    {
        core::real_t dr_v = rho - rho_v;
        core::real_t dr_l = rho - rho_l;
        core::real_t sum  = rho_v + rho_l;
        return core::real_t(2) * beta * dr_v * dr_l
             * (core::real_t(2) * rho - sum);
    }

    /// 逐节点计算自由能相互作用力
    void compute_node_force(
        domain::PdfView<Lattice>& pdfs,
        domain::ForceView& force_view,
        core::Index idx) const
    {
        constexpr int D = Lattice::D;

        // 局部化学势 μ₀
        core::real_t rho   = pdfs.compute_rho(idx);
        core::real_t mu_0  = chemical_potential(rho);

        // ∇²ρ 通过各向同性离散计算: ∇²ρ ≈ 2·cs²·Σ w_i (ρ(x+c_i) − ρ(x))
        core::real_t cs_sq  = Lattice::cs_sq;
        core::real_t laplacian = 0;
        for (int i = 0; i < Lattice::Q; ++i) {
            core::Index neighbor = pdfs.neighbor_index(idx, i);
            core::real_t rho_n   = pdfs.compute_rho(neighbor);
            laplacian += Lattice::w_at(i) * (rho_n - rho);
        }
        laplacian *= core::real_t(2) * cs_sq;

        // μ' = μ₀ − κ·∇²ρ
        core::real_t mu = mu_0 - kappa * laplacian;

        // ∇μ 通过各向同性离散: ∇μ ≈ cs²/cs² · Σ w_i·μ(x+c_i)·c_i / cs²
        //              = (1/cs²) · Σ w_i·μ(x+c_i)·c_i
        core::real_t inv_cs2 = core::real_t(1) / cs_sq;
        core::Vector<core::real_t, D> grad_mu{};
        for (int i = 0; i < Lattice::Q; ++i) {
            core::Index neighbor = pdfs.neighbor_index(idx, i);
            core::real_t rho_n   = pdfs.compute_rho(neighbor);
            core::real_t mu_n    = chemical_potential(rho_n);
            core::real_t w_i     = Lattice::w_at(i);
            for (int d = 0; d < D; ++d) {
                grad_mu[d] += w_i * mu_n
                           * static_cast<core::real_t>(Lattice::c_at(i, d));
            }
        }
        for (int d = 0; d < D; ++d) {
            grad_mu[d] *= inv_cs2;
        }

        // F = −ρ·∇μ
        core::Vector<core::real_t, D> F{};
        for (int d = 0; d < D; ++d) {
            F[d] = -rho * grad_mu[d];
        }

        force_view.add(idx, F);
    }
};

} // namespace opencal::dynamics
