#include <OpenCAL/dynamics/multiphase/phase_field/phase_field_coupling.hpp>

namespace opencal::dynamics::phase_field {

namespace core = ::opencal::core;
using core::real_t;
using core::Index;

template <typename Lattice>
PhaseFieldCoupling<Lattice>::PhaseFieldCoupling(
    const domain::ScalarView& order_parameter,
    domain::ForceView& pf_force,
    domain::MacroView& fluid_macro,
    domain::ForceView& fluid_force,
    core::span<const core::Index> fluid_nodes,
    const ChemicalPotential<Lattice>& chem,
    core::real_t rho_A, core::real_t rho_B,
    core::real_t phi_A, core::real_t phi_B,
    core::real_t gravity, int gravity_dir)
    : phi_(order_parameter)
    , pf_force_(pf_force)
    , fluid_macro_(fluid_macro)
    , fluid_force_(fluid_force)
    , fluid_nodes_(fluid_nodes.begin(), fluid_nodes.end())
    , chem_(chem)
    , rho_A_(rho_A), rho_B_(rho_B)
    , phi_A_(phi_A), phi_B_(phi_B)
    , gravity_(gravity), gravity_dir_(gravity_dir)
    , nx_(order_parameter.nx()), ny_(order_parameter.ny()), nz_(order_parameter.nz())
    , per_x_(order_parameter.per_x()), per_y_(order_parameter.per_y()), per_z_(order_parameter.per_z())
{}

template <typename Lattice>
core::Index PhaseFieldCoupling<Lattice>::neighbor_index(core::Index idx, int i) const
{
    constexpr int D = Lattice::D;

    // Flat index → (x, y, z)
    core::Index x = idx % nx_;
    core::Index y = (idx / nx_) % ny_;
    core::Index z = idx / (nx_ * ny_);

    // Add lattice velocity
    x += static_cast<core::Index>(Lattice::c_at(i, 0));
    if constexpr (D >= 2) y += static_cast<core::Index>(Lattice::c_at(i, 1));
    if constexpr (D >= 3) z += static_cast<core::Index>(Lattice::c_at(i, 2));

    // Boundary handling: clamp to domain (non-periodic → assume wall)
    // For periodic directions, wrap
    if (per_x_) {
        if (x >= nx_) x -= nx_;
        // Note: Lattice velocities are ±1 at most for reduced lattices,
        // so x can't underflow past 0 wrap-around.
    } else {
        if (x >= nx_) x = nx_ - 1;  // clamp: reuse boundary node
    }

    if constexpr (D >= 2) {
        if (per_y_) {
            if (y >= ny_) y -= ny_;
        } else {
            if (y >= ny_) y = ny_ - 1;
        }
    }

    if constexpr (D >= 3) {
        if (per_z_) {
            if (z >= nz_) z -= nz_;
        } else {
            if (z >= nz_) z = nz_ - 1;
        }
    }

    return z * (nx_ * ny_) + y * nx_ + x;
}

template <typename Lattice>
void PhaseFieldCoupling<Lattice>::execute(int /*current_parity*/, core::Index /*step*/)
{
    constexpr int D = Lattice::D;
    core::real_t inv_range = core::real_t(1) / (phi_B_ - phi_A_);

    for (core::Index idx : fluid_nodes_) {
        // 1) 读取当前 φ
        core::real_t phi_local = phi_(idx);

        // 2) 计算 ∇²φ 和 ∇φ (各向同性离散)
        core::real_t laplacian = 0;
        core::real_t grad[D] = {};
        core::real_t inv_cs2 = core::real_t(1) / Lattice::cs_sq;

        for (int i = 0; i < Lattice::Q; ++i) {
            core::Index neighbor = neighbor_index(idx, i);
            core::real_t phi_n = phi_(neighbor);
            core::real_t w_i = Lattice::w_at(i);

            // Laplacian contribution
            laplacian += w_i * (phi_n - phi_local);

            // Gradient contribution
            for (int d = 0; d < D; ++d) {
                grad[d] += w_i * phi_n
                         * static_cast<core::real_t>(Lattice::c_at(i, d));
            }
        }

        laplacian *= core::real_t(2) * Lattice::cs_sq;
        for (int d = 0; d < D; ++d) grad[d] *= inv_cs2;

        // 3) 化学势 μ = df/dφ − κ∇²φ
        core::real_t mu = chem_.compute(phi_local, laplacian);

        // 4) 写 μ 到序参数 ForceView (force[0] = μ)
        pf_force_.set_fx(idx, mu);

        // 5) 密度插值: ρ(φ) = ρ_A + (ρ_B−ρ_A)*(φ−φ_A)/(φ_B−φ_A)
        core::real_t rho = rho_A_ + (rho_B_ - rho_A_) * (phi_local - phi_A_) * inv_range;
        fluid_macro_.rho(idx) = rho;

        // 6) 表面张力力: F_s = μ∇φ
        core::Vector<core::real_t, 3> F{};
        for (int d = 0; d < D; ++d)
            F[d] = mu * grad[d];

        // 7) 加重力: F[gravity_dir] += ρ * gravity
        F[gravity_dir_] += rho * gravity_;

        // 8) 写 F_s + gravity 到流体 ForceView
        fluid_force_.set_force(idx, F);
    }
}

} // namespace opencal::dynamics::phase_field

// Explicit template instantiations — MUST be outside the phase_field namespace
#include <OpenCAL/core/lattice/D2Q5.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q7.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>

template class opencal::dynamics::phase_field::PhaseFieldCoupling<opencal::core::lattice::D2Q5>;
template class opencal::dynamics::phase_field::PhaseFieldCoupling<opencal::core::lattice::D2Q9>;
template class opencal::dynamics::phase_field::PhaseFieldCoupling<opencal::core::lattice::D3Q7>;
template class opencal::dynamics::phase_field::PhaseFieldCoupling<opencal::core::lattice::D3Q19>;
template class opencal::dynamics::phase_field::PhaseFieldCoupling<opencal::core::lattice::D3Q27>;
