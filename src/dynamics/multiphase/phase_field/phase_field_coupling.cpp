#include <OpenCAL/dynamics/multiphase/phase_field/phase_field_coupling.hpp>
#include <OpenCAL/domain/block.hpp>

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
    core::real_t gravity, int gravity_dir,
    core::real_t mobility, bool consistent_flux)
    : phi_(order_parameter)
    , pf_force_(pf_force)
    , fluid_macro_(fluid_macro)
    , fluid_force_(fluid_force)
    , fluid_nodes_(fluid_nodes.begin(), fluid_nodes.end())
    , chem_(chem)
    , rho_A_(rho_A), rho_B_(rho_B)
    , phi_A_(phi_A), phi_B_(phi_B)
    , gravity_(gravity), gravity_dir_(gravity_dir)
    , mobility_(mobility)
    , consistent_flux_(consistent_flux)
    , nx_(order_parameter.nx()), ny_(order_parameter.ny()), nz_(order_parameter.nz())
    , per_x_(order_parameter.per_x()), per_y_(order_parameter.per_y()), per_z_(order_parameter.per_z())
{
    m_phi_c_.resize(order_parameter.num_nodes());
}

template <typename Lattice>
core::Index PhaseFieldCoupling<Lattice>::neighbor_index(core::Index idx, int i) const
{
    constexpr int D = Lattice::D;

    // Flat index -> (x, y, z)
    int x = static_cast<int>(idx % nx_);
    int y = static_cast<int>((idx / nx_) % ny_);
    int z = static_cast<int>(idx / (nx_ * ny_));

    // Add lattice velocity
    x += Lattice::c_at(i, 0);
    if constexpr (D >= 2) y += Lattice::c_at(i, 1);
    if constexpr (D >= 3) z += Lattice::c_at(i, 2);

    // Boundary handling: clamp to domain or wrap
    if (per_x_) {
        x = domain::BlockDomain::wrap_coord(x, static_cast<int>(nx_));
    } else {
        if (x < 0) x = 0;
        else if (x >= static_cast<int>(nx_)) x = static_cast<int>(nx_) - 1;
    }

    if constexpr (D >= 2) {
        if (per_y_) {
            y = domain::BlockDomain::wrap_coord(y, static_cast<int>(ny_));
        } else {
            if (y < 0) y = 0;
            else if (y >= static_cast<int>(ny_)) y = static_cast<int>(ny_) - 1;
        }
    }

    if constexpr (D >= 3) {
        if (per_z_) {
            z = domain::BlockDomain::wrap_coord(z, static_cast<int>(nz_));
        } else {
            if (z < 0) z = 0;
            else if (z >= static_cast<int>(nz_)) z = static_cast<int>(nz_) - 1;
        }
    }

    return static_cast<core::Index>(z) * (nx_ * ny_) + static_cast<core::Index>(y) * nx_ + static_cast<core::Index>(x);
}

template <typename Lattice>
void PhaseFieldCoupling<Lattice>::execute(int /*current_parity*/, core::Index /*step*/)
{
    constexpr int D = Lattice::D;
    core::real_t inv_range = core::real_t(1) / (phi_B_ - phi_A_);

    // --- Common Allen-Cahn parameters ---
    // sqrt(2*beta/kappa) and the phi bounds are used both in the
    // consistent-flux D(phi) precomputation and in the lambda*n pf_force path.
    core::real_t sqrt_2beta_kappa = std::sqrt(core::real_t(2) * chem_.beta / chem_.kappa);
    core::real_t min_phi = std::min(phi_A_, phi_B_);
    core::real_t max_phi = std::max(phi_A_, phi_B_);

    // ========================================================================
    // Consistent-flux precomputation:  m^(phi C) = -(drho/dphi) * M * D(phi)
    // ========================================================================
    if (consistent_flux_) {
        core::real_t drho_dphi = 0.0;
        if (std::abs(phi_B_ - phi_A_) > 1e-12) {
            drho_dphi = (rho_A_ - rho_B_) / (phi_A_ - phi_B_);
        }
        core::real_t inv_cs2 = core::real_t(1) / Lattice::cs_sq;

        std::fill(m_phi_c_.begin(), m_phi_c_.end(), core::Vector<core::real_t, 3>{});

        core::Index total_nodes = phi_.num_nodes();
        for (core::Index idx = 0; idx < total_nodes; ++idx) {
            core::real_t phi_local = phi_(idx);

            core::real_t grad[D] = {};
            for (int i = 0; i < Lattice::Q; ++i) {
                core::Index neighbor = neighbor_index(idx, i);
                core::real_t phi_n = phi_(neighbor);
                core::real_t w_i = Lattice::w_at(i);
                for (int d = 0; d < D; ++d) {
                    grad[d] += w_i * phi_n * static_cast<core::real_t>(Lattice::c_at(i, d));
                }
            }
            for (int d = 0; d < D; ++d) grad[d] *= inv_cs2;

            core::real_t grad_norm_sq = 0;
            for (int d = 0; d < D; ++d) grad_norm_sq += grad[d] * grad[d];
            core::real_t grad_norm_reg = std::sqrt(grad_norm_sq + 1e-4);

            core::Vector<core::real_t, 3> D_phi{};
            core::real_t lambda = 0;
            if (phi_local >= min_phi && phi_local <= max_phi) {
                lambda = sqrt_2beta_kappa * (phi_local - min_phi) * (max_phi - phi_local);
            }
            core::real_t factor = core::real_t(1.0) - lambda / grad_norm_reg;
            for (int d = 0; d < D; ++d) {
                D_phi[d] = factor * grad[d];
            }

            for (int d = 0; d < D; ++d) {
                m_phi_c_[idx][d] = -drho_dphi * mobility_ * D_phi[d];
            }
        }
    }

    // ========================================================================
    // Main coupling loop (fluid nodes only)
    // ========================================================================
    for (core::Index idx : fluid_nodes_) {
        // 1) Read current phi
        core::real_t phi_local = phi_(idx);

        // 2) Compute Laplacian and gradient (isotropic discrete stencil)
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

        laplacian *= core::real_t(2) / Lattice::cs_sq;
        for (int d = 0; d < D; ++d) grad[d] *= inv_cs2;

        // 3) Chemical potential: mu = df/dphi - kappa * laplacian
        core::real_t mu = chem_.compute(phi_local, laplacian);

        // 4) Allen-Cahn sharpening vector: lambda * n
        //    lambda = sqrt(2*beta/kappa) * (phi-phi_A)*(phi_B-phi)   [for phi in bounds]
        //    n = grad(phi) / |grad(phi)|
        //    Stored in pf_force (consumed by ChemicalPotentialSource).
        core::real_t grad_norm_sq = 0;
        for (int d = 0; d < D; ++d) grad_norm_sq += grad[d] * grad[d];
        core::real_t grad_norm_reg = std::sqrt(grad_norm_sq + 1e-8);
        core::real_t lambda = 0;
        if (phi_local >= min_phi && phi_local <= max_phi) {
            lambda = sqrt_2beta_kappa * (phi_local - min_phi) * (max_phi - phi_local);
        }
        core::Vector<core::real_t, 3> lambda_n{};
        for (int d = 0; d < D; ++d) {
            lambda_n[d] = lambda * grad[d] / grad_norm_reg;
        }
        pf_force_.set_force(idx, lambda_n);

        // 5) Density interpolation: rho(phi) = rho_A + (rho_B-rho_A)*(phi-phi_A)/(phi_B-phi_A)
        core::real_t rho = rho_A_ + (rho_B_ - rho_A_) * (phi_local - phi_A_) * inv_range;
        fluid_macro_.rho(idx) = rho;

        // 6) Surface tension force: F_s = mu * grad(phi)
        core::Vector<core::real_t, 3> F{};
        for (int d = 0; d < D; ++d)
            F[d] = mu * grad[d];

        // 7) Gravity: F[gravity_dir] += rho * gravity
        F[gravity_dir_] += rho * gravity_;

        // 8) Consistent momentum correction (Korteweg stress) if enabled
        if (consistent_flux_) {
            core::real_t F_p[D] = {};
            for (int i = 0; i < Lattice::Q; ++i) {
                core::Index neighbor = neighbor_index(idx, i);
                core::real_t w_i = Lattice::w_at(i);

                core::real_t m_dot_c = 0;
                for (int k = 0; k < D; ++k) {
                    m_dot_c += m_phi_c_[neighbor][k] * static_cast<core::real_t>(Lattice::c_at(i, k));
                }

                core::real_t u_n[D] = {};
                u_n[0] = fluid_macro_.ux(neighbor);
                if constexpr (D >= 2) u_n[1] = fluid_macro_.uy(neighbor);
                if constexpr (D >= 3) u_n[2] = fluid_macro_.uz(neighbor);

                for (int d = 0; d < D; ++d) {
                    F_p[d] -= w_i * m_dot_c * u_n[d];
                }
            }
            for (int d = 0; d < D; ++d) {
                F_p[d] /= Lattice::cs_sq;
                F[d] += F_p[d];
            }
        }

        // 9) Write F_s + gravity (+ consistent correction) to fluid ForceView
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
