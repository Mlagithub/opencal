#include <OpenCAL/dynamics/multiphase/phase_field/phase_field_coupling.hpp>

#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/io/logger.hpp>

#include <algorithm>

namespace opencal::dynamics::phase_field
{

    namespace core = ::opencal::core;
    using core::Index;
    using core::real_t;

    namespace
    {
        constexpr real_t kPhaseDifferenceEpsilon = real_t(1e-12);
        constexpr real_t kConsistentGradientRegularization = real_t(1e-4);
        constexpr real_t kGradientRegularization = real_t(1e-8);
    } // namespace

    template <typename Lattice>
    PhaseFieldCoupling<Lattice>::PhaseFieldCoupling(
        const opencal::representation::pdf::ScalarView &order_parameter,
        domain::ForceView &pf_force, opencal::representation::pdf::MacroView &fluid_macro,
        domain::ForceView &fluid_force, core::span<const core::Index> fluid_nodes,
        const ChemicalPotential<Lattice> &chem, core::real_t rho_A, core::real_t rho_B,
        core::real_t phi_A, core::real_t phi_B, core::Vector<core::real_t, 3> gravity,
        core::real_t mobility, bool consistent_flux, const std::string &equation)
        : phi_(order_parameter), pf_force_(pf_force), fluid_macro_(fluid_macro),
          fluid_force_(fluid_force), fluid_nodes_(fluid_nodes.begin(), fluid_nodes.end()),
          chem_(chem), rho_A_(rho_A), rho_B_(rho_B), phi_A_(phi_A), phi_B_(phi_B),
          gravity_(gravity), mobility_(mobility), consistent_flux_(consistent_flux),
          equation_(equation), rho_mean_((rho_A + rho_B) / core::real_t(2)),
          geometry_(order_parameter.nx(), order_parameter.ny(), order_parameter.nz(),
                    order_parameter.per_x(), order_parameter.per_y(), order_parameter.per_z())
    {
        core::Index n = order_parameter.num_nodes();
        m_phi_c_.resize(n);
        m_phi_c_x_.resize(n);
        m_phi_c_y_.resize(n);
        m_phi_c_z_.resize(n);
        grad_rho_x_.resize(n);
        grad_rho_y_.resize(n);
        grad_rho_z_.resize(n);
        if (equation_ == "CahnHilliard")
        {
            grad_mu_x_.resize(n);
            grad_mu_y_.resize(n);
            grad_mu_z_.resize(n);
        }
    }

    template <typename Lattice>
    core::Index PhaseFieldCoupling<Lattice>::neighbor_index(core::Index idx, int i) const
    {
        return geometry_.clamped_neighbor_index<Lattice>(idx, i);
    }

    // NOLINTBEGIN(readability-function-size)
    template <typename Lattice>
    void PhaseFieldCoupling<Lattice>::execute(int /*current_parity*/, core::Index /*step*/)
    {
        constexpr int D = Lattice::D; // NOLINT(readability-identifier-length)
        core::real_t inv_range = core::real_t(1) / (phi_B_ - phi_A_);

        // --- Common Allen-Cahn parameters ---
        // ZCS (2022) Eq. (45-46): free energy f_s = β·(φ²-1)²
        //   Equilibrium interface width: W_eq = 2/C where C = sqrt(2β/κ)
        //   → W_eq = sqrt(2κ/β)   [matches phasefield.hpp tanh init formula]
        //   This ensures the sharpening flux matches the diffusion flux at equilibrium.
        core::real_t sqrt_2beta_kappa = std::sqrt(core::real_t(2) * chem_.beta / chem_.kappa);
        core::real_t min_phi = std::min(phi_A_, phi_B_);
        core::real_t max_phi = std::max(phi_A_, phi_B_);

        // ========================================================================
        // Consistent-flux precomputation:  m^(phi C) = -(drho/dphi) * M * D(phi)
        // ========================================================================
        if (consistent_flux_)
        {
            core::real_t drho_dphi = 0.0;
            if (std::abs(phi_B_ - phi_A_) > kPhaseDifferenceEpsilon)
            {
                drho_dphi = (rho_A_ - rho_B_) / (phi_A_ - phi_B_);
            }
            core::real_t inv_cs2 = core::real_t(1) / Lattice::cs_sq;

            std::fill(m_phi_c_.begin(), m_phi_c_.end(), core::Vector<core::real_t, 3>{});

            core::Index total_nodes = phi_.num_nodes();
            for (core::Index idx = 0; idx < total_nodes; ++idx)
            {
                core::real_t phi_local = phi_(idx);
                // ── NaN guard ──
                if (std::isnan(phi_local) || std::isinf(phi_local))
                {
                    phi_local = core::real_t(0);
                }

                core::real_t grad[D] = {};
                for (int i = 0; i < Lattice::Q; ++i)
                {
                    core::Index neighbor = neighbor_index(idx, i);
                    core::real_t phi_n = phi_(neighbor);
                    if (std::isnan(phi_n) || std::isinf(phi_n))
                        phi_n = core::real_t(0);
                    core::real_t w_i = Lattice::w_at(i);
                    for (int d = 0; d < D; ++d)
                    {
                        grad[d] += w_i * phi_n * static_cast<core::real_t>(Lattice::c_at(i, d));
                    }
                }
                for (int d = 0; d < D; ++d)
                    grad[d] *= inv_cs2;

                core::real_t grad_norm_sq = 0;
                for (int d = 0; d < D; ++d)
                    grad_norm_sq += grad[d] * grad[d];
                core::real_t grad_norm_reg =
                    std::sqrt(grad_norm_sq + kConsistentGradientRegularization);

                core::Vector<core::real_t, 3> D_phi{};
                core::real_t lambda = 0;
                if (phi_local >= min_phi && phi_local <= max_phi)
                {
                    lambda = sqrt_2beta_kappa * (phi_local - min_phi) * (max_phi - phi_local);
                }
                core::real_t factor = core::real_t(1.0) - lambda / grad_norm_reg;
                for (int d = 0; d < D; ++d)
                {
                    D_phi[d] = factor * grad[d];
                }

                for (int d = 0; d < D; ++d)
                {
                    m_phi_c_[idx][d] = -drho_dphi * mobility_ * D_phi[d];
                    if (std::isnan(m_phi_c_[idx][d]) || std::isinf(m_phi_c_[idx][d]))
                    {
                        m_phi_c_[idx][d] = core::real_t(0);
                    }
                }
                // Populate SoA arrays for ChannelStorage
                m_phi_c_x_[idx] = m_phi_c_[idx][0];
                if constexpr (D >= 2)
                    m_phi_c_y_[idx] = m_phi_c_[idx][1];
                if constexpr (D >= 3)
                    m_phi_c_z_[idx] = m_phi_c_[idx][2];
            }
        }

        // ========================================================================
        // Cahn-Hilliard precomputation:  μ = df/dφ − κ∇²φ  →  ∇μ
        // ========================================================================
        if (equation_ == "CahnHilliard")
        {
            core::real_t inv_cs2 = core::real_t(1) / Lattice::cs_sq;
            core::Index total_nodes = phi_.num_nodes();

            // Pass 1: compute μ for all nodes
            std::vector<core::real_t> mu_all(total_nodes);
            for (core::Index idx = 0; idx < total_nodes; ++idx)
            {
                core::real_t phi_local = phi_(idx);
                core::real_t laplacian = 0;
                for (int i = 0; i < Lattice::Q; ++i)
                {
                    core::Index neighbor = neighbor_index(idx, i);
                    core::real_t phi_n = phi_(neighbor);
                    laplacian += Lattice::w_at(i) * (phi_n - phi_local);
                }
                laplacian *= core::real_t(2) * inv_cs2;
                mu_all[idx] = chem_.compute(phi_local, laplacian);
            }

            // Pass 2: compute ∇μ via isotropic stencil
            for (core::Index idx = 0; idx < total_nodes; ++idx)
            {
                core::real_t grad_mu[D] = {};
                for (int i = 0; i < Lattice::Q; ++i)
                {
                    core::Index neighbor = neighbor_index(idx, i);
                    core::real_t mu_n = mu_all[neighbor];
                    core::real_t w_i = Lattice::w_at(i);
                    for (int d = 0; d < D; ++d)
                    {
                        grad_mu[d] += w_i * mu_n * static_cast<core::real_t>(Lattice::c_at(i, d));
                    }
                }
                for (int d = 0; d < D; ++d)
                    grad_mu[d] *= inv_cs2;
                grad_mu_x_[idx] = grad_mu[0];
                if constexpr (D >= 2)
                    grad_mu_y_[idx] = grad_mu[1];
                if constexpr (D >= 3)
                    grad_mu_z_[idx] = grad_mu[2];
            }
        }

        // ========================================================================
        // Main coupling loop (fluid nodes only)
        // ========================================================================
        for (core::Index idx : fluid_nodes_)
        {
            // 1) Read current phi
            core::real_t phi_local = phi_(idx);

            // ── NaN guard: if phi is corrupted, skip this node ──
            if (std::isnan(phi_local) || std::isinf(phi_local))
            {
                OPENCAL_WARN("PhaseFieldCoupling: phi is NaN/inf at idx={} → resetting to 0",
                             static_cast<long long>(idx));
                phi_local = core::real_t(0);
            }

            // 2) Compute Laplacian and gradient (isotropic discrete stencil)
            core::real_t laplacian = 0;
            core::real_t grad[D] = {};
            core::real_t inv_cs2 = core::real_t(1) / Lattice::cs_sq;

            for (int i = 0; i < Lattice::Q; ++i)
            {
                core::Index neighbor = neighbor_index(idx, i);
                core::real_t phi_n = phi_(neighbor);
                core::real_t w_i = Lattice::w_at(i);

                // Laplacian contribution
                laplacian += w_i * (phi_n - phi_local);

                // Gradient contribution
                for (int d = 0; d < D; ++d)
                {
                    grad[d] += w_i * phi_n * static_cast<core::real_t>(Lattice::c_at(i, d));
                }
            }

            laplacian *= core::real_t(2) / Lattice::cs_sq;
            for (int d = 0; d < D; ++d)
                grad[d] *= inv_cs2;

            // Store ∇ρ = (dρ/dφ)·∇φ for ZCS ChannelStorage access
            core::real_t drho_dphi = 0;
            if (std::abs(phi_B_ - phi_A_) > kPhaseDifferenceEpsilon)
            {
                drho_dphi = (rho_B_ - rho_A_) / (phi_B_ - phi_A_);
            }
            core::real_t grho[D] = {};
            for (int d = 0; d < D; ++d)
                grho[d] = drho_dphi * grad[d];
            // ── NaN guard on grad_rho ──
            for (int d = 0; d < D; ++d)
            {
                if (std::isnan(grho[d]) || std::isinf(grho[d]))
                {
                    OPENCAL_WARN(
                        "PhaseFieldCoupling: grad_rho[{}] is NaN/inf at idx={} → resetting to 0", d,
                        static_cast<long long>(idx));
                    grho[d] = core::real_t(0);
                }
            }
            grad_rho_x_[idx] = grho[0];
            if constexpr (D >= 2)
                grad_rho_y_[idx] = grho[1];
            if constexpr (D >= 3)
                grad_rho_z_[idx] = grho[2];

            // 3) Chemical potential: mu = df/dphi - kappa * laplacian
            core::real_t mu = chem_.compute(phi_local, laplacian);
            if (std::isnan(mu) || std::isinf(mu))
            {
                OPENCAL_WARN("PhaseFieldCoupling: mu is NaN/inf at idx={} → resetting to 0",
                             static_cast<long long>(idx));
                mu = core::real_t(0);
            }

            // 4) Allen-Cahn sharpening vector: lambda * n
            //    lambda = sqrt(2*beta/kappa) * (phi-phi_A)*(phi_B-phi)   [for phi in bounds]
            //    n = grad(phi) / |grad(phi)|
            //    Stored in pf_force (consumed by ChemicalPotentialSource).
            core::real_t grad_norm_sq = 0;
            for (int d = 0; d < D; ++d)
                grad_norm_sq += grad[d] * grad[d];
            core::real_t grad_norm_reg = std::sqrt(grad_norm_sq + kGradientRegularization);
            core::real_t lambda = 0;
            if (phi_local >= min_phi && phi_local <= max_phi)
            {
                lambda = sqrt_2beta_kappa * (phi_local - min_phi) * (max_phi - phi_local);
            }
            core::Vector<core::real_t, 3> lambda_n{};
            for (int d = 0; d < D; ++d)
            {
                lambda_n[d] = lambda * grad[d] / grad_norm_reg;
                if (std::isnan(lambda_n[d]) || std::isinf(lambda_n[d]))
                {
                    lambda_n[d] = core::real_t(0);
                }
            }
            pf_force_.set_force(idx, lambda_n);

            // 5) Density interpolation: rho(phi) = rho_A + (rho_B-rho_A)*(phi-phi_A)/(phi_B-phi_A)
            // Note: Numerical overshoots in the phase field can push phi outside its physical
            // bounds, which may cause the interpolated density to drop to zero or become negative.
            // Bounding phi to [min_phi, max_phi] here guarantees numerical stability.
            core::real_t phi_clamped = std::clamp(phi_local, min_phi, max_phi);
            core::real_t rho = rho_A_ + (rho_B_ - rho_A_) * (phi_clamped - phi_A_) * inv_range;
            fluid_macro_.rho(idx) = rho;

            // 6) Surface tension force: F_s = mu * grad(phi)
            core::Vector<core::real_t, 3> F{}; // NOLINT(readability-identifier-length)
            for (int d = 0; d < D; ++d)
            {
                F[d] = mu * grad[d];
                if (std::isnan(F[d]) || std::isinf(F[d]))
                {
                    OPENCAL_WARN("PhaseFieldCoupling: F[{}] is NaN/inf at idx={} → resetting to 0",
                                 d, static_cast<long long>(idx));
                    F[d] = core::real_t(0);
                }
            }

            // 7) Gravity: F[d] += (rho - rho_mean) * gravity[d] for all dimensions
            // For standard cases: rho_mean = 0 (unchanged behavior).
            // For RTI (Case 4): rho_mean = (rho_A+rho_B)/2 cancels bulk acceleration.
            for (int d = 0; d < D; ++d)
                F[d] += (rho - rho_mean_) * gravity_[d];

            // 8) Consistent momentum correction (Korteweg stress)
            // Note: The Zhan-Chai-Shi (2022) consistent convective momentum correction
            // is already incorporated into the ZCS equilibrium (ZcsEquilibrium) via
            // ZcsBgkCollision. Adding it here as an external force (F_p) would double-count
            // the correction and lead to numerical instability / divergence.
            // Therefore, F_p is not added to F here.

            // 9) Write F_s + gravity (+ consistent correction) to fluid ForceView
            fluid_force_.set_force(idx, F);
        }
    }
    // NOLINTEND(readability-function-size)

} // namespace opencal::dynamics::phase_field

// Explicit template instantiations — MUST be outside the phase_field namespace
#include <OpenCAL/core/lattice/D2Q5.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/core/lattice/D3Q7.hpp>

template class opencal::dynamics::phase_field::PhaseFieldCoupling<opencal::core::lattice::D2Q5>;
template class opencal::dynamics::phase_field::PhaseFieldCoupling<opencal::core::lattice::D2Q9>;
template class opencal::dynamics::phase_field::PhaseFieldCoupling<opencal::core::lattice::D3Q7>;
template class opencal::dynamics::phase_field::PhaseFieldCoupling<opencal::core::lattice::D3Q19>;
template class opencal::dynamics::phase_field::PhaseFieldCoupling<opencal::core::lattice::D3Q27>;
