#pragma once
// ============================================================================
//  common.hpp — shared helpers for moment-space collision policies
// ============================================================================
//
//  A moment collision policy sees only (rho, u, Pi) and fills the kernel's
//  scratch: the relaxed Pi and the effective relaxation rate per node.  The
//  rate computation is shared because every policy uses the same subgrid hook;
//  `HasSgs` removes the branch entirely when no model is configured.

#include <OpenCAL/backend/executor.hpp>
#include <OpenCAL/core/math/tensor.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/dynamics/material_property.hpp>
#include <OpenCAL/dynamics/noneq_stress.hpp>
#include <OpenCAL/representation/moment/storage.hpp>
#include <OpenCAL/representation/moment/view.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <utility>

namespace opencal::dynamics::moment::detail {

/// Effective relaxation rate per node.  `HasSgs` makes the subgrid branch
/// disappear when no model is configured, so the molecular rate is used
/// verbatim rather than one divided by its reciprocal.
template <bool HasSgs, class Lattice, class View, class SgsModel>
inline void fill_relaxation_rates(const View &cur, core::span<const std::uint8_t> solid,
                                  core::real_t omega, SgsModel &sgs, core::real_t *omega_eff,
                                  BackendKind backend,
                                  const MaterialPropertyTable *material_properties = nullptr,
                                  const std::int16_t *material_ids = nullptr)
{
    using real_t = core::real_t;
    constexpr int dim = Lattice::D;
    using layout = opencal::representation::moment::MomentLayout<dim>;

    auto run_range = [&](auto &&body) {
        const core::Index count = cur.num_nodes();
        backend::run_range(backend, 0, count, body);
    };

    const bool use_material = material_properties != nullptr && material_ids != nullptr &&
                              material_properties->has_viscosity_override();
    if (!use_material)
    {
        if constexpr (HasSgs)
        {
            const real_t tau0 = real_t(1) / omega;
            const real_t cs2 = Lattice::cs_sq;

            run_range(
                [&](core::Index n)
                {
                    const real_t rho = cur.rho(n);
                    if (solid[n] || !(rho > real_t(0)))
                    {
                        omega_eff[n] = omega;
                        return;
                    }

                    core::Tensor2<dim, real_t> Pi;
                    for (int a = 0; a < dim; ++a)
                        for (int b = 0; b < dim; ++b)
                            Pi(a, b) = cur.pi(n, layout::pi_index(a, b));

                    const auto S = strain_rate_from_stress<dim>(Pi, rho, cs2, tau0);
                    const real_t nu_t = sgs.compute_nu_t(S);

                    // Zero eddy viscosity keeps the molecular rate bit for bit rather
                    // than round-tripping through 1 / tau0.  Disabling the model by a
                    // zero constant therefore reproduces the no-SGS run exactly.
                    if (nu_t == real_t(0))
                    {
                        omega_eff[n] = omega;
                        return;
                    }

                    real_t tau_eff = tau0 + real_t(3) * nu_t;
                    tau_eff = std::clamp(tau_eff, real_t(0.5001), real_t(100));
                    omega_eff[n] = real_t(1) / tau_eff;
                });
        }
        else
        {
            run_range([&](core::Index n) { omega_eff[n] = omega; });
        }
        return;
    }

    const real_t base_tau = real_t(1) / omega;
    const real_t cs2 = Lattice::cs_sq;
    run_range(
        [&](core::Index n)
        {
            const real_t rho = cur.rho(n);
            if (solid[n] || !(rho > real_t(0)))
            {
                omega_eff[n] = omega;
                return;
            }

            const ResolvedMaterialProperty &property =
                material_properties->viscosity(material_ids[n]);
            if (property.model == MaterialPropertyModel::None)
            {
                if constexpr (!HasSgs)
                {
                    omega_eff[n] = omega;
                    return;
                }
            }

            core::Tensor2<dim, real_t> Pi;
            bool pi_loaded = false;
            auto load_pi = [&]()
            {
                if (pi_loaded)
                    return;
                for (int a = 0; a < dim; ++a)
                    for (int b = 0; b < dim; ++b)
                        Pi(a, b) = cur.pi(n, layout::pi_index(a, b));
                pi_loaded = true;
            };

            real_t tau_molecular = base_tau;
            if (property.model == MaterialPropertyModel::Constant)
            {
                tau_molecular = tau_from_viscosity(property.constant);
            }
            else if (property.model == MaterialPropertyModel::Carreau)
            {
                load_pi();
                const auto strain = strain_rate_from_stress<dim>(Pi, rho, cs2, base_tau);
                MaterialLocalState local;
                local.rho = rho;
                for (int d = 0; d < dim; ++d)
                    local.velocity[d] = cur.u(n, d);
                for (int row = 0; row < dim; ++row)
                    for (int column = 0; column < dim; ++column)
                        local.velocity_gradient(row, column) = strain(row, column);
                tau_molecular = tau_from_viscosity(evaluate_material_property(property, local));
            }

            if constexpr (HasSgs)
            {
                load_pi();
                const auto strain = strain_rate_from_stress<dim>(Pi, rho, cs2, tau_molecular);
                const real_t nu_t = sgs.compute_nu_t(strain);
                if (nu_t == real_t(0))
                {
                    omega_eff[n] = property.model == MaterialPropertyModel::None
                                       ? omega
                                       : real_t(1) / tau_molecular;
                    return;
                }
                real_t tau_eff = tau_molecular + real_t(3) * nu_t;
                tau_eff = std::clamp(tau_eff, real_t(0.5001), real_t(100));
                omega_eff[n] = real_t(1) / tau_eff;
            }
            else
            {
                omega_eff[n] = property.model == MaterialPropertyModel::None
                                   ? omega
                                   : real_t(1) / tau_molecular;
            }
        });
}

/// Write one node's relaxed Pi into the kernel's scratch.
///
/// The scratch is component major — component c of node n lives at
/// `pi_post[c * stride + n]` — so a policy stores one strided value per
/// component instead of a contiguous block.  The gather stage then reads a
/// whole batch of nodes of one component with a single vector load, which is
/// what the layout is for.
template <std::size_t N>
inline void store_pi_post(core::real_t *pi_post, core::Index stride,
                          core::Index n, const core::real_t (&relaxed)[N])
{
    for (std::size_t c = 0; c < N; ++c)
        pi_post[c * stride + n] = relaxed[c];
}

} // namespace opencal::dynamics::moment::detail
