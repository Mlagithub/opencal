#pragma once
// ============================================================================
//  noneq_stress.hpp — non-equilibrium stress and strain-rate estimation
// ============================================================================
//
//  The subgrid models and field-dependent material properties both need the
//  local strain rate.  Keeping the projection from non-equilibrium populations
//  and the stress-to-strain conversion here gives them one definition.

#include <OpenCAL/core/lattice/lattice_macros.hpp>
#include <OpenCAL/core/math/tensor.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>

namespace opencal::dynamics
{

    /// Non-equilibrium stress tensor Pi_{alpha beta} = sum_i c_{i alpha}
    /// c_{i beta} (f_i - f_i^eq).
    template <typename Lattice>
    OPENCAL_HOST_DEV inline core::Tensor2<Lattice::D, core::real_t> compute_noneq_stress(
        const core::real_t f_in[], core::real_t rho, const core::real_t u[])
    {
        constexpr int Q = Lattice::Q;
        constexpr int D = Lattice::D;

        core::Tensor2<D, core::real_t> stress{};

        // 使用统一 equilibrium 函数 (与碰撞内部一致)
        for (int i = 0; i < Q; ++i)
        {
            core::real_t feq = opencal::dynamics::compute_feq<Lattice>(i, rho, u);
            core::real_t f_neq = f_in[i] - feq;
            for (int row = 0; row < D; ++row)
            {
                core::real_t c_row = static_cast<core::real_t>(Lattice::c_at(i, row));
                for (int column = 0; column < D; ++column)
                {
                    core::real_t c_column = static_cast<core::real_t>(Lattice::c_at(i, column));
                    stress(row, column) += c_row * c_column * f_neq;
                }
            }
        }
        return stress;
    }

    /// Convert a non-equilibrium stress tensor into the symmetric strain-rate
    /// tensor S = -Pi_neq / (2 rho cs^2 tau).
    template <int Dim>
    OPENCAL_HOST_DEV inline core::Tensor2<Dim, core::real_t> strain_rate_from_stress(
        const core::Tensor2<Dim, core::real_t> &stress, core::real_t rho, core::real_t cs_sq,
        core::real_t tau)
    {
        return stress * (core::real_t(-1) / (core::real_t(2) * rho * cs_sq * tau));
    }

} // namespace opencal::dynamics
