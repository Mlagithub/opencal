#pragma once
// ============================================================================
//  moving_wall_op.hpp — Shared MovingWall operator (CPU + GPU)
// ============================================================================
//
//  f_i(wall) = f_opp[i](fluid) + 2 * w_i * rho * (c_i · u_w) / cs²
//  Used by both the CPU MovingWall class and GPU moving-wall kernels.

#include <OpenCAL/core/lattice/lattice_macros.hpp>
#include <OpenCAL/core/types.hpp>

namespace opencal::boundaries::pdf::wall
{

    template <typename Lattice> struct MovingWallOp
    {
        core::real_t wall_u[3] = {0, 0, 0};

        /// Per-direction moving wall correction.
        /// @param i              direction index
        /// @param f_opp_neighbor  f_opp[i] from fluid neighbor (bounce-back term)
        /// @param rho_neighbor    density of fluid neighbor
        OPENCAL_HOST_DEV core::real_t apply(int i, core::real_t f_opp_neighbor,
                                            core::real_t rho_neighbor) const
        {
            core::real_t cu = 0;
#pragma unroll
            for (int d = 0; d < Lattice::D && d < 3; ++d)
                cu += static_cast<core::real_t>(Lattice::c_at(i, d)) * wall_u[d];
            return f_opp_neighbor +
                   core::real_t(2.0) * Lattice::w_at(i) * rho_neighbor * cu / Lattice::cs_sq;
        }
    };

} // namespace opencal::boundaries::pdf::wall
