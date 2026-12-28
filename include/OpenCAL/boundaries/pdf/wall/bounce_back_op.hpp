#pragma once
// ============================================================================
//  bounce_back_op.hpp — Shared BounceBack operator (CPU + GPU)
// ============================================================================
//
//  Per-direction bounce-back: f_i(wall) = f_opp[i](fluid).
//  Used by both the CPU BounceBack class and GPU bounce-back kernels.

#include <OpenCAL/core/lattice/lattice_macros.hpp>
#include <OpenCAL/core/types.hpp>

namespace opencal::boundaries::pdf::wall
{

    template <typename Lattice> struct BounceBackOp
    {
        OPENCAL_HOST_DEV core::real_t apply(int /*i*/, core::real_t f_opp_neighbor) const
        {
            return f_opp_neighbor;
        }
    };

} // namespace opencal::boundaries::pdf::wall
