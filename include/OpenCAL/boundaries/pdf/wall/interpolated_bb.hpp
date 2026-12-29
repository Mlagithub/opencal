#pragma once
// ============================================================================
//  interpolated_bb.hpp — Bouzidi interpolated bounce-back projection
// ============================================================================
//
//  Replaces staircase bounce-back with sub-grid interpolation for a cut link
//  whose wall fraction is q = dist(fluid, surface) / |c_i|:
//
//    q < 0.5:  f_i(wall) = 2q * f_opp(fluid)
//                        + (1-2q) * f_opp(fluid + c_i)
//    q >= 0.5: f_i(wall) = (1/2q) * f_opp(fluid)
//                        + ((2q-1)/2q) * f_i(fluid)
//
//  The second fluid neighbour wraps on a periodic axis exactly as in the
//  staircase wall projection.

#include <OpenCAL/boundaries/pdf/pdf_boundary_context.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>

namespace opencal::boundaries::pdf::wall
{

    template <typename Lattice>
    void project_interpolated_bounce_back(const BoundaryCutLinks &links,
                                          PdfBoundaryContext<Lattice> &ctx)
    {
        const domain::GridGeometry geometry(ctx.nx, ctx.ny, ctx.nz, ctx.layer.per_x(),
                                            ctx.layer.per_y(), ctx.layer.per_z());
        for (const auto &[wall_idx, node_links] : links)
        {
            for (const auto &lk : node_links)
            {
                const int i = lk.direction;
                const auto q = lk.q;
                const core::Index fluid = lk.fluid_idx;

                core::real_t f_bounced;
                if (q < 0.5f)
                {
                    const core::real_t f_opp_fluid =
                        ctx.layer.write(fluid, Lattice::opp[i], ctx.parity);
                    auto opt_ff = geometry.neighbor_index<Lattice>(fluid, i);
                    const core::real_t f_opp_ff =
                        opt_ff ? ctx.layer.write(*opt_ff, Lattice::opp[i], ctx.parity)
                               : f_opp_fluid;
                    f_bounced = 2.0f * q * f_opp_fluid + (1.0f - 2.0f * q) * f_opp_ff;
                }
                else
                {
                    const core::real_t f_opp_fluid =
                        ctx.layer.write(fluid, Lattice::opp[i], ctx.parity);
                    const core::real_t f_i_fluid = ctx.layer.write(fluid, i, ctx.parity);
                    const auto inv_2q = 1.0f / (2.0f * q);
                    f_bounced = inv_2q * f_opp_fluid + (2.0f * q - 1.0f) * inv_2q * f_i_fluid;
                }

                ctx.layer.write(wall_idx, i, ctx.parity) = f_bounced;
            }
        }
    }

} // namespace opencal::boundaries::pdf::wall
