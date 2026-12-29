#pragma once
// ============================================================================
//  partial_bb.hpp — partial slip (Maxwell) wall projection
// ============================================================================
//
//  Blends no-slip bounce-back and free-slip specular reflection:
//
//      f_i(wall) = (1 - alpha) * f_opp[i](fluid) + alpha * f_refl(i)(fluid)
//
//  alpha = 0 is a no-slip wall, alpha = 1 a free-slip wall.  The normal fixes
//  the axis whose direction component is mirrored by the specular term.

#include <OpenCAL/core/face_direction.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/representation/pdf/view.hpp>

#include <vector>

namespace opencal::boundaries::pdf::wall
{

    template <typename Lattice> inline int reflected_direction(int i, core::FaceDirection normal)
    {
        core::Vector<int, Lattice::D> c_reflected = Lattice::c[i];
        const int wall_axis = core::axis_of(normal);
        if (wall_axis >= 0 && wall_axis < Lattice::D)
            c_reflected[wall_axis] = -c_reflected[wall_axis];
        for (int d = 0; d < Lattice::Q; ++d)
        {
            bool match = true;
            for (int dim = 0; dim < Lattice::D; ++dim)
            {
                if (Lattice::c[d][dim] != c_reflected[dim])
                {
                    match = false;
                    break;
                }
            }
            if (match)
                return d;
        }
        return Lattice::opp[i];
    }

    template <typename Lattice>
    void project_partial_bounce_back(opencal::representation::pdf::PdfView<Lattice> &pdfs,
                                     const domain::FlagField &flags,
                                     core::span<const core::Index> indices, core::real_t alpha,
                                     core::FaceDirection normal, int parity)
    {
        const core::real_t one_minus_alpha = core::real_t(1) - alpha;
        const domain::GridGeometry geometry(pdfs.nx(), pdfs.ny(), pdfs.nz(), pdfs.per_x(),
                                            pdfs.per_y(), pdfs.per_z());
        for (core::Index idx : indices)
        {
            for (int i = 0; i < Lattice::Q; ++i)
            {
                auto opt_neighbor = geometry.neighbor_index<Lattice>(idx, i);
                if (!opt_neighbor)
                    continue;
                if (flags.get_flag(*opt_neighbor) != NodeFlag::FLUID)
                    continue;
                const core::real_t f_bb = pdfs.f(*opt_neighbor, Lattice::opp[i], parity);
                const int refl_dir = reflected_direction<Lattice>(i, normal);
                const core::real_t f_spec = pdfs.f(*opt_neighbor, refl_dir, parity);
                pdfs.f(idx, i, parity) = one_minus_alpha * f_bb + alpha * f_spec;
            }
        }
    }

} // namespace opencal::boundaries::pdf::wall
