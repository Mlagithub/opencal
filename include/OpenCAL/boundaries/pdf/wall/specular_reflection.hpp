#pragma once
// ============================================================================
//  specular_reflection.hpp — free-slip (mirror) wall projection
// ============================================================================
//
//  Tangential momentum is preserved and the normal component is reversed:
//
//      f_i(wall) = f_refl(i)(fluid)
//
//  where refl flips the wall-normal component of direction i.  Periodic axes
//  wrap so an edge wall node still sees its fluid neighbour.

#include <OpenCAL/boundaries/pdf/wall/partial_bb.hpp>
#include <OpenCAL/core/face_direction.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/representation/pdf/view.hpp>

#include <vector>

namespace opencal::boundaries::pdf::wall
{

    template <typename Lattice>
    void project_specular_reflection(opencal::representation::pdf::PdfView<Lattice> &pdfs,
                                     const domain::FlagField &flags,
                                     core::span<const core::Index> indices,
                                     core::FaceDirection normal, int parity)
    {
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
                const int refl_dir = reflected_direction<Lattice>(i, normal);
                pdfs.f(idx, i, parity) = pdfs.f(*opt_neighbor, refl_dir, parity);
            }
        }
    }

} // namespace opencal::boundaries::pdf::wall
