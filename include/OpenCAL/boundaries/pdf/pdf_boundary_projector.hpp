#pragma once
// ============================================================================
//  pdf_boundary_projector.hpp — spec → distribution boundary adapter
// ============================================================================
//
//  The distribution representation projects a shared BoundarySpec onto its
//  lattice-typed condition registry.  Conditions register themselves by kind
//  and consume only the spec, so adding a condition does not touch the zone
//  parser or the block builder.

#include <OpenCAL/boundaries/boundary_condition.hpp>
#include <OpenCAL/boundaries/boundary_spec.hpp>
#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/representation/pdf/view.hpp>

#include <memory>

namespace opencal::boundaries::pdf
{

    template <typename Lattice>
    using PdfBoundaryRegistry =
        core::Registry<BoundaryKind, std::unique_ptr<DistributionBoundaryCondition>,
                       opencal::representation::pdf::PdfView<Lattice> &,
                       opencal::representation::pdf::MacroView &, const domain::FlagField &,
                       const BoundarySpec &, core::Index, core::Index, core::Index>;

    class PdfBoundaryProjector
    {
      public:
        template <typename Lattice>
        std::unique_ptr<DistributionBoundaryCondition> project(
            opencal::representation::pdf::PdfView<Lattice> &pdfs,
            opencal::representation::pdf::MacroView &macro, const domain::FlagField &flags,
            const BoundarySpec &spec, core::Index nx, core::Index ny, core::Index nz) const
        {
            return PdfBoundaryRegistry<Lattice>::instance().try_create(spec.kind, pdfs, macro,
                                                                       flags, spec, nx, ny, nz);
        }
    };

} // namespace opencal::boundaries::pdf

// Register one distribution boundary projector for one lattice.  The argument
// list is fixed by PdfBoundaryRegistry, so a new condition only names its
// implementation, lattice, kind and unique tag.
#define OPENCAL_REGISTER_PDF_BOUNDARY(Impl, Lat, Kind, suffix)                                     \
    OPENCAL_REGISTER_BOUNDARY(                                                                     \
        Impl, Lat,                                                                                 \
        (opencal::representation::pdf::PdfView<Lat> &, opencal::representation::pdf::MacroView &,  \
         const opencal::domain::FlagField &, const opencal::boundaries::BoundarySpec &,            \
         opencal::core::Index, opencal::core::Index, opencal::core::Index),                        \
        Kind, suffix)
