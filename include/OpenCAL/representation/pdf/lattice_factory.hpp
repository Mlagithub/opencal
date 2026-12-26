#pragma once
// ============================================================================
//  lattice_factory.hpp — typed PDF view factory
// ============================================================================
//
//  Creates a type-erased PdfView<L> from a runtime LatticeTag.  Kept outside
//  the core layer because it binds the pure lattice tables to field storage
//  and the PDF representation.

#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/domain/field_storage.hpp>
#include <OpenCAL/representation/pdf/view.hpp>

#include <any>
#include <memory>

namespace opencal::representation::pdf
{
    class LatticeFactory
    {
      public:
        /// Create a typed PdfView<L> from a LatticeTag and field storage.
        static std::any create_pdf_view(LatticeTag tag, domain::FieldStorage &storage,
                                        core::Index nx, core::Index ny, core::Index nz, bool per_x,
                                        bool per_y, bool per_z)
        {
            std::any result;
            dispatch_by_lattice(
                tag,
                [&](auto lat)
                {
                    using lattice_type = typename decltype(lat)::type;
                    result = std::make_any<opencal::representation::pdf::PdfView<lattice_type>>(
                        storage, nx, ny, nz, bool{per_x}, bool{per_y}, bool{per_z});
                });
            return result;
        }
    };
} // namespace opencal::representation::pdf
