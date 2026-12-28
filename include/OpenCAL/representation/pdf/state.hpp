#pragma once

#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/domain/any_field_view.hpp>
#include <OpenCAL/domain/field_storage.hpp>
#include <OpenCAL/interfaces/IStateStorage.hpp>
#include <OpenCAL/representation/pdf/lattice_factory.hpp>

#include <any>
#include <memory>

namespace opencal::representation::pdf
{

    /**
     * @brief PDF state exposed through a type-erased, read-only view.
     *
     * The adapter owns no storage: the assembly keeps the buffers alive and this
     * class only exposes the cold-path layout. Keeping the view type-erased avoids
     * binding the state interface to a lattice tag while the hot loops continue to
     * use the typed PDF view directly.
     */
    class PdfStateView final : public core::IStateStorage
    {
      public:
        PdfStateView(domain::AnyFieldView view, core::Index num_nodes, int num_components)
            : view_(view), num_nodes_(num_nodes), num_components_(num_components)
        {
        }

        RepresentationKind representation() const override
        {
            return RepresentationKind::Pdf;
        }

        core::Index num_nodes() const override
        {
            return num_nodes_;
        }

        int num_components() const override
        {
            return num_components_;
        }

        domain::AnyFieldView field_view() const override
        {
            return view_;
        }

      private:
        domain::AnyFieldView view_;
        core::Index num_nodes_;
        int num_components_;
    };

    /**
     * @brief Owning PDF state: one single-buffered distribution plus its view.
     *
     * The storage and the lattice-typed view are created together so a
     * distribution cannot end up holding one without the other, and the buffer
     * size (Q slots per node) is derived here instead of at every construction
     * site. Opposite directions share the slot pair and exchange it each parity,
     * so a single buffer holds the whole distribution without a second copy.
     *
     * The lattice is only known at run time, so the view is kept in std::any.
     * Hot loops recover the typed view once and keep it; cold-path consumers use
     * num_nodes()/num_components()/storage() without naming a lattice.
     */
    class PdfStateStorage
    {
      public:
        PdfStateStorage(LatticeTag lattice, core::Index num_nodes, core::Index nx, core::Index ny,
                        core::Index nz, bool per_x, bool per_y, bool per_z)
            : lattice_(lattice), storage_(std::make_shared<domain::FieldStorage>(
                                     num_nodes, static_cast<core::Index>(lattice_q(lattice))))
        {
            view_any_ = LatticeFactory::create_pdf_view(lattice, *storage_, nx, ny, nz, per_x,
                                                        per_y, per_z);
        }

        LatticeTag lattice_tag() const
        {
            return lattice_;
        }
        int q() const
        {
            return lattice_q(lattice_);
        }
        core::Index num_nodes() const
        {
            return storage_->num_nodes();
        }
        int num_components() const
        {
            return q();
        }

        std::shared_ptr<domain::FieldStorage> &storage()
        {
            return storage_;
        }
        const std::shared_ptr<domain::FieldStorage> &storage() const
        {
            return storage_;
        }

        std::any &view_any()
        {
            return view_any_;
        }
        const std::any &view_any() const
        {
            return view_any_;
        }

        /// Typed view over the stored distribution.  A mismatch throws, which
        /// catches a lattice tag that disagrees with the view at construction.
        template <typename L> opencal::representation::pdf::PdfView<L> &view()
        {
            return std::any_cast<opencal::representation::pdf::PdfView<L> &>(view_any_);
        }

        template <typename L> const opencal::representation::pdf::PdfView<L> &view() const
        {
            return std::any_cast<const opencal::representation::pdf::PdfView<L> &>(view_any_);
        }

      private:
        LatticeTag lattice_;
        std::shared_ptr<domain::FieldStorage> storage_;
        std::any view_any_;
    };

} // namespace opencal::representation::pdf
