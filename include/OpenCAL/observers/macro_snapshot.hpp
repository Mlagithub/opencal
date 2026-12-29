#pragma once
// ============================================================================
//  macro_snapshot.hpp — reusable, step-tagged macro snapshot buffer
// ============================================================================
//
//  Observers read the macroscopic field of the committed layer.  A
//  representation rebuilds that field into a private buffer once per step and
//  answers every observer of that step from it.  The buffer is reused across
//  steps, so "which step does this buffer hold" is decided by its tag, never
//  by the buffer contents: a rebuild clears the tag first and re-tags only
//  after the whole buffer was written.

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/any_field_view.hpp>
#include <OpenCAL/domain/field_storage.hpp>
#include <OpenCAL/domain/macro_field_view.hpp>
#include <OpenCAL/observers/step_tagged_snapshot.hpp>

#include <cstddef>
#include <memory>
#include <optional>

namespace opencal::observers
{

    /// Typed view over a four-component macro snapshot buffer (rho, ux, uy, uz).
    /// It is the representation-neutral counterpart of the PDF MacroView: the
    /// same AnyFieldView surface, backed by the snapshot's private storage.
    class MacroSnapshotView
    {
      public:
        explicit MacroSnapshotView(domain::FieldStorage &storage)
            : storage_(&storage), num_nodes_(storage.num_nodes())
        {
        }

        core::Index num_nodes() const
        {
            return num_nodes_;
        }

        static constexpr int num_components()
        {
            return 4;
        }

        const core::real_t *component_data(int c) const
        {
            return storage_->component(c);
        }

        core::real_t *component_data(int c)
        {
            return storage_->component(c);
        }

        static const char *component_name(int c)
        {
            switch (c)
            {
            case 0:
                return "rho";
            case 1:
                return "ux";
            case 2:
                return "uy";
            case 3:
                return "uz";
            default:
                return "unknown";
            }
        }

        static constexpr int num_vec_groups()
        {
            return 1;
        }

        static domain::VecGroupInfo vec_group(int /*g*/)
        {
            return {"Velocity", 1, 2, 3};
        }

        core::real_t &rho(core::Index i)
        {
            return storage_->component(0)[i];
        }
        core::real_t &ux(core::Index i)
        {
            return storage_->component(1)[i];
        }
        core::real_t &uy(core::Index i)
        {
            return storage_->component(2)[i];
        }
        core::real_t &uz(core::Index i)
        {
            return storage_->component(3)[i];
        }

      private:
        domain::FieldStorage *storage_;
        core::Index num_nodes_;
    };

    /// Step-tagged macro snapshot storage shared by the representations.
    ///
    /// `StateT` owns the private layer and `ViewT` is the typed view over it;
    /// the view is what the rebuild writes and what `at()` hands out.  The
    /// returned MacroFieldView borrows this buffer and is valid only for the
    /// tagged step.
    template <class StateT, class ViewT> class MacroSnapshot
    {
      public:
        using state_t = StateT;
        using view_t = ViewT;

        MacroSnapshot(core::Index nodes, core::Index nx, core::Index ny, core::Index nz)
            : nx_(nx), ny_(ny), nz_(nz), nodes_(nodes)
        {
        }

        /// The snapshot for exactly this (step, parity); empty otherwise.
        std::optional<domain::MacroFieldView> at(core::Index step, int parity) const
        {
            if (!tag_.matches(step, parity))
                return std::nullopt;
            return domain::MacroFieldView(domain::AnyFieldView(*view_), nx_, ny_, nz_);
        }

        /// Prepare for writing: the private layer is allocated on first use and
        /// the previous tag is dropped before any value is written.
        view_t &prepare()
        {
            invalidate();
            if (!state_)
                state_ = std::make_unique<state_t>(nodes_, 1);
            if (!view_)
            {
                view_ = std::make_unique<view_t>(*state_);
                ++view_constructions_;
            }
            return *view_;
        }

        /// Drop the tag so a half-written buffer belongs to no step.
        void invalidate()
        {
            tag_.begin_rebuild();
        }

        /// Register the step the finished buffer belongs to.
        void mark(core::Index step, int parity)
        {
            tag_.complete(step, parity);
        }

        bool matches(core::Index step, int parity) const
        {
            return tag_.matches(step, parity);
        }

        core::Index num_nodes() const
        {
            return nodes_;
        }

        std::size_t rebuilds() const
        {
            return tag_.rebuilds();
        }

        view_t *view()
        {
            return view_.get();
        }

        const view_t *view() const
        {
            return view_.get();
        }

        /// How many times the view object was constructed for this buffer.
        /// Stays one across steps; a caller that sees it grow is looking at a
        /// re-created view rather than a cache hit.
        std::size_t view_constructions() const
        {
            return view_constructions_;
        }

      private:
        core::Index nx_ = 0, ny_ = 0, nz_ = 1;
        core::Index nodes_ = 0;
        std::unique_ptr<state_t> state_;
        std::unique_ptr<view_t> view_;
        std::size_t view_constructions_ = 0;
        StepTaggedSnapshot tag_;
    };

} // namespace opencal::observers
