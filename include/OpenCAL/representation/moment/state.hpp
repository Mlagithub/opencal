#pragma once

#include <OpenCAL/domain/any_field_view.hpp>
#include <OpenCAL/interfaces/IStateStorage.hpp>
#include <OpenCAL/representation/moment/storage.hpp>
#include <OpenCAL/representation/moment/view.hpp>

#include <memory>

namespace opencal::representation::moment
{

    /**
     * @brief Read-only moment state exposed through the generic state interface.
     *
     * The adapter owns no storage: it keeps the view it was built from alive and
     * exposes that view's layout through AnyFieldView.  Cold-path consumers
     * (writers, comparisons) therefore address a moment state without naming its
     * dimension or precision, mirroring how PdfStateView exposes a distribution.
     *
     * The view is pinned to one layer.  After a swap, build a new adapter from the
     * layer that is now current instead of reusing this one.
     */
    template <int D, class MacroT = core::real_t, class PiT = core::real_t>
    class MomentStateView final : public core::IStateStorage
    {
      public:
        using view_t = opencal::representation::moment::MomentView<D, MacroT, PiT>;

        /// `view` must not be null; it must also outlive any use of this adapter.
        explicit MomentStateView(std::shared_ptr<const view_t> view)
            : view_(std::move(view)), field_(domain::AnyFieldView(*view_))
        {
        }

        RepresentationKind representation() const override
        {
            return RepresentationKind::Moment;
        }

        core::Index num_nodes() const override
        {
            return view_->num_nodes();
        }

        int num_components() const override
        {
            return view_t::num_components();
        }

        domain::AnyFieldView field_view() const override
        {
            return field_;
        }

      private:
        std::shared_ptr<const view_t> view_;
        domain::AnyFieldView field_;
    };

    /**
     * @brief Owning moment state: one double-buffered storage plus a view factory.
     *
     * Storage and view are created together so a caller cannot hold a buffer
     * without a way to address it.  Each state_view() call allocates a fresh view,
     * which lets an adapter handed out for an earlier step keep pointing at the
     * layer it was built on while the storage swaps underneath.
     */
    template <int D, class MacroT = core::real_t, class PiT = core::real_t> class MomentStateStorage
    {
      public:
        using storage_t = opencal::representation::moment::MomentStorage<D, MacroT, PiT>;
        using view_t = opencal::representation::moment::MomentView<D, MacroT, PiT>;
        using state_view_t = MomentStateView<D, MacroT, PiT>;

        explicit MomentStateStorage(core::Index num_nodes, core::Index align = 1)
            : storage_(std::make_shared<storage_t>(num_nodes, align))
        {
        }

        explicit MomentStateStorage(std::shared_ptr<storage_t> storage)
            : storage_(std::move(storage))
        {
        }

        storage_t &storage()
        {
            return *storage_;
        }
        const storage_t &storage() const
        {
            return *storage_;
        }

        /// Shared handle for a consumer that advances this state itself, such as a
        /// moment block.  The block and this owner then address the same buffers
        /// instead of allocating a second copy.
        std::shared_ptr<storage_t> shared_storage() const
        {
            return storage_;
        }

        /// Adapter over the layer the current step reads.
        state_view_t state_view() const
        {
            return state_view_t(std::make_shared<const view_t>(
                storage_->current(), storage_->macro_params(), storage_->pi_params()));
        }

      private:
        std::shared_ptr<storage_t> storage_;
    };

} // namespace opencal::representation::moment
