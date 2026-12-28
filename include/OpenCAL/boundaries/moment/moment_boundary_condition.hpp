#pragma once

#include <OpenCAL/boundaries/moment/boundary.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/interfaces/IBoundaryCondition.hpp>

#include <memory>
#include <stdexcept>
#include <utility>

namespace opencal::boundaries::moment
{

    /**
     * @brief Moment boundary expressed through the generic condition interface.
     *
     * The moment update edits the layer being read before collision and the layer
     * being produced after it, so a condition contributes at two stages:
     *   Reconstruct   -> pre_stream
     *   ApplyBoundary -> post_stream
     *
     * The context is copied because the boundary writes through its views; the copy
     * is two handles and a few scalars.
     */
    template <int D, class MacroT, class PiT>
    class MomentBoundaryCondition final
        : public core::IBoundaryCondition<BoundaryContext<D, MacroT, PiT>>
    {
      public:
        using context_t = BoundaryContext<D, MacroT, PiT>;
        using boundary_t = IMomentBoundary<D, MacroT, PiT>;

        explicit MomentBoundaryCondition(std::unique_ptr<boundary_t> boundary)
            : boundary_(std::move(boundary))
        {
            if (!boundary_)
            {
                throw std::invalid_argument("MomentBoundaryCondition: boundary must not be null");
            }
        }

        const char *name() const
        {
            return boundary_->name();
        }
        boundary_t &boundary()
        {
            return *boundary_;
        }

        void apply(StepStage stage, core::span<const core::Index> /*nodes*/,
                   const context_t &context) override
        {
            context_t local = context;
            switch (stage)
            {
            case StepStage::Reconstruct:
                boundary_->pre_stream(local);
                break;
            case StepStage::ApplyBoundary:
                boundary_->post_stream(local);
                break;
            default:
                break;
            }
        }

      private:
        std::unique_ptr<boundary_t> boundary_;
    };

} // namespace opencal::boundaries::moment
