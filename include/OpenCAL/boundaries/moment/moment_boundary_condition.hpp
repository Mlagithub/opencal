#pragma once
// ============================================================================
//  moment_boundary_condition.hpp — generic condition adapter for moment sweeps
// ============================================================================
//
//  The moment update edits the layer being read before collision and the layer
//  being produced after it, so a condition contributes at two stages:
//
//      Reconstruct   -> pre-stream projection
//      ApplyBoundary -> post-stream projection
//
//  The projection math is a free function over the context; this adapter only
//  forwards the stage and carries the normalized constraint.

#include <OpenCAL/boundaries/boundary_constraint.hpp>
#include <OpenCAL/boundaries/moment/boundary.hpp>
#include <OpenCAL/boundaries/moment/moment_boundary_projection.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/interfaces/IBoundaryCondition.hpp>

#include <stdexcept>
#include <utility>

namespace opencal::boundaries::moment
{

    template <int D, class MacroT, class PiT>
    class MomentBoundaryCondition final
        : public core::IBoundaryCondition<BoundaryContext<D, MacroT, PiT>>
    {
      public:
        using context_t = BoundaryContext<D, MacroT, PiT>;

        explicit MomentBoundaryCondition(BoundaryConstraint constraint)
            : constraint_(std::move(constraint))
        {
        }

        const char *name() const
        {
            return boundaries::boundary_kind_name(constraint_.spec.kind);
        }

        const BoundaryConstraint &constraint() const
        {
            return constraint_;
        }

        void apply(StepStage stage, const context_t &context) override
        {
            context_t local = context;
            project_moment_boundary(constraint_, local, stage);
        }

      private:
        BoundaryConstraint constraint_;
    };

} // namespace opencal::boundaries::moment
