#pragma once
// ============================================================================
//  pdf_boundary_projector.hpp — spec → distribution projection
// ============================================================================
//
//  The distribution representation projects a shared BoundaryConstraint with
//  pure functions: one dispatch selects the constraint projection and the
//  per-kind math lives in the constraint headers.  There is no per-kind
//  condition class and no registration table; adding a constraint adds one
//  constraint kind, its shared descriptor row and its projection function.

#include <OpenCAL/boundaries/boundary_condition.hpp>
#include <OpenCAL/boundaries/boundary_constraint.hpp>
#include <OpenCAL/boundaries/boundary_projector.hpp>
#include <OpenCAL/boundaries/pdf/inlet_outlet/outflow/convective_outflow.hpp>
#include <OpenCAL/boundaries/pdf/inlet_outlet/outflow/zero_gradient.hpp>
#include <OpenCAL/boundaries/pdf/inlet_outlet/pressure_bc/pressure_outlet.hpp>
#include <OpenCAL/boundaries/pdf/inlet_outlet/velocity_inlet/nee.hpp>
#include <OpenCAL/boundaries/pdf/pdf_boundary_context.hpp>
#include <OpenCAL/boundaries/pdf/wall/bounce_back.hpp>
#include <OpenCAL/boundaries/pdf/wall/curved_wall.hpp>
#include <OpenCAL/boundaries/pdf/wall/moving_wall.hpp>

#include <type_traits>

namespace opencal::boundaries::pdf
{

    template <typename Lattice> class PdfBoundaryProjector
    {
      public:
        void project(const BoundaryConstraint &constraint, PdfBoundaryContext<Lattice> &ctx) const
        {
            switch (constraint.kind)
            {
            case BoundaryConstraintKind::NoSlip:
                if (constraint.spec.kind == BoundaryKind::CurvedWall)
                    wall::project_curved_wall(constraint, ctx);
                else
                    wall::project_bounce_back(constraint, ctx);
                return;
            case BoundaryConstraintKind::MovingNoSlip:
                wall::project_moving_wall(constraint, ctx);
                return;
            case BoundaryConstraintKind::PrescribedVelocity:
                inlet_outlet::velocity_inlet::project_velocity_inlet(constraint, ctx);
                return;
            case BoundaryConstraintKind::PrescribedPressure:
                inlet_outlet::pressure_bc::project_pressure_outlet(constraint, ctx);
                return;
            case BoundaryConstraintKind::ZeroGradient:
                inlet_outlet::outflow::project_zero_gradient(constraint, ctx);
                return;
            case BoundaryConstraintKind::Convective:
                inlet_outlet::outflow::project_convective_outlet(constraint, ctx);
                return;
            case BoundaryConstraintKind::Periodic:
            case BoundaryConstraintKind::Symmetry:
                return;
            }
        }
    };

    static_assert(BoundaryProjector<PdfBoundaryProjector<core::lattice::D2Q9>,
                                    PdfBoundaryContext<core::lattice::D2Q9>>);

    template <typename Lattice>
    void project_pdf_boundary(const BoundaryConstraint &constraint,
                              PdfBoundaryContext<Lattice> &ctx)
    {
        PdfBoundaryProjector<Lattice>{}.project(constraint, ctx);
    }

    /// Sweep-facing adapter: one concrete condition type for every constraint.
    /// The projector math stays a free function; this only rebuilds the
    /// per-step context and forwards the ApplyBoundary stage.
    template <typename Lattice>
    class PdfBoundaryCondition final : public core::IBoundaryCondition<core::BoundaryContext>
    {
      public:
        PdfBoundaryCondition(BoundaryConstraint constraint,
                             opencal::representation::pdf::PdfStateLayer<Lattice> layer,
                             opencal::representation::pdf::MacroView &macro,
                             const domain::FlagField &flags, core::Index nx, core::Index ny,
                             core::Index nz)
            : constraint_(std::move(constraint)), layer_(layer), macro_(macro), flags_(flags),
              nx_(nx), ny_(ny), nz_(nz)
        {
            if (constraint_.spec.kind == BoundaryKind::CurvedWall)
            {
                if constexpr (std::is_same_v<Lattice, core::lattice::D2Q9> ||
                              std::is_same_v<Lattice, core::lattice::D3Q19> ||
                              std::is_same_v<Lattice, core::lattice::D3Q27>)
                    cut_links_ = wall::build_curved_wall_links<Lattice>(constraint_, flags_);
            }
        }

        const char *name() const
        {
            return boundary_kind_name(constraint_.spec.kind);
        }

        void apply(StepStage stage, const core::BoundaryContext &context) override
        {
            if (stage != StepStage::ApplyBoundary)
                return;
            PdfBoundaryContext<Lattice> ctx{
                layer_,     macro_, flags_,         nx_,
                ny_,        nz_,    context.parity, static_cast<core::Index>(context.step),
                &cut_links_};
            project_pdf_boundary(constraint_, ctx);
        }

      private:
        BoundaryConstraint constraint_;
        opencal::representation::pdf::PdfStateLayer<Lattice> layer_;
        opencal::representation::pdf::MacroView &macro_;
        const domain::FlagField &flags_;
        core::Index nx_;
        core::Index ny_;
        core::Index nz_;
        BoundaryCutLinks cut_links_;
    };

} // namespace opencal::boundaries::pdf
