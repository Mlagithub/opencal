#pragma once
// ============================================================================
//  boundary_projector.hpp — compile-time contract for representation projectors
// ============================================================================
//
//  A projector is a stateless object that applies one BoundaryConstraint to a
//  representation-specific context.  Both representations satisfy the same
//  concept; the compile-phase code can therefore be written against the
//  concept instead of branching on RepresentationKind.

#include <OpenCAL/boundaries/boundary_constraint.hpp>

#include <concepts>

namespace opencal::boundaries
{

    /// A projector writes the constraint's effect into `context`.  The
    /// representation decides what the context carries (distribution and
    /// macroscopic views for PDF, moment layers for Moment); the concept only
    /// fixes the call shape so the two cannot drift apart.
    template <class Projector, class Context>
    concept BoundaryProjector =
        requires(const Projector &projector, const BoundaryConstraint &constraint, Context &context)
    {
        {projector.project(constraint, context)}->std::same_as<void>;
    };

} // namespace opencal::boundaries
