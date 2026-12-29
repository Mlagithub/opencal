#pragma once
// ============================================================================
//  boundary_constraint.hpp — one physical constraint per boundary patch
// ============================================================================
//
//  The zone parser resolves a configuration spelling into a BoundaryKind and
//  attaches a BoundarySpec.  Both representations then project the same
//  constraint: a normalized category (no-slip, prescribed velocity, prescribed
//  pressure, zero gradient, convective, periodic, symmetry) plus the shared
//  patch description.  Keeping the category table here means the two
//  projectors read the same descriptor instead of each carrying a private
//  switch over the kind enum.

#include <OpenCAL/boundaries/boundary_kind.hpp>
#include <OpenCAL/boundaries/boundary_spec.hpp>
#include <OpenCAL/core/types.hpp>

#include <stdexcept>
#include <string>
#include <utility>

namespace opencal::boundaries
{

    /// Physical constraint imposed on a boundary patch.  Moving and curved
    /// walls are no-slip constraints that additionally read the wall velocity
    /// or the cut-link geometry from the spec.
    enum class BoundaryConstraintKind
    {
        NoSlip,
        MovingNoSlip,
        PrescribedVelocity,
        PrescribedPressure,
        ZeroGradient,
        Convective,
        Periodic,
        Symmetry,
    };

    /// What a constraint consumes from the spec.  The table is the single
    /// description of which fields matter, so a new boundary kind only adds a
    /// row and its representation projections.
    struct BoundaryConstraintDescriptor
    {
        BoundaryConstraintKind kind = BoundaryConstraintKind::NoSlip;
        /// The patch node carries a donor the condition samples.
        bool reads_donor = false;
        /// The condition reads spec.velocity (or spec.node_velocity).
        bool reads_velocity = false;
        /// The condition reads spec.rho as a target density.
        bool reads_density = false;
        /// The condition reads spec.coefficient.
        bool reads_coefficient = false;
        /// The condition reads spec.axis.
        bool reads_axis = false;
    };

    inline constexpr BoundaryConstraintDescriptor kBoundaryConstraintTable[] = {
        {BoundaryConstraintKind::NoSlip, false, false, false, false, false},
        {BoundaryConstraintKind::MovingNoSlip, false, true, false, false, false},
        {BoundaryConstraintKind::PrescribedVelocity, false, true, true, false, false},
        {BoundaryConstraintKind::PrescribedPressure, true, false, true, false, false},
        {BoundaryConstraintKind::ZeroGradient, true, false, false, false, false},
        {BoundaryConstraintKind::Convective, true, false, false, true, false},
        {BoundaryConstraintKind::Periodic, false, false, false, false, true},
        {BoundaryConstraintKind::Symmetry, true, false, false, false, true},
    };

    inline constexpr const BoundaryConstraintDescriptor &boundary_constraint_descriptor(
        BoundaryConstraintKind kind)
    {
        for (const BoundaryConstraintDescriptor &entry : kBoundaryConstraintTable)
            if (entry.kind == kind)
                return entry;
        return kBoundaryConstraintTable[0];
    }

    inline BoundaryConstraintKind boundary_constraint_kind(BoundaryKind kind)
    {
        switch (kind)
        {
        case BoundaryKind::BounceBack:
        case BoundaryKind::CurvedWall:
            return BoundaryConstraintKind::NoSlip;
        case BoundaryKind::MovingWall:
            return BoundaryConstraintKind::MovingNoSlip;
        case BoundaryKind::VelocityInlet:
        case BoundaryKind::NeeVelocityInlet:
            return BoundaryConstraintKind::PrescribedVelocity;
        case BoundaryKind::PressureOutlet:
            return BoundaryConstraintKind::PrescribedPressure;
        case BoundaryKind::ZeroGradientOutlet:
            return BoundaryConstraintKind::ZeroGradient;
        case BoundaryKind::ConvectiveOutlet:
            return BoundaryConstraintKind::Convective;
        case BoundaryKind::Periodic:
            return BoundaryConstraintKind::Periodic;
        case BoundaryKind::Symmetry:
            return BoundaryConstraintKind::Symmetry;
        }
        return BoundaryConstraintKind::NoSlip;
    }

    /// One normalized boundary patch.  The spec stays the single carrier of
    /// the parsed values; the constraint kind names the physical rule both
    /// representations project.
    ///
    /// `nodes` is materialised once at construction.  Projection functions run
    /// every step on every patch, so they read this flat list instead of
    /// rebuilding one from `spec.patch` on each call; a projection that
    /// allocates per call would put a heap allocation in the hot loop.
    struct BoundaryConstraint
    {
        BoundaryConstraintKind kind = BoundaryConstraintKind::NoSlip;
        BoundarySpec spec;
        std::vector<core::Index> nodes;

        const BoundaryConstraintDescriptor &descriptor() const
        {
            return boundary_constraint_descriptor(kind);
        }
    };

    /// Zone-level field validation, independent of any block's patch.
    ///
    /// A prescribed-pressure patch must carry a positive density target: a
    /// non-positive target would inject an unphysical state, and rejecting it
    /// before any block is touched keeps the projection loop free of fallback
    /// branches.  Builders call this once per zone before the block loop so
    /// every rank reaches the same verdict on the same input.
    inline void validate_boundary_constraint_spec(const BoundarySpec &spec,
                                                  std::string_view zone_name = {})
    {
        const BoundaryConstraintDescriptor &descriptor =
            boundary_constraint_descriptor(boundary_constraint_kind(spec.kind));
        const std::string prefix =
            zone_name.empty() ? std::string{} : "zone '" + std::string(zone_name) + "': ";
        if (descriptor.kind == BoundaryConstraintKind::PrescribedPressure &&
            !(spec.rho > core::real_t(0)))
            throw std::invalid_argument(prefix + boundary_kind_name(spec.kind) +
                                        " requires a positive density target");
        // 逐节点速度表与 patch 同序同长：投影函数按 patch 下标取速度，长度不一致
        // 会越界读表，所以按描述符声明读速度的约束在这里校验一次。
        if (descriptor.reads_velocity && !spec.node_velocity.empty() &&
            spec.node_velocity.size() != spec.patch.size())
            throw std::invalid_argument(prefix + boundary_kind_name(spec.kind) +
                                        " per-node velocity entries must match the patch node "
                                        "count");
    }

    /// Normalize a parsed spec into its constraint.  The patch node list is
    /// materialised once here so the projection functions never build a
    /// container on the hot path.
    inline BoundaryConstraint make_boundary_constraint(BoundarySpec spec)
    {
        validate_boundary_constraint_spec(spec);
        BoundaryConstraint constraint;
        constraint.kind = boundary_constraint_kind(spec.kind);
        constraint.nodes.reserve(spec.patch.size());
        for (const PatchNode &node : spec.patch)
            constraint.nodes.push_back(node.node);
        constraint.spec = std::move(spec);
        return constraint;
    }

    inline BoundaryConstraint make_boundary_constraint(BoundaryKind kind, BoundarySpec spec)
    {
        spec.kind = kind;
        return make_boundary_constraint(std::move(spec));
    }

} // namespace opencal::boundaries
