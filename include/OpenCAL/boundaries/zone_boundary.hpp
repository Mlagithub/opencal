#pragma once
// ============================================================================
//  zone_boundary.hpp — zone descriptor → shared boundary spec
// ============================================================================
//
//  Turning a zone into a patch is representation-independent: the patch nodes
//  are the zone's classified nodes and the donor is one step toward the
//  interior.  Both builders call this helper so patch geometry, axis handling
//  and donor bounds are defined once.

#include <OpenCAL/boundaries/boundary_kind.hpp>
#include <OpenCAL/boundaries/boundary_spec.hpp>
#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace opencal::boundaries
{

    /**
     * @brief 逐节点入口速度系数；空表示均匀入口。
     *
     * 剖面范围取 patch 自身在剖面轴上的跨度，所以不需要额外的几何参数：
     * zone 给的 velocity 是平均速度，两端系数为 0、中心 1.5 倍，平均流量不变。
     * 两个表示共用这一份采样，避免各自解释“抛物线入口”。
     */
    inline int inlet_profile_coordinate(const preprocessing::InletProfile &profile, core::Index idx,
                                        core::Index nx, core::Index ny, core::Index nz, int dim)
    {
        if (profile.axis < 0 || profile.axis >= dim)
            return 0;
        const int axis = profile.axis;
        const core::Index stride = (axis == 0) ? 1 : (axis == 1 ? nx : nx * ny);
        const auto extent = static_cast<core::Index>(axis == 0 ? nx : (axis == 1 ? ny : nz));
        return static_cast<int>((idx / stride) % extent);
    }

    inline std::vector<core::real_t> inlet_profile_factors_for_range(
        const preprocessing::InletProfile &profile, core::span<const core::Index> nodes,
        core::Index nx, core::Index ny, core::Index nz, int dim, int profile_min, int profile_max)
    {
        if (profile.kind != "parabolic")
            return {};
        if (nodes.empty())
            return {};
        if (profile.axis < 0 || profile.axis >= dim)
            return {};
        // 单层 patch 沿剖面轴没有跨度，剖面退化为均匀入口。
        if (profile_max <= profile_min)
            return {};

        const auto height = static_cast<core::real_t>(profile_max - profile_min + 1);
        std::vector<core::real_t> factors(nodes.size());
        for (std::size_t i = 0; i < nodes.size(); ++i)
        {
            const auto coordinate = inlet_profile_coordinate(profile, nodes[i], nx, ny, nz, dim);
            const auto s =
                (static_cast<core::real_t>(coordinate - profile_min) + core::real_t(0.5)) / height;
            factors[i] = core::real_t(6) * s * (core::real_t(1) - s);
        }
        return factors;
    }

    inline std::vector<core::real_t> inlet_profile_factors(
        const preprocessing::InletProfile &profile, core::span<const core::Index> nodes,
        core::Index nx, core::Index ny, core::Index nz, int dim)
    {
        if (profile.kind != "parabolic")
            return {};
        if (nodes.empty())
            return {};
        if (profile.axis < 0 || profile.axis >= dim)
            return {};

        int lower = std::numeric_limits<int>::max();
        int upper = std::numeric_limits<int>::min();
        for (const core::Index idx : nodes)
        {
            const int coordinate = inlet_profile_coordinate(profile, idx, nx, ny, nz, dim);
            lower = std::min(lower, coordinate);
            upper = std::max(upper, coordinate);
        }
        return inlet_profile_factors_for_range(profile, nodes, nx, ny, nz, dim, lower, upper);
    }

    /// 从统一描述符取回剖面参数，供坐标换算与全局范围归约共用。
    inline preprocessing::InletProfile inlet_profile_of(const BoundarySpec &spec)
    {
        preprocessing::InletProfile profile;
        profile.kind = spec.inlet_profile;
        profile.axis = spec.profile_axis;
        profile.ramp_steps = spec.ramp_steps;
        return profile;
    }

    namespace detail
    {
        inline std::vector<PatchNode> patch_from_axis(int axis, int wall_dir,
                                                      core::span<const core::Index> nodes,
                                                      core::Index nx, core::Index ny,
                                                      core::Index nz, int dim)
        {
            std::vector<PatchNode> patch;
            patch.reserve(nodes.size());

            const bool valid_axis = axis >= 0 && axis < dim;
            const bool valid_dir = wall_dir == 1 || wall_dir == -1;
            const core::Index stride = (axis == 0) ? 1 : (axis == 1 ? nx : nx * ny);
            const int extent = static_cast<int>(axis == 0 ? nx : (axis == 1 ? ny : nz));

            for (const core::Index idx : nodes)
            {
                PatchNode node;
                node.node = idx;
                if (valid_axis && valid_dir)
                {
                    const int coord =
                        static_cast<int>((idx / stride) % static_cast<core::Index>(extent));
                    const int donor_coord = coord + wall_dir;
                    if (donor_coord >= 0 && donor_coord < extent)
                    {
                        node.donor = idx + static_cast<core::Index>(wall_dir) * stride;
                        node.has_donor = true;
                    }
                }
                patch.push_back(node);
            }
            return patch;
        }
    } // namespace detail

    /**
     * @brief Build patch nodes from the nodes classified into one zone.
     *
     * A donor is only filled when the axis and direction are valid and the step
     * stays inside the grid; a condition that requires a donor then skips the node
     * instead of indexing out of bounds.
     */
    inline std::vector<PatchNode> patch_from_zone(const preprocessing::ZoneDescriptor &zone,
                                                  core::span<const core::Index> nodes,
                                                  core::Index nx, core::Index ny, core::Index nz,
                                                  int dim)
    {
        return detail::patch_from_axis(zone.wall_axis, zone.wall_dir, nodes, nx, ny, nz, dim);
    }

    /// Parse the scalar fields of a zone once into the representation-independent
    /// descriptor.  Patch geometry is attached later, once the local coordinate
    /// space of the target block is known.
    inline BoundarySpec make_boundary_spec_base(const preprocessing::ZoneDescriptor &zone,
                                                std::int16_t zone_id,
                                                BoundaryRole role = BoundaryRole::Other)
    {
        BoundarySpec spec;
        spec.name = zone.boundary_kind;
        if (!zone.boundary_kind.empty())
            spec.kind = parse_boundary_kind(zone.boundary_kind);
        spec.role = role;
        spec.velocity = {zone.velocity[0], zone.velocity[1], zone.velocity[2]};
        spec.ramp_steps = zone.profile.ramp_steps;
        spec.rho = zone.density;
        spec.axis = zone.wall_axis;
        spec.wall_dir = zone.wall_dir;
        spec.zone_id = zone_id;
        spec.inlet_profile = zone.profile.kind;
        spec.profile_axis = zone.profile.axis;
        spec.indicator = zone.indicator;
        spec.domain_min = zone.domain_min;
        spec.spacing = zone.dx;
        return spec;
    }

    /// Attach the patch of one block or global zone and expand the profile factors
    /// already computed by the caller.  Node order matches `nodes`.
    inline void attach_boundary_patch_with_factors(BoundarySpec &spec,
                                                   core::span<const core::Index> nodes,
                                                   core::Index nx, core::Index ny, core::Index nz,
                                                   int dim,
                                                   const std::vector<core::real_t> &factors)
    {
        spec.patch = detail::patch_from_axis(spec.axis, spec.wall_dir, nodes, nx, ny, nz, dim);
        spec.node_velocity.clear();
        if (!factors.empty())
        {
            spec.node_velocity.resize(spec.patch.size());
            for (std::size_t i = 0; i < spec.patch.size(); ++i)
                for (int d = 0; d < 3; ++d)
                    spec.node_velocity[i][d] = spec.velocity[d] * factors[i];
        }
    }

    /// Attach the patch using the profile span of `nodes` itself.
    inline void attach_boundary_patch(BoundarySpec &spec, core::span<const core::Index> nodes,
                                      core::Index nx, core::Index ny, core::Index nz, int dim)
    {
        const auto profile = inlet_profile_of(spec);
        const auto factors = inlet_profile_factors(profile, nodes, nx, ny, nz, dim);
        attach_boundary_patch_with_factors(spec, nodes, nx, ny, nz, dim, factors);
    }

    /// Attach the patch with an explicit global profile extent: a rank that only
    /// holds part of the zone still needs the global span to evaluate the profile.
    inline void attach_boundary_patch_with_profile_range(BoundarySpec &spec,
                                                         core::span<const core::Index> nodes,
                                                         core::Index nx, core::Index ny,
                                                         core::Index nz, int dim, int profile_min,
                                                         int profile_max)
    {
        const auto profile = inlet_profile_of(spec);
        const auto factors = inlet_profile_factors_for_range(profile, nodes, nx, ny, nz, dim,
                                                             profile_min, profile_max);
        attach_boundary_patch_with_factors(spec, nodes, nx, ny, nz, dim, factors);
    }

    inline BoundarySpec make_boundary_spec_with_factors(const preprocessing::ZoneDescriptor &zone,
                                                        core::span<const core::Index> nodes,
                                                        core::Index nx, core::Index ny,
                                                        core::Index nz, int dim,
                                                        std::int16_t zone_id, BoundaryRole role,
                                                        const std::vector<core::real_t> &factors)
    {
        BoundarySpec spec = make_boundary_spec_base(zone, zone_id, role);
        attach_boundary_patch_with_factors(spec, nodes, nx, ny, nz, dim, factors);
        return spec;
    }

    /// Full shared spec for one zone.  A representation-specific projector binds
    /// the condition implementation on top of these fields.
    inline BoundarySpec make_boundary_spec(const preprocessing::ZoneDescriptor &zone,
                                           core::span<const core::Index> nodes, core::Index nx,
                                           core::Index ny, core::Index nz, int dim,
                                           std::int16_t zone_id,
                                           BoundaryRole role = BoundaryRole::Other)
    {
        BoundarySpec spec = make_boundary_spec_base(zone, zone_id, role);
        attach_boundary_patch(spec, nodes, nx, ny, nz, dim);
        return spec;
    }

    /// Build the spec with an explicit profile extent: a rank that only holds part
    /// of the zone still needs the global span to evaluate the inlet profile.
    inline BoundarySpec make_boundary_spec_with_profile_range(
        const preprocessing::ZoneDescriptor &zone, core::span<const core::Index> nodes,
        core::Index nx, core::Index ny, core::Index nz, int dim, std::int16_t zone_id,
        BoundaryRole role, int profile_min, int profile_max)
    {
        BoundarySpec spec = make_boundary_spec_base(zone, zone_id, role);
        attach_boundary_patch_with_profile_range(spec, nodes, nx, ny, nz, dim, profile_min,
                                                 profile_max);
        return spec;
    }

} // namespace opencal::boundaries
