#pragma once
// ============================================================================
//  zone_boundary.hpp — zone descriptor → shared boundary spec
// ============================================================================
//
//  Turning a zone into a patch is representation-independent: the patch nodes
//  are the zone's classified nodes and the donor is one step toward the
//  interior.  Both builders call this helper so patch geometry, axis handling
//  and donor bounds are defined once.

#include <OpenCAL/boundaries/boundary_spec.hpp>
#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace opencal::boundaries {

/**
 * @brief 逐节点入口速度系数；空表示均匀入口。
 *
 * 剖面范围取 patch 自身在剖面轴上的跨度，所以不需要额外的几何参数：
 * zone 给的 velocity 是平均速度，两端系数为 0、中心 1.5 倍，平均流量不变。
 * 两个表示共用这一份采样，避免各自解释“抛物线入口”。
 */
inline std::vector<core::real_t> inlet_profile_factors(
    const preprocessing::InletProfile &profile,
    core::span<const core::Index> nodes,
    core::Index nx, core::Index ny, core::Index nz, int dim)
{
    if (profile.kind != "parabolic")
        return {};
    if (nodes.empty())
        return {};
    if (profile.axis < 0 || profile.axis >= dim)
        return {};

    const int axis = profile.axis;
    const core::Index stride = (axis == 0) ? 1 : (axis == 1 ? nx : nx * ny);
    const auto extent = static_cast<core::Index>(axis == 0 ? nx : (axis == 1 ? ny : nz));

    auto coord_of = [&](core::Index idx) {
        return static_cast<int>((idx / stride) % extent);
    };

    int lo = std::numeric_limits<int>::max();
    int hi = std::numeric_limits<int>::min();
    for (const core::Index idx : nodes) {
        const int coord = coord_of(idx);
        lo = std::min(lo, coord);
        hi = std::max(hi, coord);
    }
    // 单层 patch 沿剖面轴没有跨度，剖面退化为均匀入口。
    if (hi <= lo)
        return {};

    const auto height = static_cast<core::real_t>(hi - lo + 1);
    std::vector<core::real_t> factors(nodes.size());
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        const auto s = (static_cast<core::real_t>(coord_of(nodes[i]) - lo) +
                        core::real_t(0.5)) / height;
        factors[i] = core::real_t(6) * s * (core::real_t(1) - s);
    }
    return factors;
}

/**
 * @brief Build patch nodes from the nodes classified into one zone.
 *
 * A donor is only filled when the axis and direction are valid and the step
 * stays inside the grid; a condition that requires a donor then skips the node
 * instead of indexing out of bounds.
 */
inline std::vector<PatchNode> patch_from_zone(
    const preprocessing::ZoneDescriptor &zone,
    core::span<const core::Index> nodes,
    core::Index nx, core::Index ny, core::Index nz, int dim)
{
    std::vector<PatchNode> patch;
    patch.reserve(nodes.size());

    const int axis = zone.wall_axis;
    const bool valid_axis = axis >= 0 && axis < dim;
    const bool valid_dir = zone.wall_dir == 1 || zone.wall_dir == -1;
    const core::Index stride =
        (axis == 0) ? 1 : (axis == 1 ? nx : nx * ny);
    const int extent = static_cast<int>(
        axis == 0 ? nx : (axis == 1 ? ny : nz));

    for (const core::Index idx : nodes) {
        PatchNode node;
        node.node = idx;
        if (valid_axis && valid_dir) {
            const int coord = static_cast<int>(
                (idx / stride) % static_cast<core::Index>(extent));
            const int donor_coord = coord + zone.wall_dir;
            if (donor_coord >= 0 && donor_coord < extent) {
                node.donor =
                    idx + static_cast<core::Index>(zone.wall_dir) * stride;
                node.has_donor = true;
            }
        }
        patch.push_back(node);
    }
    return patch;
}

/// Full shared spec for one zone.  A representation-specific builder adds its
/// own kind tag on top of these fields.
inline BoundarySpec make_boundary_spec(
    const preprocessing::ZoneDescriptor &zone,
    core::span<const core::Index> nodes,
    core::Index nx, core::Index ny, core::Index nz, int dim,
    std::int16_t zone_id, BoundaryRole role = BoundaryRole::Other)
{
    BoundarySpec spec;
    spec.name = zone.boundary_kind;
    spec.role = role;
    spec.patch = patch_from_zone(zone, nodes, nx, ny, nz, dim);
    spec.velocity = {zone.velocity[0], zone.velocity[1], zone.velocity[2]};
    spec.ramp_steps = zone.profile.ramp_steps;
    const auto factors = inlet_profile_factors(zone.profile, nodes, nx, ny, nz, dim);
    if (!factors.empty()) {
        spec.node_velocity.resize(spec.patch.size());
        for (std::size_t i = 0; i < spec.patch.size(); ++i)
            for (int d = 0; d < 3; ++d)
                spec.node_velocity[i][d] = spec.velocity[d] * factors[i];
    }
    spec.rho = zone.density;
    spec.axis = zone.wall_axis;
    spec.wall_dir = zone.wall_dir;
    spec.zone_id = zone_id;
    return spec;
}

} // namespace opencal::boundaries
