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

#include <cstdint>
#include <vector>

namespace opencal::boundaries {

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
    spec.rho = zone.density;
    spec.axis = zone.wall_axis;
    spec.wall_dir = zone.wall_dir;
    spec.zone_id = zone_id;
    return spec;
}

} // namespace opencal::boundaries
