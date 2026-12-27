#pragma once
// ============================================================================
//  cut_link_plan.hpp — block-local cut-link construction from preprocessing output
// ============================================================================
//
//  Preprocessing owns the per-block solid mask; a representation that needs
//  cut links (the moment engine today) builds its plan on each local block
//  from that block's flag and solid fields.  Only cells in the block memory
//  (including halo) are visited, so the geometry and link storage follow the
//  block rather than the global grid.
//
//  Two kinds of walls coexist in one plan:
//    * BounceBack / MovingWall nodes  → half-way links (q = 1/2, staircase)
//    * CurvedWall nodes               → sub-grid links (q from the fluid node,
//                                       resolved against the zone indicator)
//  The sub-grid links carry the real surface position, which is what makes the
//  O(dx) stair-step error of a curved obstacle disappear.

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/domain/block_geometry.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/preprocessing/link_detector.hpp>
#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace opencal::preprocessing
{
    /// Cut links owned by one block's interior fluid nodes, already mapped to
    /// the block's memory indices.  `error` stays empty unless a wall node
    /// adjacent to an owned fluid node cannot be addressed inside the block.
    struct BlockCutLinkPlan
    {
        std::vector<core::SurfaceData> links;
        std::string error;

        bool ok() const
        {
            return error.empty();
        }
    };

    /// Build the cut-link plan for one local block.
    ///
    /// A link belongs to the block that owns its fluid node; the wall node is
    /// resolved through the block memory (its halo or a wrapped periodic image)
    /// while surface parameters use global lattice coordinates.  Link order
    /// matches a global scan filtered to this block: half-way links ordered by
    /// wall global index then direction, followed by curved links in zone order
    /// with the same per-zone ordering.
    template <class Lattice>
    BlockCutLinkPlan build_block_cut_link_plan(const std::vector<ZoneDescriptor> &zones,
                                               const domain::FlagField &local_flags,
                                               core::span<const std::uint8_t> local_solid,
                                               const domain::BlockDomain &block,
                                               const GridSpec &global_grid)
    {
        BlockCutLinkPlan result;
        const core::Index total = block.total_nodes();
        if (local_flags.num_nodes() != total ||
            local_solid.size() != static_cast<std::size_t>(total))
        {
            result.error = "block " + std::to_string(block.block_id()) +
                           " cut-link inputs do not match its memory size";
            return result;
        }

        const bool has_solid_zone =
            std::any_of(zones.begin(), zones.end(),
                        [](const ZoneDescriptor &zone) { return core::is_solid(zone.flag_type); });
        if (!has_solid_zone || total == 0)
            return result;

        const domain::GridGeometry global_geometry(global_grid);
        const domain::BlockGeometry block_geometry(block, global_geometry);
        const std::array<bool, 3> periodic{global_geometry.periodic(0), global_geometry.periodic(1),
                                           global_geometry.periodic(2)};
        const std::array<int, 3> extent{global_geometry.dims().x, global_geometry.dims().y,
                                        global_geometry.dims().z};
        const std::array<int, 3> block_inner_extent{
            static_cast<int>(block.nx() - 2 * block.halo_x()),
            static_cast<int>(block.ny() - 2 * block.halo_y()),
            static_cast<int>(block.nz() - 2 * block.halo_z())};
        const std::array<int, 3> block_halo{block.halo_x(), block.halo_y(), block.halo_z()};
        for (int axis = 0; axis < Lattice::D; ++axis)
        {
            if (block_halo[axis] == 0 && block_inner_extent[axis] < extent[axis])
            {
                result.error = "block " + std::to_string(block.block_id()) +
                               " has no halo across a decomposed axis; its halo is too thin "
                               "to build cut links that cross the block boundary";
                return result;
            }
        }
        const bool has_curved =
            std::any_of(zones.begin(), zones.end(), [](const ZoneDescriptor &zone)
                        { return zone.flag_type == NodeFlag::SOLID_CURVED && zone.indicator; });
        const bool needs_periodic_image_check =
            (periodic[0] && static_cast<int>(block.nx()) > extent[0]) ||
            (periodic[1] && static_cast<int>(block.ny()) > extent[1]) ||
            (periodic[2] && static_cast<int>(block.nz()) > extent[2]);

        struct OrderedLink
        {
            core::Index wall_global = 0;
            int direction = 0;
            core::SurfaceData link;
        };
        const auto link_order = [](const OrderedLink &lhs, const OrderedLink &rhs)
        {
            if (lhs.wall_global != rhs.wall_global)
                return lhs.wall_global < rhs.wall_global;
            return lhs.direction < rhs.direction;
        };

        const auto format_cell = [](const core::LatticeIndex &cell)
        {
            return "(" + std::to_string(cell.x) + ", " + std::to_string(cell.y) + ", " +
                   std::to_string(cell.z) + ")";
        };
        const auto on_non_periodic_face = [&](const std::array<int, 3> &coords)
        {
            for (int axis = 0; axis < Lattice::D; ++axis)
                if (!periodic[axis] && (coords[axis] == 0 || coords[axis] == extent[axis] - 1))
                    return true;
            return false;
        };
        const auto canonical_wall_index = [&](const core::LatticeIndex &global_cell,
                                              core::Index local_index,
                                              core::Index &wall_index) -> bool
        {
            const domain::MemoryLookup lookup = block_geometry.to_memory(global_cell);
            if (!lookup.ok())
            {
                result.error = "cut link wall node " +
                               std::to_string(global_geometry.flat_index(global_cell)) +
                               " at global coordinate " + format_cell(global_cell) + " ";
                if (lookup.status == domain::MemoryLookupStatus::Ambiguous)
                    result.error += "has more than one periodic image in the memory of block " +
                                    std::to_string(block.block_id());
                else
                    result.error +=
                        "lies outside the memory of block " + std::to_string(block.block_id());
                return false;
            }
            if (lookup.index != local_index)
                return false;
            wall_index = local_index;
            return true;
        };

        std::vector<OrderedLink> half_way_links;
        block_geometry.for_each_memory_cell(
            [&](const core::LatticeIndex &, const core::LatticeIndex &global_cell,
                core::Index local_index)
            {
                if (!result.error.empty())
                    return;
                if (!global_geometry.box().contains(global_cell))
                    return;
                if (local_solid[static_cast<std::size_t>(local_index)] == 0)
                    return;
                core::Index wall_index = local_index;
                if (needs_periodic_image_check &&
                    !canonical_wall_index(global_cell, local_index, wall_index))
                    return;

                const std::array<int, 3> wall_coords{global_cell.x, global_cell.y, global_cell.z};
                for (int direction = 0; direction < Lattice::Q; ++direction)
                {
                    bool is_rest = true;
                    for (int axis = 0; axis < Lattice::D; ++axis)
                        is_rest = is_rest && (Lattice::c_at(direction, axis) == 0);
                    if (is_rest)
                        continue;

                    std::array<int, 3> fluid_coords = wall_coords;
                    bool outside = false;
                    for (int axis = 0; axis < Lattice::D; ++axis)
                    {
                        fluid_coords[axis] += Lattice::c_at(direction, axis);
                        if (fluid_coords[axis] < 0)
                        {
                            if (!periodic[axis])
                            {
                                outside = true;
                                break;
                            }
                            fluid_coords[axis] += extent[axis];
                        }
                        else if (fluid_coords[axis] >= extent[axis])
                        {
                            if (!periodic[axis])
                            {
                                outside = true;
                                break;
                            }
                            fluid_coords[axis] -= extent[axis];
                        }
                    }
                    if (outside || on_non_periodic_face(fluid_coords))
                        continue;

                    const core::LatticeIndex fluid_global{fluid_coords[0], fluid_coords[1],
                                                          fluid_coords[2]};
                    if (!block_geometry.owns_inner(fluid_global))
                        continue;
                    const domain::MemoryLookup fluid_lookup =
                        block_geometry.to_memory_unwrapped(fluid_global);
                    if (!fluid_lookup.ok())
                    {
                        result.error = "cut link fluid node " +
                                       std::to_string(global_geometry.flat_index(fluid_global)) +
                                       " at global coordinate " + format_cell(fluid_global) +
                                       " cannot be addressed in block " +
                                       std::to_string(block.block_id());
                        return;
                    }
                    if (local_solid[static_cast<std::size_t>(fluid_lookup.index)] != 0)
                        continue;
                    if (has_curved && local_flags.get_flag(wall_index) == NodeFlag::SOLID_CURVED)
                        continue;

                    core::SurfaceData link;
                    link.wall_idx = wall_index;
                    link.fluid_idx = fluid_lookup.index;
                    link.direction = direction;
                    link.q = core::real_t(0.5);
                    link.zone_id = 0;
                    half_way_links.push_back(
                        {global_geometry.flat_index(global_cell), direction, link});
                }
            });
        if (!result.error.empty())
            return result;

        std::sort(half_way_links.begin(), half_way_links.end(), link_order);
        result.links.reserve(half_way_links.size());
        for (OrderedLink &entry : half_way_links)
            result.links.push_back(std::move(entry.link));

        if (!has_curved)
            return result;

        for (const ZoneDescriptor &zone : zones)
        {
            if (zone.flag_type != NodeFlag::SOLID_CURVED || !zone.indicator)
                continue;

            std::vector<OrderedLink> zone_links;
            block_geometry.for_each_memory_cell(
                [&](const core::LatticeIndex &, const core::LatticeIndex &global_cell,
                    core::Index local_index)
                {
                    if (!result.error.empty())
                        return;
                    if (!global_geometry.box().contains(global_cell))
                        return;
                    if (local_flags.get_flag(local_index) != NodeFlag::SOLID_CURVED)
                        return;
                    core::Index wall_index = local_index;
                    if (needs_periodic_image_check &&
                        !canonical_wall_index(global_cell, local_index, wall_index))
                        return;

                    const std::array<int, 3> wall_coords{global_cell.x, global_cell.y,
                                                         global_cell.z};
                    for (int direction = 0; direction < Lattice::Q; ++direction)
                    {
                        bool is_rest = true;
                        for (int axis = 0; axis < Lattice::D; ++axis)
                            is_rest = is_rest && (Lattice::c_at(direction, axis) == 0);
                        if (is_rest)
                            continue;

                        std::array<int, 3> fluid_coords = wall_coords;
                        bool usable = true;
                        for (int axis = 0; axis < Lattice::D; ++axis)
                        {
                            fluid_coords[axis] += Lattice::c_at(direction, axis);
                            if (fluid_coords[axis] < 0 || fluid_coords[axis] >= extent[axis])
                            {
                                if (!periodic[axis])
                                {
                                    usable = false;
                                    break;
                                }
                                fluid_coords[axis] =
                                    (fluid_coords[axis] + extent[axis]) % extent[axis];
                            }
                            if (!periodic[axis] &&
                                (fluid_coords[axis] == 0 || fluid_coords[axis] == extent[axis] - 1))
                            {
                                usable = false;
                                break;
                            }
                        }
                        if (!usable)
                            continue;

                        const core::LatticeIndex fluid_global{fluid_coords[0], fluid_coords[1],
                                                              fluid_coords[2]};
                        if (!block_geometry.owns_inner(fluid_global))
                            continue;
                        const domain::MemoryLookup fluid_lookup =
                            block_geometry.to_memory_unwrapped(fluid_global);
                        if (!fluid_lookup.ok())
                        {
                            result.error =
                                "cut link fluid node " +
                                std::to_string(global_geometry.flat_index(fluid_global)) +
                                " at global coordinate " + format_cell(fluid_global) +
                                " cannot be addressed in block " + std::to_string(block.block_id());
                            return;
                        }
                        if (local_flags.get_flag(fluid_lookup.index) != NodeFlag::FLUID)
                            continue;

                        core::SurfaceData link;
                        link.wall_idx = wall_index;
                        link.fluid_idx = fluid_lookup.index;
                        link.direction = direction;
                        LinkDetector<Lattice>::compute_surface_parameters(
                            link, *zone.indicator, zone.domain_min, zone.dx, global_cell,
                            fluid_global);
                        link.zone_id = 0;
                        zone_links.push_back(
                            {global_geometry.flat_index(global_cell), direction, link});
                    }
                });
            if (!result.error.empty())
                return result;

            std::sort(zone_links.begin(), zone_links.end(), link_order);
            result.links.reserve(result.links.size() + zone_links.size());
            for (OrderedLink &entry : zone_links)
                result.links.push_back(std::move(entry.link));
        }

        return result;
    }

} // namespace opencal::preprocessing
