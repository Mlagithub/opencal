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
// O(dx) stair-step error of a curved obstacle disappear.

#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/core/types.hpp>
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

    namespace cut_link_detail
    {
        struct OrderedLink
        {
            core::Index wall_global = 0;
            int direction = 0;
            core::SurfaceData link;
        };

        inline bool link_before(const OrderedLink &lhs, const OrderedLink &rhs)
        {
            if (lhs.wall_global != rhs.wall_global)
                return lhs.wall_global < rhs.wall_global;
            return lhs.direction < rhs.direction;
        }

        /// Inner memory ranges and topology of one block, resolved once per plan.
        struct BlockScan
        {
            int nx = 0;
            int ny = 0;
            int nz = 0;
            int inner_begin[3] = {0, 0, 0};
            int inner_end[3] = {0, 0, 0};
            std::array<bool, 3> periodic{false, false, false};
            std::array<int, 3> extent{0, 0, 0};
        };

        /// Memory neighbour of `cell` on the -c(direction) side.
        ///
        /// A decomposed periodic axis carries its neighbour in the halo.  When
        /// the block memory is exactly one period wide (single block along that
        /// axis, no halo) the neighbour wraps inside the memory array instead.
        /// Returns false when the neighbour falls outside the block memory.
        template <class Lattice>
        inline bool memory_neighbor(const BlockScan &scan, const core::LatticeIndex &cell,
                                    int direction, core::LatticeIndex &out)
        {
            int p[3] = {cell.x, cell.y, cell.z};
            const int counts[3] = {scan.nx, scan.ny, scan.nz};
            for (int axis = 0; axis < 3; ++axis)
            {
                const int step = axis < Lattice::D ? Lattice::c_at(direction, axis) : 0;
                p[axis] -= step;
                if (p[axis] < 0 || p[axis] >= counts[axis])
                {
                    if (scan.periodic[axis] && counts[axis] == scan.extent[axis])
                    {
                        p[axis] = ((p[axis] % counts[axis]) + counts[axis]) % counts[axis];
                    }
                    else
                    {
                        return false;
                    }
                }
            }
            out = core::LatticeIndex{p[0], p[1], p[2]};
            return true;
        }

        template <class Lattice>
        inline bool on_non_periodic_face(const BlockScan &scan, const core::LatticeIndex &coords)
        {
            for (int axis = 0; axis < Lattice::D; ++axis)
            {
                const int coordinate = axis == 0 ? coords.x : (axis == 1 ? coords.y : coords.z);
                if (!scan.periodic[axis] &&
                    (coordinate == 0 || coordinate == scan.extent[axis] - 1))
                    return true;
            }
            return false;
        }

        /// Append the curved-wall links of one zone, ordered by wall global
        /// index then direction.  The fluid cell owns the link, and the wall is
        /// its memory neighbour on the -c(direction) side.
        template <class Lattice>
        inline void append_curved_links(std::vector<core::SurfaceData> &out,
                                        const IGeometryIndicator &indicator,
                                        const core::Vector<core::real_t, 3> &domain_min,
                                        const core::Vector<core::real_t, 3> &spacing,
                                        const domain::FlagField &local_flags,
                                        const domain::BlockGeometry &block_geometry,
                                        const domain::GridGeometry &global_geometry,
                                        const BlockScan &scan)
        {
            std::vector<OrderedLink> zone_links;
            for (int lz = scan.inner_begin[2]; lz < scan.inner_end[2]; ++lz)
            {
                for (int ly = scan.inner_begin[1]; ly < scan.inner_end[1]; ++ly)
                {
                    for (int lx = scan.inner_begin[0]; lx < scan.inner_end[0]; ++lx)
                    {
                        const core::Index fluid_index = core::lattice_flat_index(
                            core::LatticeIndex{lx, ly, lz}, scan.nx, scan.ny);
                        if (local_flags.get_flag(fluid_index) != NodeFlag::FLUID)
                            continue;
                        const core::LatticeIndex fluid_global =
                            block_geometry.to_global(core::LatticeIndex{lx, ly, lz});
                        if (on_non_periodic_face<Lattice>(scan, fluid_global))
                            continue;

                        for (int direction = 0; direction < Lattice::Q; ++direction)
                        {
                            bool is_rest = true;
                            for (int axis = 0; axis < Lattice::D; ++axis)
                                is_rest = is_rest && (Lattice::c_at(direction, axis) == 0);
                            if (is_rest)
                                continue;
                            core::LatticeIndex wall_cell;
                            if (!memory_neighbor<Lattice>(scan, core::LatticeIndex{lx, ly, lz},
                                                          direction, wall_cell))
                                continue;
                            const core::Index wall_index =
                                core::lattice_flat_index(wall_cell, scan.nx, scan.ny);
                            if (local_flags.get_flag(wall_index) != NodeFlag::SOLID_CURVED)
                                continue;

                            const core::LatticeIndex wall_global =
                                block_geometry.to_global(wall_cell);
                            core::SurfaceData link;
                            link.wall_idx = wall_index;
                            link.fluid_idx = fluid_index;
                            link.direction = direction;
                            LinkDetector<Lattice>::compute_surface_parameters(
                                link, indicator, domain_min, spacing, wall_global, fluid_global);
                            link.zone_id = 0;
                            zone_links.push_back(
                                {global_geometry.flat_index(wall_global), direction, link});
                        }
                    }
                }
            }
            std::sort(zone_links.begin(), zone_links.end(), link_before);
            out.reserve(out.size() + zone_links.size());
            for (OrderedLink &entry : zone_links)
                out.push_back(std::move(entry.link));
        }

        inline BlockScan make_scan(const domain::BlockDomain &block, const GridSpec &global_grid)
        {
            const domain::GridGeometry global_geometry(global_grid);
            BlockScan scan;
            scan.nx = static_cast<int>(block.nx());
            scan.ny = static_cast<int>(block.ny());
            scan.nz = static_cast<int>(block.nz());
            scan.inner_begin[0] = static_cast<int>(block.inner_x_begin());
            scan.inner_begin[1] = static_cast<int>(block.inner_y_begin());
            scan.inner_begin[2] = static_cast<int>(block.inner_z_begin());
            scan.inner_end[0] = static_cast<int>(block.inner_x_end());
            scan.inner_end[1] = static_cast<int>(block.inner_y_end());
            scan.inner_end[2] = static_cast<int>(block.inner_z_end());
            scan.periodic = {global_geometry.periodic(0), global_geometry.periodic(1),
                             global_geometry.periodic(2)};
            scan.extent = {global_geometry.dims().x, global_geometry.dims().y,
                           global_geometry.dims().z};
            return scan;
        }
    } // namespace cut_link_detail

    /// Curved-wall links of one zone on one block.
    ///
    /// The distribution representation's curved wall owns a single zone
    /// indicator rather than the whole zone list, so it asks for exactly the
    /// links that zone produces.  The scan, ordering and surface parameters
    /// are the same as in build_block_cut_link_plan.
    template <class Lattice>
    BlockCutLinkPlan build_block_curved_links(const IGeometryIndicator &indicator,
                                              const core::Vector<core::real_t, 3> &domain_min,
                                              const core::Vector<core::real_t, 3> &spacing,
                                              const domain::FlagField &local_flags,
                                              const domain::BlockDomain &block,
                                              const GridSpec &global_grid)
    {
        BlockCutLinkPlan result;
        if (local_flags.num_nodes() != block.total_nodes())
        {
            result.error = "block " + std::to_string(block.block_id()) +
                           " curved-wall inputs do not match its memory size";
            return result;
        }
        const domain::GridGeometry global_geometry(global_grid);
        const domain::BlockGeometry block_geometry(block, global_geometry);
        const cut_link_detail::BlockScan scan = cut_link_detail::make_scan(block, global_grid);
        cut_link_detail::append_curved_links<Lattice>(result.links, indicator, domain_min, spacing,
                                                      local_flags, block_geometry, global_geometry,
                                                      scan);
        return result;
    }

    /// Build the cut-link plan for one local block.
    ///
    /// A link belongs to the block that owns its fluid node.  The scan walks
    /// the block's inner fluid cells and takes the wall as the memory
    /// neighbour on the opposite side of each lattice direction, so a link
    /// always joins two memory cells of this block that are actually adjacent
    /// in the stored array — including the halo image at a periodic seam and
    /// blocks whose memory spans more than one periodic image (halo thicker
    /// than one cell).  Resolving the wall through a single global coordinate
    /// cannot tell those images apart.
    ///
    /// Surface parameters use global lattice coordinates.  Link order matches
    /// a global scan filtered to this block: half-way links ordered by wall
    /// global index then direction, followed by curved links in zone order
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

        const cut_link_detail::BlockScan scan = cut_link_detail::make_scan(block, global_grid);
        const int nx = scan.nx;
        const int ny = scan.ny;
        const int nz = scan.nz;

        std::vector<cut_link_detail::OrderedLink> half_way_links;
        for (int lz = scan.inner_begin[2]; lz < scan.inner_end[2]; ++lz)
        {
            for (int ly = scan.inner_begin[1]; ly < scan.inner_end[1]; ++ly)
            {
                for (int lx = scan.inner_begin[0]; lx < scan.inner_end[0]; ++lx)
                {
                    const core::Index fluid_index =
                        core::lattice_flat_index(core::LatticeIndex{lx, ly, lz}, nx, ny);
                    if (local_solid[static_cast<std::size_t>(fluid_index)] != 0)
                        continue;
                    const core::LatticeIndex fluid_global =
                        block_geometry.to_global(core::LatticeIndex{lx, ly, lz});
                    if (cut_link_detail::on_non_periodic_face<Lattice>(scan, fluid_global))
                        continue;

                    for (int direction = 0; direction < Lattice::Q; ++direction)
                    {
                        bool is_rest = true;
                        for (int axis = 0; axis < Lattice::D; ++axis)
                            is_rest = is_rest && (Lattice::c_at(direction, axis) == 0);
                        if (is_rest)
                            continue;
                        core::LatticeIndex wall_cell;
                        if (!cut_link_detail::memory_neighbor<Lattice>(
                                scan, core::LatticeIndex{lx, ly, lz}, direction, wall_cell))
                            continue;
                        const core::Index wall_index = core::lattice_flat_index(wall_cell, nx, ny);
                        if (local_solid[static_cast<std::size_t>(wall_index)] == 0)
                            continue;
                        if (has_curved &&
                            local_flags.get_flag(wall_index) == NodeFlag::SOLID_CURVED)
                            continue;

                        const core::LatticeIndex wall_global = block_geometry.to_global(wall_cell);
                        core::SurfaceData link;
                        link.wall_idx = wall_index;
                        link.fluid_idx = fluid_index;
                        link.direction = direction;
                        link.q = core::real_t(0.5);
                        link.zone_id = 0;
                        half_way_links.push_back(
                            {global_geometry.flat_index(wall_global), direction, link});
                    }
                }
            }
        }

        std::sort(half_way_links.begin(), half_way_links.end(), cut_link_detail::link_before);
        result.links.reserve(half_way_links.size());
        for (cut_link_detail::OrderedLink &entry : half_way_links)
            result.links.push_back(std::move(entry.link));

        if (!has_curved)
            return result;

        for (const ZoneDescriptor &zone : zones)
        {
            if (zone.flag_type != NodeFlag::SOLID_CURVED || !zone.indicator)
                continue;
            cut_link_detail::append_curved_links<Lattice>(result.links, *zone.indicator,
                                                          zone.domain_min, zone.dx, local_flags,
                                                          block_geometry, global_geometry, scan);
        }

        return result;
    }

} // namespace opencal::preprocessing
