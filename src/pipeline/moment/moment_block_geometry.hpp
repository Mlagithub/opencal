#pragma once
// ============================================================================
//  moment_block_geometry.hpp — block-local geometry for the moment assembly
// ============================================================================
//
//  The moment kernel addresses nodes by local storage index while the
//  preprocessing, cut-link plan and zone tables speak global grid indices.
//  Every conversion between the two has to account for the halo offset:
//  local memory coordinate i covers global coordinate off + i - halo, so a
//  block's own first cell is at memory coordinate halo.  Getting that offset
//  wrong silently moves a wall or a donor one cell off.
//
//  The helpers below are the single definition of the mapping, cut-link
//  partition and boundary projection.  They are pure geometry over
//  BlockDomain values so assembly and the unit tests exercise the same code.
//
//  The cut-link and zone tables describe the whole grid on every rank, while
//  a rank only owns a subset of the blocks.  Separating the global block set
//  from the local one lets a node hosted by another rank be skipped without
//  weakening the check that every global node is covered by some block.  A
//  periodic global axis also wraps a wall across the domain seam into the
//  owner block's halo, so the reverse mapping considers the neighbouring
//  periodic images instead of assuming the unwrapped coordinate alone.

#include <OpenCAL/boundaries/moment/boundary.hpp>
#include <OpenCAL/core/enums.hpp>
#include <OpenCAL/core/geometry_data/surface_data.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/domain/flag_field.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace opencal::pipeline::moment_geometry
{

/// Global grid extents and periodicity used to decode flat global indices and
/// to place a wrapped neighbour cell into a block's halo.
///
/// A periodic axis may hold the opposite end of the domain in a halo layer,
/// so a global coordinate has one image per period that can fall inside the
/// block memory.
struct GlobalExtent
{
    core::Index nx = 0;
    core::Index ny = 0;
    core::Index nz = 1;
    bool per_x = false;
    bool per_y = false;
    bool per_z = false;
};

/// The global block decomposition together with the subset a rank holds
/// locally.
///
/// The cut-link plan and zone tables cover the whole grid on every rank, so
/// the global set is what decides whether a node has an owner at all.  The
/// local set only selects which owners this rank has to map and validate;
/// an owner missing from it belongs to another rank and is skipped.
struct BlockLayout
{
    std::vector<domain::BlockDomain> global_domains;
    std::vector<domain::BlockDomain> local_domains;
    /// Owner rank of each element of global_domains.  Empty means a
    /// single-rank assembly where every global block belongs to rank 0.
    std::vector<int> owner_ranks;
};

/// Global lattice coordinates of a flat global node index.
inline void global_coords(core::Index idx, core::Index nx, core::Index ny,
                          int &gx, int &gy, int &gz)
{
    const core::Index plane = nx * ny;
    gx = static_cast<int>(idx % nx);
    gy = static_cast<int>((idx / nx) % ny);
    gz = static_cast<int>(idx / plane);
}

/// Outcome of mapping a global coordinate into one block's memory.  Keeping
/// "no candidate" apart from "several periodic images fit" matters because
/// the two failures need different configuration fixes.
enum class MemoryMapStatus
{
    Found,
    NotFound,
    Ambiguous,
};

struct MemoryMap
{
    MemoryMapStatus status = MemoryMapStatus::NotFound;
    core::Index index = 0;
    bool ok() const { return status == MemoryMapStatus::Found; }
};

/// Local memory index of a global coordinate, halo cells included.
///
/// Only periodic global axes contribute shifted candidates (gx + k*N with
/// k in {-1, 0, 1}); a non-periodic axis has the single candidate k = 0.  A
/// coordinate is accepted only when exactly one candidate lies inside the
/// block memory: a periodic halo at the lower edge of a block holds the cell
/// wrapped from the opposite end, while two candidates mean the block covers
/// more than one period and the mapping is undefined.  Reporting this as
/// Ambiguous instead of taking the first image is deliberate: on a very small
/// periodic decomposed grid both images look valid, and guessing would hide
/// a wall/patch mapping that cannot be represented uniquely in block memory.
inline MemoryMap memory_index_of_global(const domain::BlockDomain &bd,
                                        int gx, int gy, int gz,
                                        const GlobalExtent &extent)
{
    const int off_x = static_cast<int>(bd.off_x());
    const int off_y = static_cast<int>(bd.off_y());
    const int off_z = static_cast<int>(bd.off_z());
    const int halo_x = bd.halo_x();
    const int halo_y = bd.halo_y();
    const int halo_z = bd.halo_z();
    const int local_nx = static_cast<int>(bd.nx());
    const int local_ny = static_cast<int>(bd.ny());
    const int local_nz = static_cast<int>(bd.nz());

    const bool wrap_x = extent.per_x && extent.nx > 0;
    const bool wrap_y = extent.per_y && extent.ny > 0;
    const bool wrap_z = extent.per_z && extent.nz > 0;
    const int period_x = static_cast<int>(extent.nx);
    const int period_y = static_cast<int>(extent.ny);
    const int period_z = static_cast<int>(extent.nz);

    int matches = 0;
    core::Index found = 0;
    for (int kx = wrap_x ? -1 : 0; kx <= (wrap_x ? 1 : 0); ++kx)
    {
        for (int ky = wrap_y ? -1 : 0; ky <= (wrap_y ? 1 : 0); ++ky)
        {
            for (int kz = wrap_z ? -1 : 0; kz <= (wrap_z ? 1 : 0); ++kz)
            {
                const int lx =
                    gx + kx * period_x - off_x + halo_x;
                const int ly =
                    gy + ky * period_y - off_y + halo_y;
                const int lz =
                    gz + kz * period_z - off_z + halo_z;
                if (lx < 0 || lx >= local_nx)
                    continue;
                if (ly < 0 || ly >= local_ny)
                    continue;
                if (lz < 0 || lz >= local_nz)
                    continue;
                ++matches;
                found = bd.coord_to_index(lx, ly, lz);
            }
        }
    }

    if (matches == 1)
        return {MemoryMapStatus::Found, found};
    if (matches > 1)
        return {MemoryMapStatus::Ambiguous, 0};
    return {MemoryMapStatus::NotFound, 0};
}

/// Non-periodic mapping: a coordinate only matches its own unwrapped image.
/// Used where wrap was already ruled out or not part of the contract, such as
/// a cut link's fluid node, which the owner search has proven to be interior.
inline std::optional<core::Index>
memory_index_of_global(const domain::BlockDomain &bd, int gx, int gy, int gz)
{
    const MemoryMap mapping =
        memory_index_of_global(bd, gx, gy, gz, GlobalExtent{});
    if (!mapping.ok())
        return std::nullopt;
    return mapping.index;
}

/// True when the global coordinate falls in the block's interior (the
/// halo-trimmed local range).  Block interiors partition the global grid, so
/// exactly one block answers true for every global cell.
///
/// Periodicity does not widen an interior: a wrapped image belongs either to
/// the same block under the same interior coordinate or to another block, and
/// treating a halo image as interior would turn a cross-block donor into a
/// legal one.
inline bool contains_inner(const domain::BlockDomain &bd, int gx, int gy,
                           int gz)
{
    const int lx = gx - static_cast<int>(bd.off_x()) + bd.halo_x();
    const int ly = gy - static_cast<int>(bd.off_y()) + bd.halo_y();
    const int lz = gz - static_cast<int>(bd.off_z()) + bd.halo_z();
    return lx >= static_cast<int>(bd.inner_x_begin()) &&
           lx < static_cast<int>(bd.inner_x_end()) &&
           ly >= static_cast<int>(bd.inner_y_begin()) &&
           ly < static_cast<int>(bd.inner_y_end()) &&
           lz >= static_cast<int>(bd.inner_z_begin()) &&
           lz < static_cast<int>(bd.inner_z_end());
}

/// Index of the block in `layout.global_domains` whose interior contains the
/// global cell, or nullopt when no block covers it.  Interiors are disjoint
/// boxes, so at most one block can match.
inline std::optional<std::size_t>
global_owner_of(const BlockLayout &layout, int gx, int gy, int gz)
{
    for (std::size_t gi = 0; gi < layout.global_domains.size(); ++gi)
    {
        if (contains_inner(layout.global_domains[gi], gx, gy, gz))
            return gi;
    }
    return std::nullopt;
}

/// Local block index matching a global block id, or nullopt when the block is
/// hosted by another rank.
inline std::optional<std::size_t>
local_index_of(const BlockLayout &layout, core::Index global_block_id)
{
    for (std::size_t li = 0; li < layout.local_domains.size(); ++li)
    {
        if (layout.local_domains[li].block_id() == global_block_id)
            return li;
    }
    return std::nullopt;
}

/// Validate the global/local block tables before any link or boundary is
/// routed through them.  A duplicated global id or a local block missing from
/// the global set would make local_index_of() return nothing and silently drop
/// every link and patch node on that block, so the wiring error has to fail
/// at assembly time instead.
inline std::string block_layout_error(const BlockLayout &layout,
                                      const GlobalExtent &extent)
{
    if (extent.nx == 0 || extent.ny == 0 || extent.nz == 0)
        return "global extent is empty";
    if (layout.global_domains.empty())
        return "block layout has no global block";
    if (layout.local_domains.empty())
        return "block layout has no local block";

    std::set<core::Index> global_ids;
    for (const auto &dom : layout.global_domains)
    {
        if (!global_ids.insert(dom.block_id()).second)
            return "global block id " + std::to_string(dom.block_id()) +
                   " appears more than once";
    }

    std::set<core::Index> local_ids;
    for (const auto &dom : layout.local_domains)
    {
        if (!local_ids.insert(dom.block_id()).second)
            return "local block id " + std::to_string(dom.block_id()) +
                   " appears more than once";
        const auto it = global_ids.find(dom.block_id());
        if (it == global_ids.end())
            return "local block id " + std::to_string(dom.block_id()) +
                   " is missing from the global block set";
        const auto &global = *std::find_if(
            layout.global_domains.begin(), layout.global_domains.end(),
            [&](const domain::BlockDomain &candidate) {
                return candidate.block_id() == dom.block_id();
            });
        if (global.nx() != dom.nx() || global.ny() != dom.ny() ||
            global.nz() != dom.nz() || global.halo_x() != dom.halo_x() ||
            global.halo_y() != dom.halo_y() || global.halo_z() != dom.halo_z() ||
            global.off_x() != dom.off_x() || global.off_y() != dom.off_y() ||
            global.off_z() != dom.off_z())
            return "local block id " + std::to_string(dom.block_id()) +
                   " disagrees with the geometry of its global block";
    }
    return {};
}

/// Reason why the block layout cannot run on the device moment backend, or an
/// empty string when it can.
///
/// The Cuda moment backend requires every block owned by one rank to have the
/// same local memory dimensions: the per-rank device orchestration and its
/// launch geometry assume uniform block strides, so a mix of sizes would let
/// one block's halo offset or patch index be decoded with another block's
/// shape.  The decision reads the global block set and its owner ranks, which
/// are identical on every rank; checking only the local subset would let one
/// rank fail while the others continue into a later assembly collective and
/// block there.  CpuSerial and CpuOmp keep accepting unequal local blocks.
inline std::string device_block_size_error(const BlockLayout &layout)
{
    const auto &domains = layout.global_domains.empty()
                              ? layout.local_domains
                              : layout.global_domains;
    if (domains.size() <= 1)
        return {};
    auto rank_of = [&](std::size_t i) {
        if (i < layout.owner_ranks.size())
            return layout.owner_ranks[i];
        return 0;
    };
    for (std::size_t i = 0; i < domains.size(); ++i)
    {
        for (std::size_t j = i + 1; j < domains.size(); ++j)
        {
            if (rank_of(i) != rank_of(j))
                continue;
            const domain::BlockDomain &a = domains[i];
            const domain::BlockDomain &b = domains[j];
            if (a.nx() == b.nx() && a.ny() == b.ny() && a.nz() == b.nz())
                continue;
            return "the Cuda moment backend requires every block on a rank to "
                   "have identical local dimensions; block " +
                   std::to_string(a.block_id()) + " (" +
                   std::to_string(a.nx()) + "x" + std::to_string(a.ny()) +
                   "x" + std::to_string(a.nz()) + ") and block " +
                   std::to_string(b.block_id()) + " (" +
                   std::to_string(b.nx()) + "x" + std::to_string(b.ny()) +
                   "x" + std::to_string(b.nz()) + ") share rank " +
                   std::to_string(rank_of(i));
        }
    }
    return {};
}

/// A cut-link plan split into per-block lists.  `error` is empty on success;
/// otherwise it names the link that could not be placed.
struct LinkPartition
{
    std::vector<std::vector<core::SurfaceData>> links;
    std::string error;
    bool ok() const { return error.empty(); }
};

/// Split the global cut-link plan by the block whose interior owns the fluid
/// node.  The wall node may land in that block's halo, including the periodic
/// halo that holds the opposite end of a periodic global axis.
///
/// Links whose fluid node is owned by a block outside the local set are
/// skipped: another rank validates and applies them.  A fluid node covered by
/// no block in the global set remains an error, because no rank would ever
/// process it.
///
/// The relative order of links targeting the same block is preserved from the
/// global plan, because the order of the moment additions decides the
/// floating-point result of a multi-link target.
inline LinkPartition
partition_cut_links(const BlockLayout &layout, const GlobalExtent &extent,
                    const std::vector<core::SurfaceData> &global_links)
{
    LinkPartition result;
    result.links.resize(layout.local_domains.size());

    for (const core::SurfaceData &link : global_links)
    {
        int fx = 0, fy = 0, fz = 0;
        global_coords(link.fluid_idx, extent.nx, extent.ny, fx, fy, fz);

        const auto global_owner = global_owner_of(layout, fx, fy, fz);
        if (!global_owner)
        {
            result.error =
                "cut link fluid node " + std::to_string(link.fluid_idx) +
                " at global coordinate (" + std::to_string(fx) + ", " +
                std::to_string(fy) + ", " + std::to_string(fz) +
                ") lies outside every block interior";
            return result;
        }

        const auto owner = local_index_of(
            layout, layout.global_domains[*global_owner].block_id());
        if (!owner)
            continue;

        const domain::BlockDomain &bd = layout.local_domains[*owner];
        const auto local_fluid =
            memory_index_of_global(bd, fx, fy, fz);
        if (!local_fluid)
        {
            result.error =
                "cut link fluid node " + std::to_string(link.fluid_idx) +
                " cannot be addressed in block " +
                std::to_string(bd.block_id());
            return result;
        }

        int wx = 0, wy = 0, wz = 0;
        global_coords(link.wall_idx, extent.nx, extent.ny, wx, wy, wz);
        const MemoryMap local_wall =
            memory_index_of_global(bd, wx, wy, wz, extent);
        if (!local_wall.ok())
        {
            std::string message =
                "cut link wall node " + std::to_string(link.wall_idx) +
                " at global coordinate (" + std::to_string(wx) + ", " +
                std::to_string(wy) + ", " + std::to_string(wz) + ") ";
            if (local_wall.status == MemoryMapStatus::Ambiguous)
                message += "has more than one periodic image in the memory of "
                           "block " +
                           std::to_string(bd.block_id()) +
                           "; the block spans more than one period";
            else
                message += "lies outside the memory of block " +
                           std::to_string(bd.block_id()) +
                           " (its halo is too thin)";
            result.error = std::move(message);
            return result;
        }

        core::SurfaceData local = link;
        local.fluid_idx = *local_fluid;
        local.wall_idx = local_wall.index;
        result.links[*owner].push_back(local);
    }
    return result;
}

/// True when the moment condition of this kind reads its donor cell during the
/// post-stream write.
///
/// A condition that overwrites the complete state from prescribed values (a
/// velocity inlet) or whose effect is resolved by the kernel's periodic wrap
/// never reads the donor.  Checking a donor those conditions do not consume
/// would reject a legal patch whose default wall_axis/wall_dir point the donor
/// across a block seam or into a solid.
inline bool boundary_reads_donor(BoundaryKind kind)
{
    switch (kind)
    {
    case BoundaryKind::ZeroGradientOutlet:
    case BoundaryKind::ConvectiveOutlet:
    case BoundaryKind::PressureOutlet:
    case BoundaryKind::Symmetry:
        return true;
    default:
        return false;
    }
}

/// One global boundary spec projected onto the local blocks.
struct BoundaryProjection
{
    std::vector<boundaries::moment::BoundarySpec> specs;
    std::string error;
    bool ok() const { return error.empty(); }
};

/// Project a global boundary patch onto the local blocks and translate
/// node/donor indices into local memory indices.
///
/// Coverage is checked once against the global block set, so patch nodes on
/// another rank are skipped rather than reported as uncovered.  For each local
/// block only the nodes its interior contains are projected.
///
/// A donor is validated only for conditions that read it and has to lie
/// inside the same block interior as the patch node: the post-stream stage has
/// no exchanged ghost data to read, so a donor in a neighbour block or in a
/// wrapped halo would either be stale or address another block's storage.  A
/// solid donor also holds no streamed state.  Per-node velocities are filtered
/// with the same index sequence so a parabolic inlet keeps its factor for each
/// surviving node.
inline BoundaryProjection project_boundary_spec(
    const BlockLayout &layout, const GlobalExtent &extent,
    const std::vector<const std::vector<std::uint8_t> *> &solids,
    const std::string &zone_name, const std::string &boundary_name,
    BoundaryKind kind,
    const boundaries::moment::BoundarySpec &global_spec)
{
    BoundaryProjection result;
    result.specs.resize(layout.local_domains.size());
    const bool has_node_velocity = !global_spec.node_velocity.empty();
    const bool check_donor = boundary_reads_donor(kind);

    std::size_t uncovered = 0;
    for (const boundaries::PatchNode &p : global_spec.patch)
    {
        int gx = 0, gy = 0, gz = 0;
        global_coords(p.node, extent.nx, extent.ny, gx, gy, gz);
        if (!global_owner_of(layout, gx, gy, gz))
            ++uncovered;
    }
    if (uncovered != 0)
    {
        result.error = "zone '" + zone_name + "' (" + boundary_name + "): " +
                       std::to_string(uncovered) +
                       " patch node(s) lie outside every block interior";
        return result;
    }

    for (std::size_t bi = 0; bi < layout.local_domains.size(); ++bi)
    {
        const domain::BlockDomain &bd = layout.local_domains[bi];
        auto &out = result.specs[bi];
        out = global_spec;
        out.patch.clear();
        out.node_velocity.clear();

        for (std::size_t pi = 0; pi < global_spec.patch.size(); ++pi)
        {
            const boundaries::PatchNode &p = global_spec.patch[pi];
            int gx = 0, gy = 0, gz = 0;
            global_coords(p.node, extent.nx, extent.ny, gx, gy, gz);
            if (!contains_inner(bd, gx, gy, gz))
                continue;

            const MemoryMap local_node =
                memory_index_of_global(bd, gx, gy, gz, extent);
            if (!local_node.ok())
            {
                result.error = "zone '" + zone_name + "' (" + boundary_name +
                               ") block " + std::to_string(bd.block_id()) +
                               ": patch node " + std::to_string(p.node) +
                               " cannot be addressed in block memory" +
                               (local_node.status == MemoryMapStatus::Ambiguous
                                    ? " (more than one periodic image fits)"
                                    : "");
                return result;
            }

            boundaries::PatchNode local;
            local.node = local_node.index;
            if (p.has_donor && check_donor)
            {
                int dx = 0, dy = 0, dz = 0;
                global_coords(p.donor, extent.nx, extent.ny, dx, dy, dz);
                if (!contains_inner(bd, dx, dy, dz))
                {
                    result.error =
                        "zone '" + zone_name + "' (" + boundary_name +
                        ") block " + std::to_string(bd.block_id()) +
                        ": donor " + std::to_string(p.donor) + " of patch node " +
                        std::to_string(p.node) +
                        " lies outside the block interior; the donor must be "
                        "an inner cell of the same block";
                    return result;
                }
                const MemoryMap local_donor =
                    memory_index_of_global(bd, dx, dy, dz, extent);
                if (!local_donor.ok())
                {
                    result.error = "zone '" + zone_name + "' (" +
                                   boundary_name + ") block " +
                                   std::to_string(bd.block_id()) +
                                   ": donor " + std::to_string(p.donor) +
                                   " cannot be addressed in block memory" +
                                   (local_donor.status ==
                                            MemoryMapStatus::Ambiguous
                                        ? " (more than one periodic image fits)"
                                        : "");
                    return result;
                }
                if (bi < solids.size() && solids[bi] != nullptr &&
                    local_donor.index < solids[bi]->size() &&
                    (*solids[bi])[local_donor.index] != 0)
                {
                    result.error =
                        "zone '" + zone_name + "' (" + boundary_name +
                        ") block " + std::to_string(bd.block_id()) +
                        ": donor " + std::to_string(p.donor) +
                        " is a solid node";
                    return result;
                }
                local.donor = local_donor.index;
                local.has_donor = true;
            }
            else
            {
                // No validated donor is retained here: either the condition
                // never reads one, or the patch entry itself had none.  A
                // leftover global index would look like a valid local cell to
                // any later consumer.
                local.donor = 0;
                local.has_donor = false;
            }

            out.patch.push_back(local);
            if (has_node_velocity)
                out.node_velocity.push_back(global_spec.node_velocity[pi]);
        }
    }
    return result;
}

/// True for node flags that mark a non-wall boundary patch.  Those nodes are
/// written by their own boundary sweep in the post-stream stage, so another
/// condition sampling one as a donor would read a value whose presence
/// depends on sweep order.
///
/// A periodic node is not written by a sweep: its wrap is resolved by the
/// kernel's periodic grid flags and the node is streamed like an interior
/// cell, so it remains a valid donor.
inline bool is_non_wall_patch_flag(NodeFlag flag)
{
    switch (flag)
    {
    case NodeFlag::INLET_VELOCITY:
    case NodeFlag::INLET_PRESSURE:
    case NodeFlag::OUTLET:
    case NodeFlag::SYMMETRY:
        return true;
    default:
        return false;
    }
}

/// Validation message for one block-local PressureOutlet patch, or an empty
/// string when the patch is valid.
///
/// The bounds come from the block's interior coordinates rather than scalar
/// halo arithmetic so an axis that is not decomposed keeps its full range.
inline std::string pressure_outlet_error(
    const std::string &zone_name, const std::string &boundary_name,
    const boundaries::moment::BoundarySpec &spec,
    const std::vector<std::uint8_t> &solid, const domain::FlagField *flags,
    const domain::BlockDomain &bd)
{
    if (!(spec.rho > core::real_t(0)))
        return "zone '" + zone_name +
               "' PressureOutlet requires a positive density target";

    std::vector<core::Index> patch_nodes;
    patch_nodes.reserve(spec.patch.size());
    for (const boundaries::PatchNode &p : spec.patch)
        patch_nodes.push_back(p.node);
    std::sort(patch_nodes.begin(), patch_nodes.end());

    const std::string prefix = "zone '" + zone_name + "' (" + boundary_name +
                               ") block " + std::to_string(bd.block_id()) +
                               ": PressureOutlet ";
    for (const boundaries::PatchNode &p : spec.patch)
    {
        if (!p.has_donor)
            return "zone '" + zone_name + "' (" + boundary_name + ") block " +
                   std::to_string(bd.block_id()) + ": PressureOutlet node " +
                   std::to_string(p.node) +
                   " has no donor; set wall_axis and wall_dir so the donor "
                   "lies inside the domain";

        const core::Index donor = p.donor;
        if (donor >= solid.size())
            return prefix + "donor " + std::to_string(donor) +
                   " lies outside the block interior";

        int lx = 0, ly = 0, lz = 0;
        bd.index_to_coord(donor, lx, ly, lz);
        const bool in_inner =
            lx >= static_cast<int>(bd.inner_x_begin()) &&
            lx < static_cast<int>(bd.inner_x_end()) &&
            ly >= static_cast<int>(bd.inner_y_begin()) &&
            ly < static_cast<int>(bd.inner_y_end()) &&
            lz >= static_cast<int>(bd.inner_z_begin()) &&
            lz < static_cast<int>(bd.inner_z_end());
        if (!in_inner)
            return prefix + "donor " + std::to_string(donor) +
                   " lies outside the block interior";

        // project_boundary_spec already refuses a solid donor through the
        // shared geometric check; repeating it here keeps the validator
        // complete when it is called directly with a hand-built patch.
        if (solid[donor] != 0)
            return prefix + "donor " + std::to_string(donor) +
                   " is a solid node";

        if (std::binary_search(patch_nodes.begin(), patch_nodes.end(), donor))
            return prefix + "donor " + std::to_string(donor) +
                   " is also a PressureOutlet patch node; a multi-layer "
                   "outlet would read a value written in the same pass";

        if (flags != nullptr && flags->get_flag(donor) != NodeFlag::FLUID &&
            is_non_wall_patch_flag(flags->get_flag(donor)))
            return prefix + "donor " + std::to_string(donor) +
                   " is another non-wall boundary patch node; a boundary "
                   "condition would write it in the same pass";
    }
    return {};
}

} // namespace opencal::pipeline::moment_geometry
