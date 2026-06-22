// ============================================================================
//  grid_classifier.cpp — GridClassifier implementation
// ============================================================================

#include <OpenCAL/domain/grid_classifier.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/core/lattice/D2Q5.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q7.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/io/logger.hpp>

#include <algorithm>

namespace opencal::domain {

// ============================================================================
//  Stage 1 — classify_points
// ============================================================================

// ── Simplified overload: read MPI topology from BlockDomain ──

GridClassifier::Result GridClassifier::classify_points(
    const GridSpec&                       grid,
    const FlagField&                      physical_flags,
    const BlockDomain&                    block,
    const communication::MpiBlockInfo*    mpi_info)
{
    // Extract global domain dimensions from the (now immutable) GridSpec.
    // GridSpec.Nx/y/z are the GLOBAL dimensions (no longer mutated for MPI).
    return classify_points(
        grid,
        physical_flags,
        mpi_info,
        grid.Nx, grid.Ny, grid.Nz,
        grid.per_x, grid.per_y, grid.per_z);
}

// ── Full signature (backward compatible) ──

GridClassifier::Result GridClassifier::classify_points(
    const GridSpec&                       grid,
    const FlagField&                      physical_flags,
    const communication::MpiBlockInfo*    mpi_info,
    core::Index                           global_Nx,
    core::Index                           global_Ny,
    core::Index                           global_Nz,
    bool                                  global_per_x,
    bool                                  global_per_y,
    bool                                  global_per_z)
{
    Result result;

    // ── Grid dimensions ────────────────────────────────────────────────
    const core::Index alloc_N  = grid.alloc_num_nodes();
    const core::Index alloc_Nx = grid.alloc_Nx();
    const core::Index alloc_Ny = grid.alloc_Ny();
    (void)grid.alloc_Nz();  // reserved for future 3D ghost-layer expansion
    const int goff_x = grid.ghost_offset_x();
    const int goff_y = grid.ghost_offset_y();
    const int goff_z = grid.ghost_offset_z();
    const int Nx = static_cast<int>(grid.Nx);
    const int Ny = static_cast<int>(grid.Ny);
    const int Nz = static_cast<int>(grid.Nz);
    const int gNx = static_cast<int>(global_Nx);
    const int gNy = static_cast<int>(global_Ny);
    const int gNz = static_cast<int>(global_Nz);

    // ── MPI parameters (read from BlockDomain via MpiBlockInfo) ─────────
    const int hx = mpi_info ? mpi_info->block.halo_x() : 0;
    const int hy = mpi_info ? mpi_info->block.halo_y() : 0;
    const int hz = mpi_info ? mpi_info->block.halo_z() : 0;
    const int off_x = mpi_info ? static_cast<int>(mpi_info->block.off_x()) : 0;
    const int off_y = mpi_info ? static_cast<int>(mpi_info->block.off_y()) : 0;
    const int off_z = mpi_info ? static_cast<int>(mpi_info->block.off_z()) : 0;
    const int inner_Nx = Nx - 2 * hx;
    const int inner_Ny = Ny - 2 * hy;
    const int inner_Nz = Nz - 2 * hz;

    // ── Allocate output structures ─────────────────────────────────────
    result.flag_field   = FlagField(alloc_N);
    result.point_classes.assign(alloc_N, PointClass::OutOfDomain);

    result.ghost_sync_map.clear();
    result.num_periodic_ghosts = 0;
    result.num_mpi_halos       = 0;
    result.num_out_of_domain   = 0;

    // ── Single pass over every allocated node ──────────────────────────
    for (core::Index mem_idx = 0; mem_idx < alloc_N; ++mem_idx) {
        // ── Step 1: memory → local-physical coordinates ────────────────
        // Use BlockDomain::index_to_coord_static — single source of truth
        // for the row-major decomposition (replaces duplicated inline logic).
        core::Index mx_raw, my_raw, mz_raw;
        BlockDomain::index_to_coord_static(mem_idx, alloc_Nx, alloc_Ny,
                                            mx_raw, my_raw, mz_raw);
        int mx = static_cast<int>(mx_raw);
        int my = static_cast<int>(my_raw);
        int mz = static_cast<int>(mz_raw);
        int px = mx - goff_x;
        int py = my - goff_y;
        int pz = mz - goff_z;

        // ── Step 2: local-physical → global coordinates ────────────────
        int gx, gy, gz;
        if (mpi_info) {
            gx = off_x + (px - hx);
            gy = off_y + (py - hy);
            gz = off_z + (pz - hz);
        } else {
            gx = px; gy = py; gz = pz;
        }

        // ── Step 3: global domain check ──
        // We use global periodic wrapping settings (global_per_x, etc.)
        // to correctly determine if global coordinates fall inside the global domain,
        // even when local cell-level wrapping (grid.per_x) is disabled for MPI.

        int wrapped_gx = gx;
        if (global_per_x) wrapped_gx = (gx % gNx + gNx) % gNx;
        int wrapped_gy = gy;
        if (global_per_y) wrapped_gy = (gy % gNy + gNy) % gNy;
        int wrapped_gz = gz;
        if (global_per_z) wrapped_gz = (gz % gNz + gNz) % gNz;

        bool in_global = (wrapped_gx >= 0 && wrapped_gx < gNx)
                      && (wrapped_gy >= 0 && wrapped_gy < gNy)
                      && (wrapped_gz >= 0 && wrapped_gz < gNz);

        // Nodes inside the local physical grid MUST be added to IndexLists
        // even when their global coordinates fall outside the global domain.
        // Boundary sweeps (compile_boundaries) discover nodes via
        //   idx_lists.get_nodes(flag_type)
        // — if a SOLID_BOUNCE_BACK node on the MPI padding edge is missing
        // from IndexLists, BounceBack never processes it and adjacent fluid
        // nodes read stale PDFs.
        bool in_physical = (px >= 0 && px < Nx)
                        && (py >= 0 && py < Ny)
                        && (pz >= 0 && pz < Nz);

        if (!in_global && !in_physical) {
            result.point_classes[mem_idx] = PointClass::OutOfDomain;
            result.num_out_of_domain++;
            result.flag_field.set_flag(mem_idx, core::NodeFlag::SOLID_BOUNCE_BACK);
            continue;
        }

        // ── Step 5: outside physical range → PeriodicGhost? ────────────
        bool outside_physical = (px < 0 || px >= Nx)
                             || (py < 0 || py >= Ny)
                             || (pz < 0 || pz >= Nz);

        if (outside_physical) {
            // 5a — wrapped physical coordinates (only periodic directions)
            int wrapped_px = px, wrapped_py = py, wrapped_pz = pz;
            if (grid.per_x && px < 0)        wrapped_px = px + Nx;
            else if (grid.per_x && px >= Nx) wrapped_px = px - Nx;
            if (grid.per_y && py < 0)        wrapped_py = py + Ny;
            else if (grid.per_y && py >= Ny) wrapped_py = py - Ny;
            if (grid.per_z && pz < 0)        wrapped_pz = pz + Nz;
            else if (grid.per_z && pz >= Nz) wrapped_pz = pz - Nz;

            // 5b — does the wrapped node belong to this rank? (decision 1)
            bool owned_by_me = true;
            if (mpi_info) {
                int w_gx = off_x + (wrapped_px - hx);
                int w_gy = off_y + (wrapped_py - hy);
                int w_gz = off_z + (wrapped_pz - hz);
                if (global_per_x) w_gx = (w_gx % gNx + gNx) % gNx;
                if (global_per_y) w_gy = (w_gy % gNy + gNy) % gNy;
                if (global_per_z) w_gz = (w_gz % gNz + gNz) % gNz;

                owned_by_me = (w_gx >= off_x && w_gx < off_x + inner_Nx)
                           && (w_gy >= off_y && w_gy < off_y + inner_Ny)
                           && (w_gz >= off_z && w_gz < off_z + inner_Nz);
            }

            // 5c — validate all wrapped coords are in range (decision 3)
            bool all_valid =
                (!grid.per_x || (wrapped_px >= 0 && wrapped_px < Nx)) &&
                (!grid.per_y || (wrapped_py >= 0 && wrapped_py < Ny)) &&
                (!grid.per_z || (wrapped_pz >= 0 && wrapped_pz < Nz)) &&
                ( grid.per_x || (px >= 0 && px < Nx)) &&
                ( grid.per_y || (py >= 0 && py < Ny)) &&
                ( grid.per_z || (pz >= 0 && pz < Nz));

            if (owned_by_me && all_valid) {
                result.point_classes[mem_idx] = PointClass::PeriodicGhost;
                result.num_periodic_ghosts++;
                result.flag_field.set_flag(mem_idx, core::NodeFlag::FLUID);

                core::Index src_mem = BlockDomain::coord_to_index_static(
                    static_cast<core::Index>(wrapped_px + goff_x),
                    static_cast<core::Index>(wrapped_py + goff_y),
                    static_cast<core::Index>(wrapped_pz + goff_z),
                    alloc_Nx, alloc_Ny);
                result.ghost_sync_map.push_back(src_mem);
                result.ghost_sync_map.push_back(mem_idx);
            } else {
                result.point_classes[mem_idx] = PointClass::OutOfDomain;
                result.num_out_of_domain++;
                result.flag_field.set_flag(mem_idx, core::NodeFlag::SOLID_BOUNCE_BACK);
            }
            continue;
        }

        // ── Step 6: inside physical range → Interior vs MPI halo ───────
        //
        // IMPORTANT: nodes that are in the local physical grid but whose
        // global coordinates fall outside the global domain (in_physical
        // && !in_global) are MPI padding.  They must still be added to
        // IndexLists as SOLID_BOUNCE_BACK so that boundary sweeps find
        // them via get_nodes(SOLID_BOUNCE_BACK).
        bool in_mpi_halo = false;
        if (mpi_info && in_global) {
            in_mpi_halo =
                (hx > 0 && (px < hx || px >= Nx - hx)) ||
                (hy > 0 && (py < hy || py >= Ny - hy)) ||
                (hz > 0 && (pz < hz || pz >= Nz - hz));
        }

        if (!in_global) {
            // MPI padding node — add to IndexLists as SOLID_BOUNCE_BACK
            result.point_classes[mem_idx] = PointClass::OutOfDomain;
            result.num_out_of_domain++;
            result.flag_field.set_flag(mem_idx, core::NodeFlag::SOLID_BOUNCE_BACK);
            result.index_lists.add_node(mem_idx, core::NodeFlag::SOLID_BOUNCE_BACK);
        } else if (in_mpi_halo) {
            result.point_classes[mem_idx] = PointClass::MpiHaloCell;
            result.num_mpi_halos++;
            // Local physical index for flag lookup
            core::Index phys_idx = BlockDomain::coord_to_index_static(
                static_cast<core::Index>(px),
                static_cast<core::Index>(py),
                static_cast<core::Index>(pz),
                static_cast<core::Index>(Nx), static_cast<core::Index>(Ny));
            core::NodeFlag flag = physical_flags.get_flag(phys_idx);
            result.flag_field.set_flag(mem_idx, flag);
            // MPI halo boundary nodes must run boundary sweeps locally to avoid boundary lag
            if (flag != core::NodeFlag::FLUID) {
                result.index_lists.add_node(mem_idx, flag);
            }
        } else {
            result.point_classes[mem_idx] = PointClass::InteriorPhysical;
            core::Index phys_idx = BlockDomain::coord_to_index_static(
                static_cast<core::Index>(px),
                static_cast<core::Index>(py),
                static_cast<core::Index>(pz),
                static_cast<core::Index>(Nx), static_cast<core::Index>(Ny));
            core::NodeFlag flag = physical_flags.get_flag(phys_idx);
            result.flag_field.set_flag(mem_idx, flag);
            result.index_lists.add_node(mem_idx, flag);
        }
    }

    OPENCAL_INFO("GridClassifier: ",
                 result.index_lists.fluid().size(), " fluid, ",
                 result.num_periodic_ghosts, " periodic_ghost, ",
                 result.num_mpi_halos, " mpi_halo, ",
                 result.num_out_of_domain, " out_of_domain  (",
                 alloc_N, " total allocated nodes)");

    return result;
}

// ============================================================================
//  Stage 2 — build_inner_outer<Lattice>
// ============================================================================

template <typename Lattice>
void GridClassifier::build_inner_outer(Result& result, const GridSpec& grid)
{
    auto& idx_lists = result.index_lists;

    const core::Index alloc_Nx = grid.alloc_Nx();
    const core::Index alloc_Ny = grid.alloc_Ny();
    const core::Index alloc_Nz = grid.alloc_Nz();

    const auto& fluid = idx_lists.fluid();
    std::vector<core::Index> inner, outer;
    inner.reserve(fluid.size());
    outer.reserve(fluid.size() / 10);

    for (core::Index mem_idx : fluid) {
        core::Index mx, my, mz;
        BlockDomain::index_to_coord_static(mem_idx, alloc_Nx, alloc_Ny, mx, my, mz);

        bool all_local = true;

        for (int i = 0; i < Lattice::Q; ++i) {
            int nmx = static_cast<int>(mx) + Lattice::c[i][0];
            int nmy = static_cast<int>(my) + Lattice::c[i][1];
            int nmz = static_cast<int>(mz);
            if constexpr (Lattice::D > 2) {
                nmz += Lattice::c[i][2];
            }

            // Bounds check in memory-coordinate space
            if (nmx < 0 || nmx >= static_cast<int>(alloc_Nx) ||
                nmy < 0 || nmy >= static_cast<int>(alloc_Ny) ||
                nmz < 0 || nmz >= static_cast<int>(alloc_Nz)) {
                all_local = false;
                break;
            }

            core::Index nidx = BlockDomain::coord_to_index_static(
                static_cast<core::Index>(nmx),
                static_cast<core::Index>(nmy),
                static_cast<core::Index>(nmz),
                alloc_Nx, alloc_Ny);

            // Decision 4: O(1) array lookup (not unordered_set)
            auto pc = result.point_classes[nidx];
            if (pc == PointClass::MpiHaloCell || pc == PointClass::OutOfDomain) {
                all_local = false;
                // Don't break — there may also be other non-local neighbours
            }
        }

        if (all_local) {
            inner.push_back(mem_idx);
        } else {
            outer.push_back(mem_idx);
        }
    }

    idx_lists.set_inner_outer(std::move(inner), std::move(outer));

    OPENCAL_INFO("GridClassifier inner/outer: ",
                 idx_lists.inner_nodes().size(), " inner, ",
                 idx_lists.outer_nodes().size(), " outer");
}

// ============================================================================
//  Explicit template instantiations
// ============================================================================

template void GridClassifier::build_inner_outer<core::lattice::D2Q5>(
    Result&, const GridSpec&);
template void GridClassifier::build_inner_outer<core::lattice::D2Q9>(
    Result&, const GridSpec&);
template void GridClassifier::build_inner_outer<core::lattice::D3Q7>(
    Result&, const GridSpec&);
template void GridClassifier::build_inner_outer<core::lattice::D3Q19>(
    Result&, const GridSpec&);
template void GridClassifier::build_inner_outer<core::lattice::D3Q27>(
    Result&, const GridSpec&);

} // namespace opencal::domain
