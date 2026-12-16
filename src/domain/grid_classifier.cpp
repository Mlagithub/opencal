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

GridClassifier::Result GridClassifier::classify_points(
    const BlockDomain&                    block,
    const FlagField&                      physical_flags,
    const GridSpec&                       global_grid)
{
    Result result;

    // ── Grid dimensions (derived from BlockDomain, single source of truth) ──
    const core::Index alloc_N  = block.total_nodes();
    const core::Index alloc_Nx = block.nx();
    const core::Index alloc_Ny = block.ny();
    const core::Index alloc_Nz = block.nz();
    const int Nx = static_cast<int>(block.nx());
    const int Ny = static_cast<int>(block.ny());
    const int Nz = static_cast<int>(block.nz());
    const int gNx = static_cast<int>(global_grid.Nx);
    const int gNy = static_cast<int>(global_grid.Ny);
    const int gNz = static_cast<int>(global_grid.Nz);

    // ── MPI parameters (0 when halo == 0, i.e. single-rank) ─────────
    const int hx = block.halo_x();
    const int hy = block.halo_y();
    const int hz = block.halo_z();
    const bool has_mpi = (hx > 0) || (hy > 0) || (hz > 0);

    // ── Allocate output structures ─────────────────────────────────────
    result.flag_field   = FlagField(alloc_N);
    result.point_classes.assign(alloc_N, PointClass::OutOfDomain);

    result.ghost_sync_map.clear();
    result.num_periodic_ghosts = 0;
    result.num_mpi_halos       = 0;
    result.num_out_of_domain   = 0;
    result.num_physical_envelopes = 0;

    // ── Single pass over every allocated node ──────────────────────────
    for (core::Index mem_idx = 0; mem_idx < alloc_N; ++mem_idx) {
        // ── Step 1: memory → local-physical coordinates ────────────────
        core::Index mx_raw, my_raw, mz_raw;
        BlockDomain::index_to_coord_static(mem_idx, alloc_Nx, alloc_Ny,
                                            mx_raw, my_raw, mz_raw);
        int mx = static_cast<int>(mx_raw);
        int my = static_cast<int>(my_raw);
        int mz = static_cast<int>(mz_raw);
        int px = mx;
        int py = my;
        int pz = mz;

        // ── Step 2: local-physical → global coordinates ────────────────
        int gx, gy, gz;
        block.local_to_global(px - hx, py - hy, pz - hz, gx, gy, gz);

        // ── Step 3: global domain check ──
        int wrapped_gx = gx;
        if (global_grid.per_x) wrapped_gx = BlockDomain::wrap_coord(gx, gNx);
        int wrapped_gy = gy;
        if (global_grid.per_y) wrapped_gy = BlockDomain::wrap_coord(gy, gNy);
        int wrapped_gz = gz;
        if (global_grid.per_z) wrapped_gz = BlockDomain::wrap_coord(gz, gNz);

        bool in_global = (wrapped_gx >= 0 && wrapped_gx < gNx)
                      && (wrapped_gy >= 0 && wrapped_gy < gNy)
                      && (wrapped_gz >= 0 && wrapped_gz < gNz);

        bool in_physical = (px >= 0 && px < Nx)
                        && (py >= 0 && py < Ny)
                        && (pz >= 0 && pz < Nz);

        if (!in_global && !in_physical) {
            result.point_classes[mem_idx] = PointClass::OutOfDomain;
            result.num_out_of_domain++;
            result.flag_field.set_flag(mem_idx, NodeFlag::SOLID_BOUNCE_BACK);
            continue;
        }

        // ── Step 5: outside physical range → PeriodicGhost? ────────────
        bool outside_physical = (px < 0 || px >= Nx)
                             || (py < 0 || py >= Ny)
                             || (pz < 0 || pz >= Nz);

        if (outside_physical) {
            // 5a — wrapped physical coordinates (only periodic directions)
            int wrapped_px = px, wrapped_py = py, wrapped_pz = pz;
            if (block.per_x() && px < 0)        wrapped_px = px + Nx;
            else if (block.per_x() && px >= Nx) wrapped_px = px - Nx;
            if (block.per_y() && py < 0)        wrapped_py = py + Ny;
            else if (block.per_y() && py >= Ny) wrapped_py = py - Ny;
            if (block.per_z() && pz < 0)        wrapped_pz = pz + Nz;
            else if (block.per_z() && pz >= Nz) wrapped_pz = pz - Nz;

            // 5b — does the wrapped node belong to this rank?
            bool owned_by_me = true;
            if (has_mpi) {
                int w_gx, w_gy, w_gz;
                block.local_to_global(wrapped_px - hx, wrapped_py - hy, wrapped_pz - hz,
                                     w_gx, w_gy, w_gz);
                if (global_grid.per_x) w_gx = BlockDomain::wrap_coord(w_gx, gNx);
                if (global_grid.per_y) w_gy = BlockDomain::wrap_coord(w_gy, gNy);
                if (global_grid.per_z) w_gz = BlockDomain::wrap_coord(w_gz, gNz);

                owned_by_me = block.global_to_local(w_gx, w_gy, w_gz).has_value();
            }

            // 5c — validate all wrapped coords are in range
            bool all_valid =
                (!block.per_x() || (wrapped_px >= 0 && wrapped_px < Nx)) &&
                (!block.per_y() || (wrapped_py >= 0 && wrapped_py < Ny)) &&
                (!block.per_z() || (wrapped_pz >= 0 && wrapped_pz < Nz)) &&
                ( block.per_x() || (px >= 0 && px < Nx)) &&
                ( block.per_y() || (py >= 0 && py < Ny)) &&
                ( block.per_z() || (pz >= 0 && pz < Nz));

            if (owned_by_me && all_valid) {
                result.point_classes[mem_idx] = PointClass::PeriodicGhost;
                result.num_periodic_ghosts++;
                result.flag_field.set_flag(mem_idx, NodeFlag::FLUID);

                core::Index src_mem = BlockDomain::coord_to_index_static(
                    static_cast<core::Index>(wrapped_px),
                    static_cast<core::Index>(wrapped_py),
                    static_cast<core::Index>(wrapped_pz),
                    alloc_Nx, alloc_Ny);
                result.ghost_sync_map.push_back(src_mem);
                result.ghost_sync_map.push_back(mem_idx);
            } else {
                result.point_classes[mem_idx] = PointClass::OutOfDomain;
                result.num_out_of_domain++;
                result.flag_field.set_flag(mem_idx, NodeFlag::SOLID_BOUNCE_BACK);
            }
            continue;
        }

        // ── Step 6: inside physical range → Interior vs MPI halo ───────
        bool in_mpi_halo = false;
        if (has_mpi && in_global) {
            in_mpi_halo =
                (hx > 0 && (px < static_cast<int>(block.inner_x_begin()) || px >= static_cast<int>(block.inner_x_end()))) ||
                (hy > 0 && (py < static_cast<int>(block.inner_y_begin()) || py >= static_cast<int>(block.inner_y_end()))) ||
                (hz > 0 && (pz < static_cast<int>(block.inner_z_begin()) || pz >= static_cast<int>(block.inner_z_end())));
        }

        if (!in_global) {
            // 物理域外的包络：这一面是本块的物理边界，没有任何 rank 会发送
            // 这块数据。它不进 IndexLists（否则会被当成边界条件的作用对象），
            // 也不填充；碰撞拉取时按“不可用邻居”走壁面闭合。
            result.point_classes[mem_idx] = PointClass::PhysicalEnvelope;
            result.num_physical_envelopes++;
            result.flag_field.set_flag(mem_idx, NodeFlag::PHYSICAL_ENVELOPE);
        } else if (in_mpi_halo) {
            result.point_classes[mem_idx] = PointClass::MpiHaloCell;
            result.num_mpi_halos++;
            core::Index phys_idx = BlockDomain::coord_to_index_static(
                static_cast<core::Index>(px),
                static_cast<core::Index>(py),
                static_cast<core::Index>(pz),
                static_cast<core::Index>(Nx), static_cast<core::Index>(Ny));
            NodeFlag flag = physical_flags.get_flag(phys_idx);
            result.flag_field.set_flag(mem_idx, flag);
            if (flag != NodeFlag::FLUID) {
                result.index_lists.add_node(mem_idx, flag);
            }
        } else {
            result.point_classes[mem_idx] = PointClass::InteriorPhysical;
            core::Index phys_idx = BlockDomain::coord_to_index_static(
                static_cast<core::Index>(px),
                static_cast<core::Index>(py),
                static_cast<core::Index>(pz),
                static_cast<core::Index>(Nx), static_cast<core::Index>(Ny));
            NodeFlag flag = physical_flags.get_flag(phys_idx);
            result.flag_field.set_flag(mem_idx, flag);
            result.index_lists.add_node(mem_idx, flag);
        }
    }

    OPENCAL_INFO("GridClassifier: ",
                 result.index_lists.fluid().size(), " fluid, ",
                 result.num_periodic_ghosts, " periodic_ghost, ",
                 result.num_mpi_halos, " mpi_halo, ",
                 result.num_physical_envelopes, " physical_envelope, ",
                 result.num_out_of_domain, " out_of_domain  (",
                 alloc_N, " total allocated nodes)");

    return result;
}

// ============================================================================
//  Stage 2 — build_inner_outer<Lattice>
// ============================================================================

template <typename Lattice>
void GridClassifier::build_inner_outer(Result& result,
                                       core::Index alloc_Nx,
                                       core::Index alloc_Ny,
                                       core::Index alloc_Nz)
{
    auto& idx_lists = result.index_lists;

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
            if (is_non_local(pc)) {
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
    Result&, core::Index, core::Index, core::Index);
template void GridClassifier::build_inner_outer<core::lattice::D2Q9>(
    Result&, core::Index, core::Index, core::Index);
template void GridClassifier::build_inner_outer<core::lattice::D3Q7>(
    Result&, core::Index, core::Index, core::Index);
template void GridClassifier::build_inner_outer<core::lattice::D3Q19>(
    Result&, core::Index, core::Index, core::Index);
template void GridClassifier::build_inner_outer<core::lattice::D3Q27>(
    Result&, core::Index, core::Index, core::Index);

} // namespace opencal::domain
