#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/neighbor_offsets.hpp>
#include <OpenCAL/core/config.hpp>
#include <array>
#include <cassert>
#include <cstdint>
#include <optional>

namespace opencal::domain {

/**
 * @brief A single uniform grid block — the fundamental topological unit of
 *        the LBM domain.
 *
 * BlockDomain (aliased as Block) owns the local grid dimensions, global
 * position offset, AMR level, periodicity flags, and all coordinate-mapping
 * methods.  It is the single source of truth for the six basic domain
 * questions (§1 of domain_module_redesign.md).
 *
 * This is a Host-side object.  GPU kernels receive POD parameters derived
 * from the Block, not the Block itself (the contained FlagField and
 * IndexLists members — to be added in a future phase — use heap storage and
 * are not device-copyable).
 */
class BlockDomain {
public:
    // =========================================================================
    //  Constructors
    // =========================================================================

    /// Default constructor — identity block (1×1×1, no halo).
    BlockDomain()
        : block_id_(0), nx_(1), ny_(1), nz_(1)
        , halo_x_(0), halo_y_(0), halo_z_(0) {}

    /// Uniform-halo constructor (backward compatible).
    BlockDomain(core::Index block_id, core::Index nx, core::Index ny, core::Index nz = 1,
                int halo_radius = 1)
        : block_id_(block_id), nx_(nx), ny_(ny), nz_(nz)
        , halo_x_(halo_radius), halo_y_(halo_radius), halo_z_(halo_radius) {}

    /// Per-dimension halo constructor — axes that are NOT decomposed get
    /// halo=0 so that inner_begin/end span the full local range.
    BlockDomain(core::Index block_id,
                core::Index nx, core::Index ny, core::Index nz,
                int hx, int hy, int hz)
        : block_id_(block_id), nx_(nx), ny_(ny), nz_(nz)
        , halo_x_(hx), halo_y_(hy), halo_z_(hz) {}

    /// Full constructor — all topological parameters.
    BlockDomain(core::Index block_id,
                core::Index nx, core::Index ny, core::Index nz,
                int hx, int hy, int hz,
                core::Index off_x, core::Index off_y, core::Index off_z,
                int level = 0,
                bool per_x = false, bool per_y = false, bool per_z = false)
        : block_id_(block_id), nx_(nx), ny_(ny), nz_(nz)
        , halo_x_(hx), halo_y_(hy), halo_z_(hz)
        , off_x_(off_x), off_y_(off_y), off_z_(off_z)
        , level_(level)
        , per_x_(per_x), per_y_(per_y), per_z_(per_z) {}

    // =========================================================================
    //  Identity
    // =========================================================================

    core::Index block_id()   const { return block_id_; }
    int         level()      const { return level_; }

    // =========================================================================
    //  Grid dimensions (local, including halo layers)
    // =========================================================================

    core::Index nx()         const { return nx_; }
    core::Index ny()         const { return ny_; }
    core::Index nz()         const { return nz_; }
    core::Index total_nodes() const { return nx_ * ny_ * nz_; }

    // =========================================================================
    //  Ghost layer (per-axis)
    // =========================================================================

    int halo_x() const { return halo_x_; }
    int halo_y() const { return halo_y_; }
    int halo_z() const { return halo_z_; }
    /// Uniform access: max across axes (backward compat).
    int halo_radius() const {
        return (halo_x_ > halo_y_ && halo_x_ > halo_z_) ? halo_x_
             : (halo_y_ > halo_z_ ? halo_y_ : halo_z_);
    }

    // =========================================================================
    //  Global position
    // =========================================================================

    core::Index off_x() const { return off_x_; }
    core::Index off_y() const { return off_y_; }
    core::Index off_z() const { return off_z_; }

    // =========================================================================
    //  Periodicity
    // =========================================================================

    bool per_x() const { return per_x_; }
    bool per_y() const { return per_y_; }
    bool per_z() const { return per_z_; }

    // =========================================================================
    //  Face roles — the six faces, each either Communication or Physical
    // =========================================================================

    /// 这一面究竟“和另一个块/自己相接”还是“物理域的边”。
    /// 拓扑只回答“有没有邻居块”，而“物理域的边”在每个 rank 上都独立成立，
    /// 所以角色必须显式记录：周期面即使没有跨 rank 邻居（单块周期域）也是
    /// 通信面，只是发送方是自己；物理面永远不会有发送方。
    enum class FaceRole : std::uint8_t { Physical = 0, Communication = 1 };

    static constexpr int face_index(int axis, int side) {
        return axis * 2 + (side > 0 ? 1 : 0);
    }

    FaceRole face_role(int axis, int side) const {
        const std::uint8_t bit =
            static_cast<std::uint8_t>(1u << face_index(axis, side));
        return (face_comm_mask_ & bit) ? FaceRole::Communication
                                       : FaceRole::Physical;
    }

    bool is_communication_face(int axis, int side) const {
        return face_role(axis, side) == FaceRole::Communication;
    }

    void set_face_role(int axis, int side, FaceRole role) {
        const std::uint8_t bit =
            static_cast<std::uint8_t>(1u << face_index(axis, side));
        if (role == FaceRole::Communication)
            face_comm_mask_ = static_cast<std::uint8_t>(face_comm_mask_ | bit);
        else
            face_comm_mask_ = static_cast<std::uint8_t>(face_comm_mask_ &
                                                      static_cast<std::uint8_t>(~bit));
    }

    // =========================================================================
    //  Interior node ranges (physical nodes, excluding halo)
    // =========================================================================

    core::Index inner_x_begin() const { return halo_x_; }
    core::Index inner_x_end()   const { return nx_ - halo_x_; }
    core::Index inner_y_begin() const { return halo_y_; }
    core::Index inner_y_end()   const { return ny_ - halo_y_; }
    core::Index inner_z_begin() const { return halo_z_; }
    core::Index inner_z_end()   const { return nz_ - halo_z_; }

    core::Index num_inner_nodes() const {
        return (inner_x_end() - inner_x_begin())
             * (inner_y_end() - inner_y_begin())
             * (inner_z_end() - inner_z_begin());
    }

    /// Physical grid dimensions (excluding halo).
    core::Index Nx_phys() const { return nx_ - 2 * halo_x_; }
    core::Index Ny_phys() const { return ny_ - 2 * halo_y_; }
    core::Index Nz_phys() const { return nz_ - 2 * halo_z_; }

    /// Axis-aligned bounding box in global coordinates, inclusive on both ends.
    struct Bounds { int x0, x1, y0, y1, z0, z1; };
    Bounds global_bounds() const {
        return {static_cast<int>(off_x_) - halo_x_,
                static_cast<int>(off_x_ + nx_ - halo_x_) - 1,
                static_cast<int>(off_y_) - halo_y_,
                static_cast<int>(off_y_ + ny_ - halo_y_) - 1,
                static_cast<int>(off_z_) - halo_z_,
                static_cast<int>(off_z_ + nz_ - halo_z_) - 1};
    }

    /// Face layer extent in local memory coordinates for a given Cartesian
    /// direction (dx, dy, dz).  Returns send and recv index ranges for one
    /// plane of the interior boundary in that direction.
    /// Used by HaloTopologyBuilder to identify nodes to pack/unpack.
    struct FaceExtent {
        core::Index sx_beg, sx_end, sy_beg, sy_end, sz_beg, sz_end;
        core::Index rx_beg, rx_end, ry_beg, ry_end, rz_beg, rz_end;
    };
    FaceExtent face_extent(int dx, int dy, int dz) const {
        core::Index ix0 = inner_x_begin(), ix1 = inner_x_end();
        core::Index iy0 = inner_y_begin(), iy1 = inner_y_end();
        core::Index iz0 = inner_z_begin(), iz1 = inner_z_end();
        FaceExtent fe{ix0, ix1, iy0, iy1, iz0, iz1, ix0, ix1, iy0, iy1, iz0, iz1};
        if (halo_x_ > 0) {
            if      (dx > 0) { fe.sx_beg = ix1 - 1; fe.sx_end = ix1;     fe.rx_beg = ix1;     fe.rx_end = ix1 + 1; }
            else if (dx < 0) { fe.sx_beg = ix0;     fe.sx_end = ix0 + 1; fe.rx_beg = ix0 - 1; fe.rx_end = ix0;     }
        }
        if (halo_y_ > 0) {
            if      (dy > 0) { fe.sy_beg = iy1 - 1; fe.sy_end = iy1;     fe.ry_beg = iy1;     fe.ry_end = iy1 + 1; }
            else if (dy < 0) { fe.sy_beg = iy0;     fe.sy_end = iy0 + 1; fe.ry_beg = iy0 - 1; fe.ry_end = iy0;     }
        }
        if (halo_z_ > 0) {
            if      (dz > 0) { fe.sz_beg = iz1 - 1; fe.sz_end = iz1;     fe.rz_beg = iz1;     fe.rz_end = iz1 + 1; }
            else if (dz < 0) { fe.sz_beg = iz0;     fe.sz_end = iz0 + 1; fe.rz_beg = iz0 - 1; fe.rz_end = iz0;     }
        }
        return fe;
    }

    /// Full pipeline: flat memory index → wrapped global coordinates.
    /// Combines index_to_coord, halo-stripping, local_to_global, and
    /// periodic wrapping.  Returns false when the node lies outside the
    /// global domain even after wrapping (MPI padding / corner ghost).
    bool local_to_global_wrapped(core::Index mem_idx,
                                 const GridSpec& global_grid,
                                 int& gx, int& gy, int& gz) const {
        int ix, iy, iz;
        index_to_coord(mem_idx, ix, iy, iz);
        local_to_global(ix - halo_x_, iy - halo_y_, iz - halo_z_, gx, gy, gz);
        if (global_grid.per_x) gx = wrap_coord(gx, static_cast<int>(global_grid.Nx));
        if (global_grid.per_y) gy = wrap_coord(gy, static_cast<int>(global_grid.Ny));
        if (global_grid.per_z) gz = wrap_coord(gz, static_cast<int>(global_grid.Nz));
        return gx >= 0 && gx < static_cast<int>(global_grid.Nx)
            && gy >= 0 && gy < static_cast<int>(global_grid.Ny)
            && gz >= 0 && gz < static_cast<int>(global_grid.Nz);
    }

    // =========================================================================
    //  Setters (for deferred initialisation by DomainDecomposer)
    // =========================================================================

    void set_global_offset(core::Index ox, core::Index oy, core::Index oz) {
        off_x_ = ox; off_y_ = oy; off_z_ = oz;
    }
    void set_level(int lvl) { level_ = lvl; }
    void set_periodicity(bool px, bool py, bool pz) {
        per_x_ = px; per_y_ = py; per_z_ = pz;
    }

    // =========================================================================
    //  Coordinate mapping — member (use this->Nx/Ny/Nz)
    // =========================================================================

    /// Convert a 1D flat memory index to 3D local coordinates.
    OPENCAL_HOST_DEVICE
    void index_to_coord(core::Index idx, int& i, int& j, int& k) const {
        core::Index plane = nx_ * ny_;
        k = static_cast<int>(idx / plane);
        core::Index rem = idx % plane;
        j = static_cast<int>(rem / nx_);
        i = static_cast<int>(rem % nx_);
    }

    /// Convert 3D local coordinates to a 1D flat memory index.
    OPENCAL_HOST_DEVICE
    core::Index coord_to_index(int i, int j, int k) const {
        return static_cast<core::Index>(k) * (nx_ * ny_)
             + static_cast<core::Index>(j) * nx_
             + static_cast<core::Index>(i);
    }

    // =========================================================================
    //  Coordinate mapping — static (for preprocessing, no Block needed)
    // =========================================================================

    /// Static 3D: flat index → coordinates.  Zero-allocation, for tight loops.
    OPENCAL_HOST_DEVICE
    static void index_to_coord_static(core::Index idx,
                                       core::Index Nx, core::Index Ny,
                                       core::Index& x, core::Index& y, core::Index& z) {
        core::Index plane = Nx * Ny;
        z = idx / plane;
        core::Index rem = idx % plane;
        y = rem / Nx;
        x = rem % Nx;
    }

    /// Static 2D: flat index → coordinates.
    OPENCAL_HOST_DEVICE
    static void index_to_coord_static(core::Index idx,
                                       core::Index Nx,
                                       core::Index& x, core::Index& y) {
        x = idx % Nx;
        y = idx / Nx;
    }

    /// Static 3D: coordinates → flat index.
    OPENCAL_HOST_DEVICE
    static core::Index coord_to_index_static(core::Index x, core::Index y, core::Index z,
                                              core::Index Nx, core::Index Ny) {
        return z * (Nx * Ny) + y * Nx + x;
    }

    /// Static 2D: coordinates → flat index.
    OPENCAL_HOST_DEVICE
    static core::Index coord_to_index_static(core::Index x, core::Index y,
                                              core::Index Nx) {
        return y * Nx + x;
    }

    /// Wrap a coordinate into [0, N) using the canonical LBM periodic formula.
    /// Returns coord unchanged when N == 0 (no wrapping).
    static int wrap_coord(int coord, int N) {
        if (N <= 0) return coord;
        return (coord % N + N) % N;
    }

    /// Count FLUID nodes in the interior of a BlockDomain.
    /// Returns block.num_inner_nodes() when flag_field is nullptr (every node counts).
    static core::Index count_fluid_nodes(const BlockDomain& block,
                                         const FlagField* flag_field);

    // =========================================================================
    //  Global ↔ local coordinate mapping
    // =========================================================================

    /**
     * @brief Map local physical coordinates → global coordinates.
     *
     * li/lj/lk are relative to the inner (physical) grid origin.
     * The method adds the global offset to produce global coordinates.
     */
    void local_to_global(int li, int lj, int lk,
                         int& gi, int& gj, int& gk) const {
        gi = static_cast<int>(off_x_) + li;
        gj = static_cast<int>(off_y_) + lj;
        gk = static_cast<int>(off_z_) + lk;
    }

    /**
     * @brief Map global coordinates → local memory index.
     *
     * Returns std::nullopt if (gi, gj, gk) falls outside this block's
     * physical domain (including halo layers for MPI overlap checking).
     */
    std::optional<core::Index> global_to_local(int gi, int gj, int gk) const {
        int li = gi - static_cast<int>(off_x_);
        int lj = gj - static_cast<int>(off_y_);
        int lk = gk - static_cast<int>(off_z_);

        // Include halo layers: memory coords span [0, Nx)
        if (li < 0 || li >= static_cast<int>(nx_)) return std::nullopt;
        if (lj < 0 || lj >= static_cast<int>(ny_)) return std::nullopt;
        if (lk < 0 || lk >= static_cast<int>(nz_)) return std::nullopt;

        return coord_to_index(li, lj, lk);
    }

    /**
     * @brief Compute the 1D global index for a given global coordinate.
     *
     * Uses the global domain dimensions — caller must provide them, as the
     * Block does not own the global GridSpec (that lives in BlockForest).
     */
    OPENCAL_HOST_DEVICE
    static core::Index global_index(int gi, int gj, int gk,
                                     core::Index global_Nx, core::Index global_Ny) {
        return static_cast<core::Index>(gk) * (global_Nx * global_Ny)
             + static_cast<core::Index>(gj) * global_Nx
             + static_cast<core::Index>(gi);
    }

    // =========================================================================
    //  AMR coordinate mapping
    // =========================================================================

    /**
     * @brief Map local coordinates → parent-block coordinates (coarsening).
     *
     * Uses the standard AMR refinement ratio (default 2).
     */
    void coord_to_parent(int li, int lj, int lk,
                         int& pli, int& plj, int& plk,
                         core::Index refinement_ratio = 2) const {
        pli = li / static_cast<int>(refinement_ratio);
        plj = lj / static_cast<int>(refinement_ratio);
        plk = lk / static_cast<int>(refinement_ratio);
    }

    /**
     * @brief Map parent coordinate → child coordinate range along one axis.
     *
     * Returns [child_begin, child_end) for the given parent cell.
     */
    std::pair<core::Index, core::Index> coord_to_child_range(
        int pcoord, int /*dim*/,
        core::Index refinement_ratio = 2) const {
        core::Index base = static_cast<core::Index>(pcoord) * refinement_ratio;
        return {base, base + refinement_ratio};
    }

    // =========================================================================
    //  Template methods — neighbour lookup & offsets
    //  (defined below after the required helper includes)
    // =========================================================================

    /**
     * @brief Static neighbour lookup — canonical implementation.
     *
     * Safe path (bounds-checked + periodic wrapping).  Does not require a
     * BlockDomain instance.  Member neighbor() delegates here.
     *
     * @tparam Lattice  Lattice descriptor (D2Q9, D3Q19, …).
     */
    template <typename Lattice>
    OPENCAL_HOST_DEVICE
    static std::optional<core::Index> neighbor_static(
        core::Index idx, int direction,
        core::Index Nx, core::Index Ny, core::Index Nz,
        bool per_x = false, bool per_y = false, bool per_z = false);

    /**
     * @brief Get the neighbour of `idx` along Lattice direction `dir`.
     *
     * Convenience wrapper around neighbor_static using this block's topology.
     *
     * @tparam Lattice  Lattice descriptor (D2Q9, D3Q19, …).
     */
    template <typename Lattice>
    std::optional<core::Index> neighbor(core::Index idx, int dir) const;

    /**
     * @brief Precompute gather offsets for inner-node fast path.
     *
     * Cold-path initialisation — call once, reuse across time steps.
     */
    template <typename Lattice>
    NeighborOffsets<Lattice> precompute_offsets() const;

    /**
     * @brief Check whether all Q Lattice neighbours of `idx` are in-bounds.
     *
     * An inner node can safely use the precomputed-offset fast path.
     */
    template <typename Lattice>
    bool is_inner(core::Index idx) const;

private:
    core::Index block_id_;
    core::Index nx_, ny_, nz_;
    int         halo_x_, halo_y_, halo_z_;

    // ── New fields (Phase 1) ──
    core::Index off_x_ = 0, off_y_ = 0, off_z_ = 0;
    int         level_ = 0;
    bool        per_x_ = false, per_y_ = false, per_z_ = false;
    /// 六面各自的角色，位序见 face_index()。默认 Physical：没有任何邻居信息
    /// 时把边界当成物理域边，比当成通信面安全（不会等一个永远不来的消息）。
    std::uint8_t face_comm_mask_ = 0;
};

// =============================================================================
//  Transition alias
// =============================================================================

using Block = BlockDomain;

} // namespace opencal::domain

// =============================================================================
//  Template method implementations
// =============================================================================

namespace opencal::domain {

// ── Static neighbour lookup (canonical implementation) ──

template <typename Lattice>
OPENCAL_HOST_DEVICE
std::optional<core::Index> BlockDomain::neighbor_static(
    core::Index idx, int direction,
    core::Index Nx, core::Index Ny, core::Index Nz,
    bool per_x, bool per_y, bool per_z)
{
    if constexpr (Lattice::D == 2) {
        core::Index x, y;
        index_to_coord_static(idx, Nx, x, y);

        int nx = static_cast<int>(x) + Lattice::c[direction][0];
        int ny = static_cast<int>(y) + Lattice::c[direction][1];

        if (per_x) {
            nx = wrap_coord(nx, static_cast<int>(Nx));
        } else if (nx < 0 || nx >= static_cast<int>(Nx)) {
            return std::nullopt;
        }
        if (per_y) {
            ny = wrap_coord(ny, static_cast<int>(Ny));
        } else if (ny < 0 || ny >= static_cast<int>(Ny)) {
            return std::nullopt;
        }
        return coord_to_index_static(
            static_cast<core::Index>(nx),
            static_cast<core::Index>(ny), Nx);
    } else {
        core::Index x, y, z;
        index_to_coord_static(idx, Nx, Ny, x, y, z);

        int nx = static_cast<int>(x) + Lattice::c[direction][0];
        int ny = static_cast<int>(y) + Lattice::c[direction][1];
        int nz = static_cast<int>(z) + Lattice::c[direction][2];

        if (per_x) {
            nx = wrap_coord(nx, static_cast<int>(Nx));
        } else if (nx < 0 || nx >= static_cast<int>(Nx)) {
            return std::nullopt;
        }
        if (per_y) {
            ny = wrap_coord(ny, static_cast<int>(Ny));
        } else if (ny < 0 || ny >= static_cast<int>(Ny)) {
            return std::nullopt;
        }
        if (per_z) {
            nz = wrap_coord(nz, static_cast<int>(Nz));
        } else if (nz < 0 || nz >= static_cast<int>(Nz)) {
            return std::nullopt;
        }
        return coord_to_index_static(
            static_cast<core::Index>(nx),
            static_cast<core::Index>(ny),
            static_cast<core::Index>(nz), Nx, Ny);
    }
}

// ── Member neighbour (delegates to static) ──

template <typename Lattice>
std::optional<core::Index> BlockDomain::neighbor(core::Index idx, int dir) const {
    return neighbor_static<Lattice>(idx, dir,
                                    nx_, ny_, nz_,
                                    per_x_, per_y_, per_z_);
}

// ── Precompute offsets ──

template <typename Lattice>
NeighborOffsets<Lattice> BlockDomain::precompute_offsets() const {
    return NeighborOffsets<Lattice>::compute(nx_, ny_, nz_);
}

// ── Inner check (uses neighbor_static for bounds checking) ──

template <typename Lattice>
bool BlockDomain::is_inner(core::Index idx) const {
    for (int dir = 0; dir < Lattice::Q; ++dir) {
        if (!neighbor_static<Lattice>(idx, dir,
                                       nx_, ny_, nz_,
                                       per_x_, per_y_, per_z_).has_value())
            return false;
    }
    return true;
}

// ── count_fluid_nodes — shared by GreedyBalancer and MortonBalancer ──

inline core::Index BlockDomain::count_fluid_nodes(
    const BlockDomain& block, const FlagField* flag_field)
{
    if (!flag_field) {
        return block.num_inner_nodes();
    }

    core::Index count = 0;
    core::Index ix0 = block.inner_x_begin();
    core::Index ix1 = block.inner_x_end();
    core::Index iy0 = block.inner_y_begin();
    core::Index iy1 = block.inner_y_end();
    core::Index iz0 = block.inner_z_begin();
    core::Index iz1 = block.inner_z_end();

    for (core::Index iz = iz0; iz < iz1; ++iz)
        for (core::Index iy = iy0; iy < iy1; ++iy)
            for (core::Index ix = ix0; ix < ix1; ++ix) {
                core::Index idx = coord_to_index_static(ix, iy, iz, block.nx(), block.ny());
                if (flag_field->get_flag(idx) == NodeFlag::FLUID)
                    ++count;
            }
    return count;
}

} // namespace opencal::domain
