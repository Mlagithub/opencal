#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/indexing.hpp>
#include <optional>
#include <array>
#include <algorithm>

namespace opencal::lbm::domain {

/**
 * @brief Unified neighbor-index lookup for LBM lattice directions.
 *
 * Computes the 1D flat index of the neighbor reached by moving from `idx`
 * along Lattice direction `i` (i.e., to `x + c_i`).
 *
 * For nodes where the neighbor falls outside the domain, returns
 * std::nullopt.  The caller (boundary condition or collision operator)
 * decides how to handle the missing neighbor based on its own physics.
 *
 * This is the **safe path** used by:
 *   - Phase B1  (boundary nodes)
 *   - Phase B3  (outer collision nodes near domain edges)
 *
 * For Phase B2 (inner collision nodes), prefer the fast path via
 * NeighborOffsets::gather_offset (see neighbor_offsets.hpp).
 *
 * @tparam Lattice  Lattice descriptor (D2Q9, D3Q19, D3Q27).
 * @param idx       Flat linear index of the current node.
 * @param direction Lattice direction index (0 <= i < Q).
 * @param Nx, Ny, Nz  Grid dimensions.  Nz=1 for 2D.
 * @return std::optional<Index>  Neighbor index, or nullopt if out of bounds.
 */
template <typename Lattice>
inline std::optional<core::Index> neighbor_index(
    core::Index idx, int direction,
    core::Index Nx, core::Index Ny, core::Index Nz = 1)
{
    if constexpr (Lattice::D == 2) {
        core::Index x, y;
        index_to_coord(idx, Nx, x, y);

        int nx = static_cast<int>(x) + Lattice::cx[direction];
        int ny = static_cast<int>(y) + Lattice::cy[direction];

        if (nx < 0 || nx >= static_cast<int>(Nx) ||
            ny < 0 || ny >= static_cast<int>(Ny)) {
            return std::nullopt;
        }
        return coord_to_index(static_cast<core::Index>(nx),
                              static_cast<core::Index>(ny), Nx);
    } else {
        core::Index x, y, z;
        index_to_coord(idx, Nx, Ny, x, y, z);

        int nx = static_cast<int>(x) + Lattice::cx[direction];
        int ny = static_cast<int>(y) + Lattice::cy[direction];
        int nz = static_cast<int>(z) + Lattice::cz[direction];

        if (nx < 0 || nx >= static_cast<int>(Nx) ||
            ny < 0 || ny >= static_cast<int>(Ny) ||
            nz < 0 || nz >= static_cast<int>(Nz)) {
            return std::nullopt;
        }
        return coord_to_index(static_cast<core::Index>(nx),
                              static_cast<core::Index>(ny),
                              static_cast<core::Index>(nz), Nx, Ny);
    }
}

} // namespace opencal::lbm::domain
