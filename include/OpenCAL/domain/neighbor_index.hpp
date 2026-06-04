#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/indexing.hpp>
#include <optional>

namespace opencal::lbm::domain {

/**
 * @brief Unified neighbor-index lookup for LBM lattice directions.
 *
 * Computes the 1D flat index of the neighbor reached by moving from `idx`
 * along Lattice direction `i` (i.e., to `x + c_i`).
 *
 * For nodes where the neighbor falls outside the domain and the
 * corresponding periodic flag is false, returns std::nullopt.
 * If the periodic flag is true, out-of-bounds coordinates are
 * wrapped around (modulo the domain size).
 *
 * @tparam Lattice   Lattice descriptor (D2Q9, D3Q19, D3Q27).
 * @param idx        Flat linear index of the current node.
 * @param direction  Lattice direction index (0 <= i < Q).
 * @param Nx,Ny,Nz   Grid dimensions.  Nz=1 for 2D.
 * @param per_x,per_y,per_z  Periodic wrapping flags (default: false).
 * @return std::optional<Index>  Neighbor index, or nullopt if out of bounds.
 */
template <typename Lattice>
inline std::optional<core::Index> neighbor_index(
    core::Index idx, int direction,
    core::Index Nx, core::Index Ny, core::Index Nz = 1,
    bool per_x = false, bool per_y = false, bool per_z = false)
{
    if constexpr (Lattice::D == 2) {
        core::Index x, y;
        index_to_coord(idx, Nx, x, y);

        int nx = static_cast<int>(x) + Lattice::cx[direction];
        int ny = static_cast<int>(y) + Lattice::cy[direction];

        if (per_x) {
            nx = (nx % static_cast<int>(Nx) + static_cast<int>(Nx)) % static_cast<int>(Nx);
        } else if (nx < 0 || nx >= static_cast<int>(Nx)) {
            return std::nullopt;
        }
        if (per_y) {
            ny = (ny % static_cast<int>(Ny) + static_cast<int>(Ny)) % static_cast<int>(Ny);
        } else if (ny < 0 || ny >= static_cast<int>(Ny)) {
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

        if (per_x) {
            nx = (nx % static_cast<int>(Nx) + static_cast<int>(Nx)) % static_cast<int>(Nx);
        } else if (nx < 0 || nx >= static_cast<int>(Nx)) {
            return std::nullopt;
        }
        if (per_y) {
            ny = (ny % static_cast<int>(Ny) + static_cast<int>(Ny)) % static_cast<int>(Ny);
        } else if (ny < 0 || ny >= static_cast<int>(Ny)) {
            return std::nullopt;
        }
        if (per_z) {
            nz = (nz % static_cast<int>(Nz) + static_cast<int>(Nz)) % static_cast<int>(Nz);
        } else if (nz < 0 || nz >= static_cast<int>(Nz)) {
            return std::nullopt;
        }
        return coord_to_index(static_cast<core::Index>(nx),
                              static_cast<core::Index>(ny),
                              static_cast<core::Index>(nz), Nx, Ny);
    }
}

} // namespace opencal::lbm::domain
