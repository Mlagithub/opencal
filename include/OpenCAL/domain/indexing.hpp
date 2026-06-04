#pragma once

#include <OpenCAL/core/types.hpp>

namespace opencal::lbm::domain {

/**
 * @brief Convert a 1D flat index to 2D (x, y) coordinates.
 *
 * @param idx  Flat linear index.
 * @param Nx   Grid dimension in x.
 * @param[out] x  Computed x-coordinate.
 * @param[out] y  Computed y-coordinate.
 */
inline void index_to_coord(core::Index idx, core::Index Nx,
                           core::Index& x, core::Index& y) {
    x = idx % Nx;
    y = idx / Nx;
}

/**
 * @brief Convert a 1D flat index to 3D (x, y, z) coordinates.
 *
 * @param idx  Flat linear index.
 * @param Nx   Grid dimension in x.
 * @param Ny   Grid dimension in y.
 * @param[out] x  Computed x-coordinate.
 * @param[out] y  Computed y-coordinate.
 * @param[out] z  Computed z-coordinate.
 */
inline void index_to_coord(core::Index idx, core::Index Nx, core::Index Ny,
                           core::Index& x, core::Index& y, core::Index& z) {
    core::Index plane = Nx * Ny;
    z = idx / plane;
    core::Index rem = idx % plane;
    y = rem / Nx;
    x = rem % Nx;
}

/**
 * @brief Convert 2D (x, y) coordinates to a 1D flat index.
 *
 * @return Flat linear index = y * Nx + x.
 */
inline core::Index coord_to_index(core::Index x, core::Index y,
                                  core::Index Nx) {
    return y * Nx + x;
}

/**
 * @brief Convert 3D (x, y, z) coordinates to a 1D flat index.
 *
 * @return Flat linear index = z * Nx * Ny + y * Nx + x.
 */
inline core::Index coord_to_index(core::Index x, core::Index y, core::Index z,
                                  core::Index Nx, core::Index Ny) {
    return z * (Nx * Ny) + y * Nx + x;
}

} // namespace opencal::lbm::domain
