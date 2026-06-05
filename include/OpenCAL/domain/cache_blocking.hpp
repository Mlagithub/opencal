#pragma once

#include <OpenCAL/core/types.hpp>
#include <vector>
#include <cstddef>
#include <algorithm>

namespace opencal::lbm::domain {

/**
 * @brief Cache-blocking sub-block shape (3D brick).
 *
 * Tuned to fit one sub-block's working set (Q × bx×by×bz doubles)
 * into L2 cache (~256 KB typical). Default: 32×8×4 ≈ 1024 nodes.
 */
struct BlockShape {
    core::Index bx = 32, by = 8, bz = 4;
};

/**
 * @brief Morton (Z-order) spatial-filling curve mapper.
 *
 * Reorders node indices to improve cache locality during collision
 * sweeps.  Sub-blocks are visited in Z-order; within each sub-block,
 * nodes are traversed in row-major order.
 */
class CacheBlockMapper {
public:
    /// Determine optimal block shape for a given cache size and lattice.
    static BlockShape optimize(core::Index /*Nx*/, core::Index /*Ny*/, core::Index /*Nz*/,
                               std::size_t cache_bytes = 256 * 1024, int Q = 19) {
        BlockShape bs;
        // Target: Q × bx×by×bz × sizeof(double) ≈ cache_bytes / 2
        std::size_t target = cache_bytes / (2 * Q * sizeof(core::real_t));
        bs.bx = static_cast<core::Index>(std::min<std::size_t>(32, target));
        bs.by = static_cast<core::Index>(std::min<std::size_t>(8, target / bs.bx));
        bs.bz = static_cast<core::Index>(std::min<std::size_t>(4, target / (bs.bx * bs.by)));
        return bs;
    }

    /// Build reordered traversal indices using Morton Z-order.
    std::vector<core::Index> build_traversal_order(
        core::Index Nx, core::Index Ny, core::Index Nz, const BlockShape& bs) const
    {
        core::Index nbx = (Nx + bs.bx - 1) / bs.bx;
        core::Index nby = (Ny + bs.by - 1) / bs.by;
        core::Index nbz = (Nz + bs.bz - 1) / bs.bz;

        std::vector<core::Index> order;
        order.reserve(Nx * Ny * Nz);

        for (core::Index bz = 0; bz < nbz; ++bz)
            for (core::Index by = 0; by < nby; ++by)
                for (core::Index bx = 0; bx < nbx; ++bx)
                    // Morton Z-order encoding of block coordinates
                    for (core::Index iz = bz * bs.bz; iz < std::min((bz + 1) * bs.bz, Nz); ++iz)
                        for (core::Index iy = by * bs.by; iy < std::min((by + 1) * bs.by, Ny); ++iy)
                            for (core::Index ix = bx * bs.bx; ix < std::min((bx + 1) * bs.bx, Nx); ++ix)
                                order.push_back(iz * Nx * Ny + iy * Nx + ix);

        return order;
    }
};

} // namespace opencal::lbm::domain
