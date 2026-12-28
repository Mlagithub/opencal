#pragma once

#include <OpenCAL/core/types.hpp>

#include <algorithm>
#include <cstddef>
#include <tuple>
#include <vector>

namespace opencal::domain
{

    /**
     * @brief Cache-blocking sub-block shape (3D brick).
     *
     * Tuned to fit one sub-block's working set (Q × bx×by×bz doubles)
     * into L2 cache (~256 KB typical). Default: 32×8×4 ≈ 1024 nodes.
     */
    struct BlockShape
    {
        core::Index bx = 32, by = 8, bz = 4;
    };

    /**
     * @brief Morton (Z-order) spatial-filling curve mapper.
     *
     * Reorders node indices to improve cache locality during collision
     * sweeps.  Sub-blocks are visited in Z-order; within each sub-block,
     * nodes are traversed in row-major order.
     */
    class CacheBlockMapper
    {
      public:
        /// Determine optimal block shape for a given cache size and lattice.
        static BlockShape optimize(core::Index /*Nx*/, core::Index /*Ny*/, core::Index /*Nz*/,
                                   std::size_t cache_bytes = 256 * 1024, int Q = 19)
        {
            BlockShape bs;
            // Target: Q × bx×by×bz × sizeof(double) ≈ cache_bytes / 2
            std::size_t target = cache_bytes / (2 * Q * sizeof(core::real_t));
            bs.bx = static_cast<core::Index>(std::min<std::size_t>(32, target));
            bs.by = static_cast<core::Index>(std::min<std::size_t>(8, target / bs.bx));
            bs.bz = static_cast<core::Index>(std::min<std::size_t>(4, target / (bs.bx * bs.by)));
            return bs;
        }

        /// Build reordered traversal indices using Morton Z-order.
        std::vector<core::Index> build_traversal_order(core::Index Nx, core::Index Ny,
                                                       core::Index Nz, const BlockShape &bs) const
        {
            core::Index nbx = (Nx + bs.bx - 1) / bs.bx;
            core::Index nby = (Ny + bs.by - 1) / bs.by;
            core::Index nbz = (Nz + bs.bz - 1) / bs.bz;

            // Generate block coordinates and sort by Morton code (Z-order)
            std::vector<std::tuple<uint64_t, core::Index, core::Index, core::Index>> blocks;
            blocks.reserve(nbx * nby * nbz);
            for (core::Index bz = 0; bz < nbz; ++bz)
                for (core::Index by = 0; by < nby; ++by)
                    for (core::Index bx = 0; bx < nbx; ++bx)
                        blocks.emplace_back(morton3(bx, by, bz), bx, by, bz);
            std::sort(blocks.begin(), blocks.end()); // sort by Morton code

            // Expand blocks in Z-order, within each block: row-major (x-major)
            std::vector<core::Index> order;
            order.reserve(Nx * Ny * Nz);
            for (auto &[code, bx, by, bz] : blocks)
            {
                core::Index iz0 = bz * bs.bz, iz1 = std::min((bz + 1) * bs.bz, Nz);
                core::Index iy0 = by * bs.by, iy1 = std::min((by + 1) * bs.by, Ny);
                core::Index ix0 = bx * bs.bx, ix1 = std::min((bx + 1) * bs.bx, Nx);
                for (core::Index iz = iz0; iz < iz1; ++iz)
                    for (core::Index iy = iy0; iy < iy1; ++iy)
                        for (core::Index ix = ix0; ix < ix1; ++ix)
                            order.push_back(iz * Nx * Ny + iy * Nx + ix);
            }
            return order;
        }

      private:
        /// Morton (Z-order) encode a 3D coordinate by interleaving bits.
        /// Uses 21-bit resolution per axis (63-bit total), sufficient for N < 2^21 ≈ 2M.
        static uint64_t morton3(core::Index x, core::Index y, core::Index z)
        {
            auto expand = [](uint64_t v) -> uint64_t
            {
                v = (v | (v << 32)) & 0x7fff00000000FFFFULL;
                v = (v | (v << 16)) & 0x00ff0000ff0000ffULL;
                v = (v | (v << 8)) & 0xf00f00f00f00f00fULL;
                v = (v | (v << 4)) & 0xc30c30c30c30c30cULL;
                v = (v | (v << 2)) & 0x9249249249249249ULL;
                return v;
            };
            return expand(static_cast<uint64_t>(x)) | (expand(static_cast<uint64_t>(y)) << 1) |
                   (expand(static_cast<uint64_t>(z)) << 2);
        }
    };

} // namespace opencal::domain
