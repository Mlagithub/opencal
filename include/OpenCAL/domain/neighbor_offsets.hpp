#pragma once

#include <OpenCAL/core/types.hpp>
#include <array>

namespace opencal::domain {

/**
 * @brief Precomputed linear-index offsets for fast neighbor access.
 *
 * For inner (non-boundary) fluid nodes, the neighbor at direction i always
 * exists.  The hot-path lookup can be reduced to a single integer addition:
 *
 *   neighbor_idx = idx + gather_offset[i]
 *
 * This eliminates coordinate conversion, bounds checking, and branch
 * prediction pressure, making the inner collision loop SIMD-friendly.
 *
 * The offsets are computed once during initialization (cold path) via
 * compute(Nx, Ny, Nz) and then stored for the entire simulation.
 *
 * Direction semantics (Pull scheme):
 *   gather_offset[i] is the offset along direction opp[i] (i.e. -c_i),
 *   because in the Pull scheme we gather f_i from x - c_i.
 *
 * @tparam Lattice  Lattice descriptor (D2Q9, D3Q19, D3Q27).
 */
template <typename Lattice>
struct NeighborOffsets {
    /// gather_offset[i] = linear index offset to reach the neighbor at x - c_i.
    std::array<core::Index, Lattice::Q> gather_offset{};

    /**
     * @brief Precompute all Q gather offsets for a given grid.
     *
     * Must be called once during initialization.  The result is used
     * in the hot path as:
     *   pdfs.f(idx + offsets.gather_offset[i], i, parity)
     *
     * @tparam PdfViewT  PdfView-compatible type carrying nx(), ny(), nz().
     */
    template <typename PdfViewT>
    static NeighborOffsets compute(const PdfViewT& pdfs) {
        const core::Index Nx = pdfs.nx();
        const core::Index Ny = pdfs.ny();
        const core::Index Nz = pdfs.nz();
        NeighborOffsets off;
        for (int i = 0; i < Lattice::Q; ++i) {
            // In the Pull scheme, we read f_i from x - c_i.
            // The offset along -c_i = -(cx[i] + cy[i]*Nx + cz[i]*Nx*Ny)
            core::Index d = 0;
            if constexpr (Lattice::D == 2) {
                d = static_cast<core::Index>(
                    -(Lattice::cx[i] + Lattice::cy[i] * static_cast<int>(Nx)));
            } else {
                d = static_cast<core::Index>(
                    -(Lattice::cx[i]
                    + Lattice::cy[i] * static_cast<int>(Nx)
                    + Lattice::cz[i] * static_cast<int>(Nx * Ny)));
            }
            off.gather_offset[i] = d;
        }
        return off;
    }

    /// Convenience overload accepting raw grid dimensions (e.g., for tests).
    static NeighborOffsets compute(core::Index Nx, core::Index Ny,
                                   core::Index Nz = 1) {
        NeighborOffsets off;
        for (int i = 0; i < Lattice::Q; ++i) {
            core::Index d = 0;
            if constexpr (Lattice::D == 2) {
                d = static_cast<core::Index>(
                    -(Lattice::cx[i] + Lattice::cy[i] * static_cast<int>(Nx)));
            } else {
                d = static_cast<core::Index>(
                    -(Lattice::cx[i]
                    + Lattice::cy[i] * static_cast<int>(Nx)
                    + Lattice::cz[i] * static_cast<int>(Nx * Ny)));
            }
            off.gather_offset[i] = d;
        }
        return off;
    }
};

} // namespace opencal::domain
