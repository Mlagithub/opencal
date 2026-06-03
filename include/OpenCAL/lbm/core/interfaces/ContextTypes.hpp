#pragma once

#include <OpenCAL/lbm/core/types.hpp>

namespace opencal::lbm::core {

/**
 * @brief Subdomain/block topology query utility with zero virtual function overhead.
 */
struct TopologyQuery {
    Index Nx;
    Index Ny;
    Index Nz;

    /**
     * @brief Computes 1D index offset based on directions.
     */
    template <typename Lattice>
    inline Index neighbor_index(Index current_idx, int direction) const {
        int cx = Lattice::cx[direction];
        int cy = Lattice::cy[direction];
        
        if constexpr (Lattice::D == 2) {
            int nx = static_cast<int>(current_idx % Nx) + cx;
            int ny = static_cast<int>(current_idx / Nx) + cy;
            return static_cast<Index>(ny * Nx + nx);
        } else {
            int cz = Lattice::cz[direction];
            int plane = Nx * Ny;
            int z = static_cast<int>(current_idx / plane);
            int rem = static_cast<int>(current_idx % plane);
            int y = rem / Nx;
            int x = rem % Nx;
            
            return static_cast<Index>((z + cz) * plane + (y + cy) * Nx + (x + cx));
        }
    }
};

/**
 * @brief Zero-overhead local node context, holding local macroscopic quantities and parameters.
 */
struct NodeContext {
    real_t rho{1.0};
    real_t ux{0.0};
    real_t uy{0.0};
    real_t uz{0.0};
    
    real_t relaxation_time{1.0};
    int phase_id{0}; // Reserved for future multiphase flows
};

} // namespace opencal::lbm::core
