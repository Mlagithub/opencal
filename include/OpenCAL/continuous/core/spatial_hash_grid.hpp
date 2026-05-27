#ifndef OPENCAL_CPP_CORE_CONTINUOUS_SPATIAL_HASH_GRID_HPP
#define OPENCAL_CPP_CORE_CONTINUOUS_SPATIAL_HASH_GRID_HPP

#include "vector.hpp"
#include <unordered_map>
#include <vector>
#include <array>
#include <cmath>

namespace OpenCAL::Continuous {

namespace detail {
    // Basic hash combiner
    template <typename T>
    inline void hash_combine(std::size_t& seed, const T& v) {
        std::hash<T> hasher;
        seed ^= hasher(v) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
    }

    template <std::size_t Dim>
    struct ArrayHasher {
        std::size_t operator()(const std::array<int, Dim>& arr) const {
            std::size_t seed = 0;
            for (int val : arr) {
                hash_combine(seed, val);
            }
            return seed;
        }
    };
} // namespace detail

/**
 * @brief O(N) neighbor search structure for continuous particles.
 */
template <typename T, std::size_t Dim>
class SpatialHashGrid {
public:
    using CellIndex = std::array<int, Dim>;
    using ParticleList = std::vector<std::size_t>; // indices of particles
    
    SpatialHashGrid(T cell_size) : h(cell_size) {}

    void clear() {
        grid.clear();
    }

    void insert(std::size_t particle_idx, const Vector<T, Dim>& pos) {
        CellIndex idx = getCellIndex(pos);
        grid[idx].push_back(particle_idx);
    }

    CellIndex getCellIndex(const Vector<T, Dim>& pos) const {
        CellIndex idx;
        for (std::size_t i = 0; i < Dim; ++i) {
            idx[i] = static_cast<int>(std::floor(pos[i] / h));
        }
        return idx;
    }

    // A helper to query neighbors. 
    // Since generating dynamic nested loops for Dim is complex, we provide a 2D specialization
    // or a generalized iterative offset generator.
    std::vector<std::size_t> queryNeighbors(const Vector<T, Dim>& pos) const {
        std::vector<std::size_t> neighbors;
        CellIndex center = getCellIndex(pos);
        
        // Simple bounded iteration for Dim (works up to Dim dynamically by iterative cartesian product)
        int total_cells = static_cast<int>(std::pow(3, Dim));
        
        for (int i = 0; i < total_cells; ++i) {
            CellIndex offset_idx = center;
            int temp = i;
            for (std::size_t d = 0; d < Dim; ++d) {
                int offset = (temp % 3) - 1; // -1, 0, 1
                offset_idx[d] += offset;
                temp /= 3;
            }
            
            auto it = grid.find(offset_idx);
            if (it != grid.end()) {
                neighbors.insert(neighbors.end(), it->second.begin(), it->second.end());
            }
        }
        
        return neighbors;
    }

private:
    T h;
    std::unordered_map<CellIndex, ParticleList, detail::ArrayHasher<Dim>> grid;
};

} // namespace OpenCAL::Continuous

#endif // OPENCAL_CPP_CORE_CONTINUOUS_SPATIAL_HASH_GRID_HPP
