#ifndef OPENCAL_CPP_CORE_NEIGHBORHOOD_HPP
#define OPENCAL_CPP_CORE_NEIGHBORHOOD_HPP

#include "coordinate.hpp"
#include "domain.hpp"
#include <vector>
#include <cstddef>

namespace OpenCAL::Discrete {

/**
 * @brief Represents the neighborhood relation of a cellular automaton.
 *        It essentially contains the offsets of the neighboring cells relative to the central cell.
 * 
 * @tparam Dim The number of dimensions.
 */
template <std::size_t Dim>
class Neighborhood {
private:
    std::vector<Coordinate<Dim>> offsets;
    std::vector<std::ptrdiff_t> memory_offsets;

public:
    Neighborhood() = default;

    explicit Neighborhood(const std::vector<Coordinate<Dim>>& relative_offsets) 
        : offsets(relative_offsets) {}

    void addNeighbor(const Coordinate<Dim>& offset) {
        offsets.push_back(offset);
    }

    const std::vector<Coordinate<Dim>>& getOffsets() const {
        return offsets;
    }

    std::size_t size() const {
        return offsets.size();
    }

    const Coordinate<Dim>& getOffset(std::size_t index) const {
        return offsets[index];
    }

    /**
     * @brief Precomputes the 1D memory offset for each neighbor based on the domain's memory sizes.
     *        This enables O(1) neighbor lookups without any bounds checking or modulo arithmetic during execution.
     */
    void precomputeMemoryOffsets(const Domain<Dim>* domain) {
        memory_offsets.clear();
        for (const auto& offset : offsets) {
            std::ptrdiff_t flat_offset = 0;
            std::size_t multiplier = 1;
            for (int i = Dim - 1; i >= 0; --i) {
                flat_offset += static_cast<std::ptrdiff_t>(offset[i]) * multiplier;
                multiplier *= domain->getMemoryExtent(i);
            }
            memory_offsets.push_back(flat_offset);
        }
    }

    /**
     * @brief Returns the precomputed 1D memory offset for a neighbor.
     */
    std::ptrdiff_t getMemoryOffset(std::size_t index) const {
        return memory_offsets[index];
    }
};

using Neighborhood2D = Neighborhood<2>;
using Neighborhood3D = Neighborhood<3>;

namespace PredefinedNeighborhoods {

/**
 * @brief Factory for 2D Von Neumann Neighborhood.
 *        Contains the center and its 4 orthogonal neighbors (N, S, E, W).
 */
inline Neighborhood2D createVonNeumann2D() {
    return Neighborhood2D({
        Coordinate2D(0, 0),
        Coordinate2D(-1, 0), // North
        Coordinate2D(0, -1), // West
        Coordinate2D(0, 1),  // East
        Coordinate2D(1, 0)   // South
    });
}

/**
 * @brief Factory for 2D Moore Neighborhood.
 *        Contains the center and its 8 surrounding neighbors.
 */
inline Neighborhood2D createMoore2D() {
    return Neighborhood2D({
        Coordinate2D(0, 0),
        Coordinate2D(-1, 0),  // North
        Coordinate2D(0, -1),  // West
        Coordinate2D(0, 1),   // East
        Coordinate2D(1, 0),   // South
        Coordinate2D(-1, -1), // NW
        Coordinate2D(1, -1),  // SW
        Coordinate2D(1, 1),   // SE
        Coordinate2D(-1, 1)   // NE
    });
}

/**
 * @brief Factory for 3D Von Neumann Neighborhood (6 faces).
 */
inline Neighborhood3D createVonNeumann3D() {
    return Neighborhood3D({
        Coordinate3D(0, 0, 0),
        Coordinate3D(-1, 0, 0),
        Coordinate3D(1, 0, 0),
        Coordinate3D(0, -1, 0),
        Coordinate3D(0, 1, 0),
        Coordinate3D(0, 0, -1),
        Coordinate3D(0, 0, 1)
    });
}

} // namespace PredefinedNeighborhoods

} // namespace OpenCAL::Discrete

#endif // OPENCAL_CPP_CORE_NEIGHBORHOOD_HPP
