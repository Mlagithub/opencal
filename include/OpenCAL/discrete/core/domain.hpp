#ifndef OPENCAL_CPP_CORE_DOMAIN_HPP
#define OPENCAL_CPP_CORE_DOMAIN_HPP

#include "types.hpp"
#include "coordinate.hpp"
#include <stdexcept>
#include <optional>
#include <array>

namespace OpenCAL::Discrete {

/**
 * @brief Represents the spatial domain of the cellular automaton, managing sizes and index mapping.
 *        Supports Ghost Cells (Halo regions) to eliminate boundary checks during rule execution.
 * 
 * @tparam Dim The number of dimensions.
 */
template <std::size_t Dim>
class Domain {
private:
    std::array<int, Dim> physical_extents;
    std::array<int, Dim> memory_extents;
    int halo_radius;
    
    std::size_t total_physical_size;
    std::size_t total_memory_size;

    constexpr void calculateSizes() {
        total_physical_size = 1;
        total_memory_size = 1;
        for (std::size_t i = 0; i < Dim; ++i) {
            memory_extents[i] = physical_extents[i] + 2 * halo_radius;
            total_physical_size *= physical_extents[i];
            total_memory_size *= memory_extents[i];
        }
    }

public:
    template <typename... Args, typename = std::enable_if_t<sizeof...(Args) == Dim>>
    constexpr Domain(Args... args) : physical_extents{static_cast<int>(args)...}, halo_radius(1) {
        calculateSizes();
    }

    constexpr Domain(const std::array<int, Dim>& ext, int radius = 1) : physical_extents(ext), halo_radius(radius) {
        calculateSizes();
    }

    constexpr void setHaloRadius(int radius) {
        halo_radius = radius;
        calculateSizes();
    }

    constexpr int getHaloRadius() const {
        return halo_radius;
    }

    constexpr std::size_t getPhysicalSize() const {
        return total_physical_size;
    }

    constexpr std::size_t getMemorySize() const {
        return total_memory_size;
    }

    constexpr int getExtent(std::size_t dim) const {
        return physical_extents[dim];
    }
    
    constexpr int getMemoryExtent(std::size_t dim) const {
        return memory_extents[dim];
    }

    /**
     * @brief Maps a 1D memory flat index back to a physical multidimensional coordinate.
     */
    constexpr Coordinate<Dim> getCoord(std::size_t flat_index) const {
        Coordinate<Dim> coord;
        std::size_t temp = flat_index;
        for (int i = Dim - 1; i >= 0; --i) {
            coord[i] = static_cast<int>(temp % memory_extents[i]) - halo_radius;
            temp /= memory_extents[i];
        }
        return coord;
    }

    /**
     * @brief Maps a multidimensional physical coordinate to a 1D memory index.
     *        This automatically accounts for the halo offset.
     */
    constexpr std::optional<std::size_t> getIndexFlat(const Coordinate<Dim>& coord) const {
        std::size_t index = 0;
        std::size_t multiplier = 1;
        for (int i = Dim - 1; i >= 0; --i) {
            int mem_coord = coord[i] + halo_radius;
            // Allow returning the index even if it falls into the halo region, 
            // but return nullopt if it falls completely outside the allocated memory.
            if (mem_coord < 0 || mem_coord >= memory_extents[i]) {
                return std::nullopt;
            }
            index += static_cast<std::size_t>(mem_coord) * multiplier;
            multiplier *= memory_extents[i];
        }
        return index;
    }
    
    /**
     * @brief Dynamic boundary index lookup.
     *        With Ghost cells, runtime boundary check is generally avoided. 
     *        This is kept for compatibility or manual boundary queries.
     */
    constexpr std::optional<std::size_t> getIndex(const Coordinate<Dim>& coord, BoundaryCondition bc) const {
        if (bc == BoundaryCondition::Toroidal) {
            Coordinate<Dim> wrapped_coord;
            for (std::size_t i = 0; i < Dim; ++i) {
                int wrapped_val = coord[i] % physical_extents[i];
                if (wrapped_val < 0) {
                    wrapped_val += physical_extents[i];
                }
                wrapped_coord[i] = wrapped_val;
            }
            return getIndexFlat(wrapped_coord);
        } else {
            return getIndexFlat(coord);
        }
    }
};

using Domain1D = Domain<1>;
using Domain2D = Domain<2>;
using Domain3D = Domain<3>;

} // namespace OpenCAL::Discrete

#endif // OPENCAL_CPP_CORE_DOMAIN_HPP
