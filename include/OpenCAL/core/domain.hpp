#ifndef OPENCAL_CPP_CORE_DOMAIN_HPP
#define OPENCAL_CPP_CORE_DOMAIN_HPP

#include "types.hpp"
#include "coordinate.hpp"
#include <stdexcept>
#include <optional>

namespace OpenCAL {

/**
 * @brief Represents the spatial domain of the cellular automaton, managing sizes and index mapping.
 * 
 * @tparam Dim The number of dimensions.
 */
template <std::size_t Dim>
class Domain {
private:
    std::array<int, Dim> extents;
    std::size_t total_size;

    constexpr void calculateTotalSize() {
        total_size = 1;
        for (std::size_t i = 0; i < Dim; ++i) {
            total_size *= extents[i];
        }
    }

public:
    template <typename... Args, typename = std::enable_if_t<sizeof...(Args) == Dim>>
    constexpr Domain(Args... args) : extents{static_cast<int>(args)...} {
        calculateTotalSize();
    }

    constexpr Domain(const std::array<int, Dim>& ext) : extents(ext) {
        calculateTotalSize();
    }

    constexpr std::size_t size() const {
        return total_size;
    }

    constexpr int getExtent(std::size_t dim) const {
        return extents[dim];
    }

    /**
     * @brief Maps a multidimensional coordinate to a 1D index with Toroidal wrapping.
     */
    constexpr std::size_t getIndexToroidal(const Coordinate<Dim>& coord) const {
        std::size_t index = 0;
        std::size_t multiplier = 1;
        // Assuming row-major order: inner-most dimension varies fastest
        // For 2D (rows, cols): col varies fastest (multiplier = 1), then row (multiplier = cols)
        for (int i = Dim - 1; i >= 0; --i) {
            int wrapped_val = coord[i] % extents[i];
            if (wrapped_val < 0) {
                wrapped_val += extents[i];
            }
            index += static_cast<std::size_t>(wrapped_val) * multiplier;
            multiplier *= extents[i];
        }
        return index;
    }

    /**
     * @brief Maps a multidimensional coordinate to a 1D index (Flat). Returns std::nullopt if out of bounds.
     */
    constexpr std::optional<std::size_t> getIndexFlat(const Coordinate<Dim>& coord) const {
        std::size_t index = 0;
        std::size_t multiplier = 1;
        for (int i = Dim - 1; i >= 0; --i) {
            if (coord[i] < 0 || coord[i] >= extents[i]) {
                return std::nullopt; // Out of bounds
            }
            index += static_cast<std::size_t>(coord[i]) * multiplier;
            multiplier *= extents[i];
        }
        return index;
    }

    /**
     * @brief Dynamic boundary index lookup.
     */
    constexpr std::optional<std::size_t> getIndex(const Coordinate<Dim>& coord, BoundaryCondition bc) const {
        if (bc == BoundaryCondition::Toroidal) {
            return getIndexToroidal(coord);
        } else {
            return getIndexFlat(coord);
        }
    }
};

using Domain1D = Domain<1>;
using Domain2D = Domain<2>;
using Domain3D = Domain<3>;

} // namespace OpenCAL

#endif // OPENCAL_CPP_CORE_DOMAIN_HPP
