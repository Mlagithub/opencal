#ifndef OPENCAL_CPP_CORE_COORDINATE_HPP
#define OPENCAL_CPP_CORE_COORDINATE_HPP

#include <array>
#include <cstddef>
#include <algorithm>

namespace OpenCAL::Discrete {

/**
 * @brief Represents a generic N-dimensional coordinate.
 * 
 * @tparam Dim The number of dimensions.
 */
template <std::size_t Dim>
struct Coordinate {
    std::array<int, Dim> pos;

    // Constructors
    constexpr Coordinate() : pos{} {}
    
    template <typename... Args, typename = std::enable_if_t<sizeof...(Args) == Dim>>
    constexpr Coordinate(Args... args) : pos{static_cast<int>(args)...} {}

    constexpr Coordinate(const std::array<int, Dim>& p) : pos(p) {}

    // Element access
    constexpr int& operator[](std::size_t index) { return pos[index]; }
    constexpr const int& operator[](std::size_t index) const { return pos[index]; }

    // Equality operators
    constexpr bool operator==(const Coordinate& other) const {
        return pos == other.pos;
    }

    constexpr bool operator!=(const Coordinate& other) const {
        return pos != other.pos;
    }

    // Vector operations
    constexpr Coordinate operator+(const Coordinate& other) const {
        Coordinate result;
        for (std::size_t i = 0; i < Dim; ++i) {
            result[i] = pos[i] + other[i];
        }
        return result;
    }

    constexpr Coordinate operator-(const Coordinate& other) const {
        Coordinate result;
        for (std::size_t i = 0; i < Dim; ++i) {
            result[i] = pos[i] - other[i];
        }
        return result;
    }

    constexpr Coordinate& operator+=(const Coordinate& other) {
        for (std::size_t i = 0; i < Dim; ++i) {
            pos[i] += other[i];
        }
        return *this;
    }

    constexpr Coordinate& operator-=(const Coordinate& other) {
        for (std::size_t i = 0; i < Dim; ++i) {
            pos[i] -= other[i];
        }
        return *this;
    }
};

// Common type aliases
using Coordinate1D = Coordinate<1>;
using Coordinate2D = Coordinate<2>;
using Coordinate3D = Coordinate<3>;

} // namespace OpenCAL::Discrete

#endif // OPENCAL_CPP_CORE_COORDINATE_HPP
