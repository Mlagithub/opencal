#ifndef OPENCAL_CPP_CORE_CONTINUOUS_VECTOR_HPP
#define OPENCAL_CPP_CORE_CONTINUOUS_VECTOR_HPP

#include <array>
#include <cstddef>
#include <cmath>
#include <type_traits>

namespace OpenCAL::Continuous {

/**
 * @brief Represents a generic N-dimensional continuous vector.
 * 
 * @tparam T The numeric type (e.g. float, double).
 * @tparam Dim The number of dimensions.
 */
template <typename T, std::size_t Dim>
struct Vector {
    static_assert(std::is_floating_point_v<T>, "Vector type T must be floating point.");
    
    std::array<T, Dim> vals;

    constexpr Vector() : vals{} {}
    
    template <typename... Args, typename = std::enable_if_t<sizeof...(Args) == Dim>>
    constexpr Vector(Args... args) : vals{static_cast<T>(args)...} {}

    constexpr Vector(const std::array<T, Dim>& v) : vals(v) {}

    // Element access
    constexpr T& operator[](std::size_t index) { return vals[index]; }
    constexpr const T& operator[](std::size_t index) const { return vals[index]; }

    // Math operations
    constexpr Vector operator+(const Vector& other) const {
        Vector result;
        for (std::size_t i = 0; i < Dim; ++i) result[i] = vals[i] + other[i];
        return result;
    }

    constexpr Vector operator-(const Vector& other) const {
        Vector result;
        for (std::size_t i = 0; i < Dim; ++i) result[i] = vals[i] - other[i];
        return result;
    }

    constexpr Vector operator*(T scalar) const {
        Vector result;
        for (std::size_t i = 0; i < Dim; ++i) result[i] = vals[i] * scalar;
        return result;
    }

    constexpr Vector operator/(T scalar) const {
        Vector result;
        for (std::size_t i = 0; i < Dim; ++i) result[i] = vals[i] / scalar;
        return result;
    }

    constexpr Vector& operator+=(const Vector& other) {
        for (std::size_t i = 0; i < Dim; ++i) vals[i] += other[i];
        return *this;
    }

    constexpr Vector& operator-=(const Vector& other) {
        for (std::size_t i = 0; i < Dim; ++i) vals[i] -= other[i];
        return *this;
    }

    constexpr Vector& operator*=(T scalar) {
        for (std::size_t i = 0; i < Dim; ++i) vals[i] *= scalar;
        return *this;
    }

    constexpr T dot(const Vector& other) const {
        T sum = 0;
        for (std::size_t i = 0; i < Dim; ++i) sum += vals[i] * other[i];
        return sum;
    }

    constexpr T lengthSq() const {
        return dot(*this);
    }

    inline T length() const {
        return std::sqrt(lengthSq());
    }

    inline Vector normalized() const {
        T len = length();
        if (len > 0) return (*this) / len;
        return *this;
    }
};

using Vector2f = Vector<float, 2>;
using Vector3f = Vector<float, 3>;
using Vector2d = Vector<double, 2>;
using Vector3d = Vector<double, 3>;

} // namespace OpenCAL::Continuous

#endif // OPENCAL_CPP_CORE_CONTINUOUS_VECTOR_HPP
