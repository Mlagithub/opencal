#pragma once

#include <OpenCAL/core/types.hpp>
#include <array>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <iostream>
#include <iomanip>
#include <OpenCAL/core/assert_policy.hpp>

namespace opencal::core {

/**
 * @brief Professional fixed-size D-dimensional numerical vector.
 * 
 * Inspired by deal.II's Vector and libMesh's NumericVector, adapted for small 
 * fixed-dimensional geometry vectors.
 * 
 * @tparam T Coordinate scalar type.
 * @tparam D Dimensionality (size) of the vector.
 */
template <typename T, int D>
struct Vector {
    static constexpr int dimension = D;
    std::array<T, D> data{};

    // ==========================================
    // Constructors
    // ==========================================

    /**
     * @brief Default constructor, initializes elements to zero (similar to deal.II / libMesh NumericVector).
     */
    constexpr Vector() noexcept {
        for (int i = 0; i < D; ++i) data[i] = static_cast<T>(0);
    }

    /**
     * @brief Construct from initializer list.
     */
    constexpr Vector(std::initializer_list<T> list) noexcept {
        int idx = 0;
        for (auto val : list) {
            if (idx >= D) break;
            data[idx++] = val;
        }
    }

    // ==========================================
    // Size & Bounds Checking
    // ==========================================

    constexpr int size() const noexcept { return D; }
    constexpr bool empty() const noexcept { return D == 0; }

    // ==========================================
    // Element Access
    // ==========================================

    T& operator[](int i) {
        ASSERT_INDEX_IN(static_cast<std::size_t>(i), static_cast<std::size_t>(D));
        return data[i];
    }
    const T& operator[](int i) const {
        ASSERT_INDEX_IN(static_cast<std::size_t>(i), static_cast<std::size_t>(D));
        return data[i];
    }

    /**
     * @brief Access element (deal.II style using parentheses).
     */
    T& operator()(int i) {
        ASSERT_INDEX_IN(static_cast<std::size_t>(i), static_cast<std::size_t>(D));
        return data[i];
    }

    const T& operator()(int i) const {
        ASSERT_INDEX_IN(static_cast<std::size_t>(i), static_cast<std::size_t>(D));
        return data[i];
    }

    T* data_ptr() noexcept { return data.data(); }
    const T* data_ptr() const noexcept { return data.data(); }

    // ==========================================
    // Iterator Interface
    // ==========================================

    auto begin() noexcept { return data.begin(); }
    auto end() noexcept { return data.end(); }
    auto begin() const noexcept { return data.begin(); }
    auto end() const noexcept { return data.end(); }

    // ==========================================
    // NumericVector & deal.II Algebra Interface
    // ==========================================

    /**
     * @brief Set all elements to zero (similar to libMesh NumericVector::zero).
     */
    constexpr void zero() noexcept {
        for (int i = 0; i < D; ++i) data[i] = static_cast<T>(0);
    }

    /**
     * @brief Multiply all elements by a scalar factor (similar to libMesh/deal.II scale).
     */
    void scale(const T factor) noexcept {
        for (int i = 0; i < D; ++i) {
            data[i] *= factor;
        }
    }

    /**
     * @brief Add a scalar to all elements.
     */
    void add(const T factor) noexcept {
        for (int i = 0; i < D; ++i) {
            data[i] += factor;
        }
    }

    /**
     * @brief Add another vector to this one.
     */
    void add(const Vector& other) noexcept {
        for (int i = 0; i < D; ++i) {
            data[i] += other.data[i];
        }
    }

    /**
     * @brief Add scaled vector: v += a * other (deal.II style).
     */
    void add(const T a, const Vector& other) noexcept {
        for (int i = 0; i < D; ++i) {
            data[i] += a * other.data[i];
        }
    }

    /**
     * @brief Scale and add: v = s * v + other (deal.II style).
     */
    void sadd(const T s, const Vector& other) noexcept {
        for (int i = 0; i < D; ++i) {
            data[i] = s * data[i] + other.data[i];
        }
    }

    /**
     * @brief Scale and add: v = s * v + a * other (deal.II style).
     */
    void sadd(const T s, const T a, const Vector& other) noexcept {
        for (int i = 0; i < D; ++i) {
            data[i] = s * data[i] + a * other.data[i];
        }
    }

    /**
     * @brief Equate to scaled vector: v = s * other (deal.II style).
     */
    void equ(const T s, const Vector& other) noexcept {
        for (int i = 0; i < D; ++i) {
            data[i] = s * other.data[i];
        }
    }

    // ==========================================
    // Vector Reductions & Norms
    // ==========================================

    /**
     * @brief Dot product of two vectors (similar to libMesh NumericVector::dot).
     */
    T dot(const Vector& other) const noexcept {
        T sum = static_cast<T>(0);
        for (int i = 0; i < D; ++i) {
            sum += data[i] * other.data[i];
        }
        return sum;
    }

    /**
     * @brief Computes the L1 norm (sum of absolute values).
     */
    T l1_norm() const noexcept {
        T sum = static_cast<T>(0);
        for (int i = 0; i < D; ++i) {
            sum += std::abs(data[i]);
        }
        return sum;
    }

    /**
     * @brief Computes the L2 (Euclidean) norm.
     */
    T l2_norm() const noexcept {
        return std::sqrt(norm_sq());
    }

    /**
     * @brief Alias for l2_norm.
     */
    T norm() const noexcept {
        return l2_norm();
    }

    /**
     * @brief Square of the L2 norm.
     */
    T norm_sq() const noexcept {
        return dot(*this);
    }

    /**
     * @brief Computes the L_infinity norm (max absolute value).
     */
    T linfty_norm() const noexcept {
        T max_val = static_cast<T>(0);
        for (int i = 0; i < D; ++i) {
            max_val = std::max(max_val, std::abs(data[i]));
        }
        return max_val;
    }

    /**
     * @brief Cross product (3D only).  Static assertion fails for non-3D vectors.
     */
    Vector cross(const Vector& other) const noexcept {
        static_assert(D == 3, "cross() is only defined for 3D vectors");
        return {
            data[1] * other.data[2] - data[2] * other.data[1],
            data[2] * other.data[0] - data[0] * other.data[2],
            data[0] * other.data[1] - data[1] * other.data[0]
        };
    }

    /**
     * @brief Return a unit vector in the same direction.
     *
     * Precondition: norm() > 0.  Behavior is undefined for zero vectors.
     */
    Vector normalize() const {
        T n = norm();
        ASSERT_ENSURE(n > static_cast<T>(0), InvalidArgument, "n", "Cannot normalize a zero vector");
        Vector res;
        for (int i = 0; i < D; ++i) {
            res.data[i] = data[i] / n;
        }
        return res;
    }

    /**
     * @brief Sum of elements (similar to libMesh NumericVector::sum).
     */
    T sum() const noexcept {
        T val = static_cast<T>(0);
        for (int i = 0; i < D; ++i) {
            val += data[i];
        }
        return val;
    }

    /**
     * @brief Mean value of elements (similar to deal.II mean_value).
     */
    T mean_value() const noexcept {
        if constexpr (D == 0) return static_cast<T>(0);
        return sum() / static_cast<T>(D);
    }

    T min() const noexcept {
        if constexpr (D == 0) return static_cast<T>(0);
        T val = data[0];
        for (int i = 1; i < D; ++i) {
            val = std::min(val, data[i]);
        }
        return val;
    }

    T max() const noexcept {
        if constexpr (D == 0) return static_cast<T>(0);
        T val = data[0];
        for (int i = 1; i < D; ++i) {
            val = std::max(val, data[i]);
        }
        return val;
    }

    // ==========================================
    // Operator Overloads
    // ==========================================

    Vector& operator+=(const Vector& other) noexcept {
        add(other);
        return *this;
    }

    Vector& operator-=(const Vector& other) noexcept {
        for (int i = 0; i < D; ++i) {
            data[i] -= other.data[i];
        }
        return *this;
    }

    Vector& operator*=(const T factor) noexcept {
        scale(factor);
        return *this;
    }

    Vector& operator/=(const T factor) {
        ASSERT_ENSURE(factor != static_cast<T>(0), InvalidArgument, "factor", "Division by zero");
        scale(static_cast<T>(1) / factor);
        return *this;
    }

    Vector operator+(const Vector& other) const noexcept {
        Vector res = *this;
        res += other;
        return res;
    }

    Vector operator-(const Vector& other) const noexcept {
        Vector res = *this;
        res -= other;
        return res;
    }

    Vector operator*(const T factor) const noexcept {
        Vector res = *this;
        res *= factor;
        return res;
    }

    friend Vector operator*(const T factor, const Vector& v) noexcept {
        return v * factor;
    }

    Vector operator/(const T factor) const {
        Vector res = *this;
        res /= factor;
        return res;
    }

    // ==========================================
    // Print and Output Interfaces
    // ==========================================

    /**
     * @brief Prints the vector elements in a formatted fashion (deal.II style).
     */
    void print(std::ostream& out, const unsigned int precision = 6) const {
        std::streamsize original_precision = out.precision();
        out << std::setprecision(precision);
        for (int i = 0; i < D; ++i) {
            out << data[i] << (i < D - 1 ? " " : "");
        }
        out << std::setprecision(original_precision);
    }

    friend std::ostream& operator<<(std::ostream& out, const Vector& v) {
        v.print(out);
        return out;
    }
};

} // namespace opencal::core
