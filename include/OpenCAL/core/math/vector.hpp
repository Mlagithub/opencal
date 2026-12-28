#pragma once

#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/types.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <vector>

namespace opencal::core
{

    template <typename T, int D> struct Vector
    {
        static constexpr int dimension = D;
        std::array<T, D> data{};

        constexpr Vector() noexcept
        {
            for (int i = 0; i < D; ++i)
                data[i] = static_cast<T>(0);
        }

        constexpr Vector(std::initializer_list<T> list) noexcept
        {
            int idx = 0;
            for (auto val : list)
            {
                if (idx >= D)
                    break;
                data[idx++] = val;
            }
        }

        /// Convert a schema numeric array into a fixed-size vector.  Entries past
        /// the array length keep `fallback`, and extra entries are ignored.
        static Vector from_config(const std::vector<double> &values, Vector fallback = {})
        {
            Vector result = fallback;
            const int count =
                static_cast<int>((std::min)(static_cast<std::size_t>(D), values.size()));
            for (int i = 0; i < count; ++i)
                result.data[i] = static_cast<T>(values[i]);
            return result;
        }

        constexpr int size() const noexcept
        {
            return D;
        }
        constexpr bool empty() const noexcept
        {
            return D == 0;
        }

        OPENCAL_HOST_DEVICE T &operator[](int i)
        {
#ifndef __CUDA_ARCH__
            ASSERT_INDEX_IN(static_cast<std::size_t>(i), static_cast<std::size_t>(D));
#endif
            return data[i];
        }
        OPENCAL_HOST_DEVICE const T &operator[](int i) const
        {
#ifndef __CUDA_ARCH__
            ASSERT_INDEX_IN(static_cast<std::size_t>(i), static_cast<std::size_t>(D));
#endif
            return data[i];
        }

        OPENCAL_HOST_DEVICE T &operator()(int i)
        {
#ifndef __CUDA_ARCH__
            ASSERT_INDEX_IN(static_cast<std::size_t>(i), static_cast<std::size_t>(D));
#endif
            return data[i];
        }
        OPENCAL_HOST_DEVICE const T &operator()(int i) const
        {
#ifndef __CUDA_ARCH__
            ASSERT_INDEX_IN(static_cast<std::size_t>(i), static_cast<std::size_t>(D));
#endif
            return data[i];
        }

        T *data_ptr() noexcept
        {
            return data.data();
        }
        const T *data_ptr() const noexcept
        {
            return data.data();
        }

        auto begin() noexcept
        {
            return data.begin();
        }
        auto end() noexcept
        {
            return data.end();
        }
        auto begin() const noexcept
        {
            return data.begin();
        }
        auto end() const noexcept
        {
            return data.end();
        }

        OPENCAL_HOST_DEVICE constexpr void zero() noexcept
        {
            for (int i = 0; i < D; ++i)
                data[i] = static_cast<T>(0);
        }

        OPENCAL_HOST_DEVICE void scale(const T factor) noexcept
        {
            for (int i = 0; i < D; ++i)
                data[i] *= factor;
        }

        OPENCAL_HOST_DEVICE void add(const T factor) noexcept
        {
            for (int i = 0; i < D; ++i)
                data[i] += factor;
        }

        OPENCAL_HOST_DEVICE void add(const Vector &other) noexcept
        {
            for (int i = 0; i < D; ++i)
                data[i] += other.data[i];
        }

        OPENCAL_HOST_DEVICE void add(const T a, const Vector &other) noexcept
        {
            for (int i = 0; i < D; ++i)
                data[i] += a * other.data[i];
        }

        OPENCAL_HOST_DEVICE void sadd(const T s, const Vector &other) noexcept
        {
            for (int i = 0; i < D; ++i)
                data[i] = s * data[i] + other.data[i];
        }

        OPENCAL_HOST_DEVICE void sadd(const T s, const T a, const Vector &other) noexcept
        {
            for (int i = 0; i < D; ++i)
                data[i] = s * data[i] + a * other.data[i];
        }

        OPENCAL_HOST_DEVICE void equ(const T s, const Vector &other) noexcept
        {
            for (int i = 0; i < D; ++i)
                data[i] = s * other.data[i];
        }

        OPENCAL_HOST_DEVICE T dot(const Vector &other) const noexcept
        {
            T sum = static_cast<T>(0);
            for (int i = 0; i < D; ++i)
                sum += data[i] * other.data[i];
            return sum;
        }

        OPENCAL_HOST_DEVICE T l1_norm() const noexcept
        {
            T sum = static_cast<T>(0);
            for (int i = 0; i < D; ++i)
                sum += std::abs(data[i]);
            return sum;
        }

        OPENCAL_HOST_DEVICE T l2_norm() const noexcept
        {
            return std::sqrt(norm_sq());
        }
        OPENCAL_HOST_DEVICE T norm() const noexcept
        {
            return l2_norm();
        }
        OPENCAL_HOST_DEVICE T norm_sq() const noexcept
        {
            return dot(*this);
        }

        OPENCAL_HOST_DEVICE T linfty_norm() const noexcept
        {
            T max_val = static_cast<T>(0);
            for (int i = 0; i < D; ++i)
                max_val = std::max(max_val, std::abs(data[i]));
            return max_val;
        }

        OPENCAL_HOST_DEVICE Vector cross(const Vector &other) const noexcept
        {
            static_assert(D == 3, "cross() is only defined for 3D vectors");
            return {data[1] * other.data[2] - data[2] * other.data[1],
                    data[2] * other.data[0] - data[0] * other.data[2],
                    data[0] * other.data[1] - data[1] * other.data[0]};
        }

        T normalize() const
        {
            T n = norm();
            ASSERT_ENSURE(n > static_cast<T>(0), InvalidArgument, "n",
                          "Cannot normalize a zero vector");
            Vector res;
            for (int i = 0; i < D; ++i)
                res.data[i] = data[i] / n;
            return res;
        }

        OPENCAL_HOST_DEVICE T sum() const noexcept
        {
            T val = static_cast<T>(0);
            for (int i = 0; i < D; ++i)
                val += data[i];
            return val;
        }

        OPENCAL_HOST_DEVICE T mean_value() const noexcept
        {
            if constexpr (D == 0)
                return static_cast<T>(0);
            return sum() / static_cast<T>(D);
        }

        OPENCAL_HOST_DEVICE T min() const noexcept
        {
            if constexpr (D == 0)
                return static_cast<T>(0);
            T val = data[0];
            for (int i = 1; i < D; ++i)
                val = std::min(val, data[i]);
            return val;
        }

        OPENCAL_HOST_DEVICE T max() const noexcept
        {
            if constexpr (D == 0)
                return static_cast<T>(0);
            T val = data[0];
            for (int i = 1; i < D; ++i)
                val = std::max(val, data[i]);
            return val;
        }

        OPENCAL_HOST_DEVICE Vector &operator+=(const Vector &other) noexcept
        {
            add(other);
            return *this;
        }
        OPENCAL_HOST_DEVICE Vector &operator-=(const Vector &other) noexcept
        {
            for (int i = 0; i < D; ++i)
                data[i] -= other.data[i];
            return *this;
        }
        OPENCAL_HOST_DEVICE Vector &operator*=(const T factor) noexcept
        {
            scale(factor);
            return *this;
        }
        Vector &operator/=(const T factor)
        {
            ASSERT_ENSURE(factor != static_cast<T>(0), InvalidArgument, "factor",
                          "Division by zero");
            scale(static_cast<T>(1) / factor);
            return *this;
        }

        OPENCAL_HOST_DEVICE Vector operator+(const Vector &other) const noexcept
        {
            Vector res = *this;
            res += other;
            return res;
        }
        OPENCAL_HOST_DEVICE Vector operator-(const Vector &other) const noexcept
        {
            Vector res = *this;
            res -= other;
            return res;
        }
        OPENCAL_HOST_DEVICE Vector operator*(const T factor) const noexcept
        {
            Vector res = *this;
            res *= factor;
            return res;
        }
        friend OPENCAL_HOST_DEVICE Vector operator*(const T factor, const Vector &v) noexcept
        {
            return v * factor;
        }
        Vector operator/(const T factor) const
        {
            Vector res = *this;
            res /= factor;
            return res;
        }

        void print(std::ostream &out, const unsigned int precision = 6) const
        {
            std::streamsize orig = out.precision();
            out << std::setprecision(precision);
            for (int i = 0; i < D; ++i)
                out << data[i] << (i < D - 1 ? " " : "");
            out << std::setprecision(orig);
        }

        friend std::ostream &operator<<(std::ostream &out, const Vector &v)
        {
            v.print(out);
            return out;
        }
    };

} // namespace opencal::core
