#pragma once

/// @file  core/math/tensor.hpp
/// @brief Rank-2 and rank-3 tensor types for LBM physics (host + device).
///
/// All methods are annotated OPENCAL_HOST_DEVICE so they compile for both
/// CPU and CUDA GPU kernels.  Host-only index assertions are skipped when
/// compiling device code (__CUDA_ARCH__ defined).

#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>

#include <array>
#include <cmath>

#ifndef __CUDA_ARCH__
#include <OpenCAL/core/assert_policy.hpp>
#define OPENCAL_TENSOR_ASSERT(idx, limit)                                                          \
    ASSERT_INDEX_IN(static_cast<std::size_t>(idx), static_cast<std::size_t>(limit))
#else
#define OPENCAL_TENSOR_ASSERT(idx, limit) ((void)0)
#endif

namespace opencal::core
{

    // =============================================================================
    // Tensor2<Dim, T>  —  rank-2 dyadic / matrix
    // =============================================================================

    template <int Dim, typename T = real_t> struct Tensor2
    {
        static constexpr int dimension = Dim;
        std::array<T, Dim * Dim> data{};

        OPENCAL_HOST_DEVICE T &operator()(int i, int j)
        {
            OPENCAL_TENSOR_ASSERT(i, Dim);
            OPENCAL_TENSOR_ASSERT(j, Dim);
            return data[i * Dim + j];
        }
        OPENCAL_HOST_DEVICE const T &operator()(int i, int j) const
        {
            OPENCAL_TENSOR_ASSERT(i, Dim);
            OPENCAL_TENSOR_ASSERT(j, Dim);
            return data[i * Dim + j];
        }

        OPENCAL_HOST_DEVICE Tensor2 &operator+=(const Tensor2 &o)
        {
            for (int k = 0; k < Dim * Dim; ++k)
                data[k] += o.data[k];
            return *this;
        }
        OPENCAL_HOST_DEVICE Tensor2 &operator-=(const Tensor2 &o)
        {
            for (int k = 0; k < Dim * Dim; ++k)
                data[k] -= o.data[k];
            return *this;
        }
        OPENCAL_HOST_DEVICE Tensor2 &operator*=(T s)
        {
            for (int k = 0; k < Dim * Dim; ++k)
                data[k] *= s;
            return *this;
        }

        OPENCAL_HOST_DEVICE Tensor2 operator+(const Tensor2 &o) const
        {
            Tensor2 r = *this;
            r += o;
            return r;
        }
        OPENCAL_HOST_DEVICE Tensor2 operator-(const Tensor2 &o) const
        {
            Tensor2 r = *this;
            r -= o;
            return r;
        }
        OPENCAL_HOST_DEVICE Tensor2 operator*(T s) const
        {
            Tensor2 r = *this;
            r *= s;
            return r;
        }
        friend OPENCAL_HOST_DEVICE Tensor2 operator*(T s, const Tensor2 &t)
        {
            return t * s;
        }

        OPENCAL_HOST_DEVICE T trace() const
        {
            T sum = 0;
            for (int i = 0; i < Dim; ++i)
                sum += (*this)(i, i);
            return sum;
        }

        OPENCAL_HOST_DEVICE T double_contract(const Tensor2 &o) const
        {
            T sum = 0;
            for (int k = 0; k < Dim * Dim; ++k)
                sum += data[k] * o.data[k];
            return sum;
        }

        OPENCAL_HOST_DEVICE Tensor2 sym() const
        {
            Tensor2 r;
            for (int i = 0; i < Dim; ++i)
                for (int j = 0; j < Dim; ++j)
                    r(i, j) = T(0.5) * ((*this)(i, j) + (*this)(j, i));
            return r;
        }

        OPENCAL_HOST_DEVICE Tensor2 dev() const
        {
            T invD = T(1) / T(Dim);
            T tr = trace();
            Tensor2 r = *this;
            for (int i = 0; i < Dim; ++i)
                r(i, i) -= invD * tr;
            return r;
        }

        OPENCAL_HOST_DEVICE T norm_sq() const
        {
            return double_contract(*this);
        }
        OPENCAL_HOST_DEVICE T norm() const
        {
            return std::sqrt(norm_sq());
        }

        OPENCAL_HOST_DEVICE Vector<T, Dim> contract1(const Vector<T, Dim> &v) const
        {
            Vector<T, Dim> w{};
            for (int i = 0; i < Dim; ++i)
                for (int j = 0; j < Dim; ++j)
                    w[i] += (*this)(i, j) * v[j];
            return w;
        }

        OPENCAL_HOST_DEVICE Tensor2 matmul(const Tensor2 &U) const
        {
            Tensor2 R;
            for (int i = 0; i < Dim; ++i)
                for (int j = 0; j < Dim; ++j)
                    for (int k = 0; k < Dim; ++k)
                        R(i, j) += (*this)(i, k) * U(k, j);
            return R;
        }

        OPENCAL_HOST_DEVICE void outer_add(const Vector<T, Dim> &a, const Vector<T, Dim> &b,
                                           T scale)
        {
            for (int i = 0; i < Dim; ++i)
                for (int j = 0; j < Dim; ++j)
                    (*this)(i, j) += scale * a[i] * b[j];
        }

        static OPENCAL_HOST_DEVICE Tensor2 outer(const Vector<T, Dim> &a, const Vector<T, Dim> &b)
        {
            Tensor2 r;
            for (int i = 0; i < Dim; ++i)
                for (int j = 0; j < Dim; ++j)
                    r(i, j) = a[i] * b[j];
            return r;
        }

        static OPENCAL_HOST_DEVICE Tensor2 identity()
        {
            Tensor2 r;
            for (int i = 0; i < Dim; ++i)
                r(i, i) = T(1);
            return r;
        }

        static OPENCAL_HOST_DEVICE Tensor2 zero()
        {
            return {};
        }
    };

    // =============================================================================
    // Tensor3<Dim, T>  —  rank-3 tensor (third-order moment)
    // =============================================================================

    template <int Dim, typename T = real_t> struct Tensor3
    {
        static constexpr int dimension = Dim;
        std::array<T, Dim * Dim * Dim> data{};

        OPENCAL_HOST_DEVICE T &operator()(int i, int j, int k)
        {
            OPENCAL_TENSOR_ASSERT(i, Dim);
            OPENCAL_TENSOR_ASSERT(j, Dim);
            OPENCAL_TENSOR_ASSERT(k, Dim);
            return data[(i * Dim + j) * Dim + k];
        }
        OPENCAL_HOST_DEVICE const T &operator()(int i, int j, int k) const
        {
            OPENCAL_TENSOR_ASSERT(i, Dim);
            OPENCAL_TENSOR_ASSERT(j, Dim);
            OPENCAL_TENSOR_ASSERT(k, Dim);
            return data[(i * Dim + j) * Dim + k];
        }

        OPENCAL_HOST_DEVICE Vector<T, Dim> contract2(const Tensor2<Dim, T> &M) const
        {
            Vector<T, Dim> v{};
            for (int i = 0; i < Dim; ++i)
                for (int j = 0; j < Dim; ++j)
                    for (int k = 0; k < Dim; ++k)
                        v[i] += (*this)(i, j, k) * M(j, k);
            return v;
        }

        OPENCAL_HOST_DEVICE T triple_contract(const Tensor3 &o) const
        {
            T sum = 0;
            for (int n = 0; n < Dim * Dim * Dim; ++n)
                sum += data[n] * o.data[n];
            return sum;
        }

        static OPENCAL_HOST_DEVICE Tensor3 outer_vec_mat2(const Vector<T, Dim> &a,
                                                          const Tensor2<Dim, T> &M)
        {
            Tensor3 r;
            for (int i = 0; i < Dim; ++i)
                for (int j = 0; j < Dim; ++j)
                    for (int k = 0; k < Dim; ++k)
                        r(i, j, k) = a[i] * M(j, k);
            return r;
        }

        static OPENCAL_HOST_DEVICE Tensor3 outer(const Vector<T, Dim> &a, const Vector<T, Dim> &b,
                                                 const Vector<T, Dim> &c)
        {
            Tensor3 r;
            for (int i = 0; i < Dim; ++i)
                for (int j = 0; j < Dim; ++j)
                    for (int k = 0; k < Dim; ++k)
                        r(i, j, k) = a[i] * b[j] * c[k];
            return r;
        }

        static OPENCAL_HOST_DEVICE Tensor3 zero()
        {
            return {};
        }
    };

#undef OPENCAL_TENSOR_ASSERT

} // namespace opencal::core
