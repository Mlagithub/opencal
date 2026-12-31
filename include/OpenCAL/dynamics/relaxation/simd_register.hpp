#pragma once

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace opencal::dynamics::relaxation
{

#if defined(__AVX2__)
    /// One AVX2 register holding `width` cells that are consecutive along x.
    ///
    /// Only unit-stride loads, stores and elementwise arithmetic are exposed,
    /// avoiding FMA contraction so vector lanes match scalar IEEE-754 rounding
    /// bit-for-bit.
    template <class T> struct SimdRegister;

    template <> struct SimdRegister<double>
    {
        using type = __m256d;
        static constexpr int width = 4;

        static type load(const double *pointer)
        {
            return _mm256_loadu_pd(pointer);
        }
        static void store(double *pointer, type value)
        {
            _mm256_storeu_pd(pointer, value);
        }
        static type zero()
        {
            return _mm256_setzero_pd();
        }
        static type set1(double value)
        {
            return _mm256_set1_pd(value);
        }
        static type add(type left, type right)
        {
            return _mm256_add_pd(left, right);
        }
        static type sub(type left, type right)
        {
            return _mm256_sub_pd(left, right);
        }
        static type mul(type left, type right)
        {
            return _mm256_mul_pd(left, right);
        }
        static type div(type left, type right)
        {
            return _mm256_div_pd(left, right);
        }
        static bool any_le_zero(type value)
        {
            return _mm256_movemask_pd(_mm256_cmp_pd(value, zero(), _CMP_LE_OQ)) != 0;
        }
        static bool any_nan(type value)
        {
            return _mm256_movemask_pd(_mm256_cmp_pd(value, value, _CMP_UNORD_Q)) != 0;
        }
        static bool any_ge(type left, type right)
        {
            return _mm256_movemask_pd(_mm256_cmp_pd(left, right, _CMP_GE_OQ)) != 0;
        }

        template <int S> static void axpy(type &acc, const type &value)
        {
            if constexpr (S == 1)
                acc = _mm256_add_pd(acc, value);
            else if constexpr (S == -1)
                acc = _mm256_sub_pd(acc, value);
        }
    };

    template <> struct SimdRegister<float>
    {
        using type = __m256;
        static constexpr int width = 8;

        static type load(const float *pointer)
        {
            return _mm256_loadu_ps(pointer);
        }
        static void store(float *pointer, type value)
        {
            _mm256_storeu_ps(pointer, value);
        }
        static type zero()
        {
            return _mm256_setzero_ps();
        }
        static type set1(float value)
        {
            return _mm256_set1_ps(value);
        }
        static type add(type left, type right)
        {
            return _mm256_add_ps(left, right);
        }
        static type sub(type left, type right)
        {
            return _mm256_sub_ps(left, right);
        }
        static type mul(type left, type right)
        {
            return _mm256_mul_ps(left, right);
        }
        static type div(type left, type right)
        {
            return _mm256_div_ps(left, right);
        }
        static bool any_le_zero(type value)
        {
            return _mm256_movemask_ps(_mm256_cmp_ps(value, zero(), _CMP_LE_OQ)) != 0;
        }
        static bool any_nan(type value)
        {
            return _mm256_movemask_ps(_mm256_cmp_ps(value, value, _CMP_UNORD_Q)) != 0;
        }
        static bool any_ge(type left, type right)
        {
            return _mm256_movemask_ps(_mm256_cmp_ps(left, right, _CMP_GE_OQ)) != 0;
        }

        template <int S> static void axpy(type &acc, const type &value)
        {
            if constexpr (S == 1)
                acc = _mm256_add_ps(acc, value);
            else if constexpr (S == -1)
                acc = _mm256_sub_ps(acc, value);
        }
    };

    /// A register wrapped with scalar arithmetic so formulas written once serve
    /// both single-cell and wide contiguous-x execution.
    template <class T> struct Lane
    {
        using reg = SimdRegister<T>;
        using type = typename reg::type;
        static constexpr int width = reg::width;

        type v;

        Lane() : v(reg::zero())
        {
        }
        Lane(T scalar) : v(reg::set1(scalar))
        {
        }
        Lane(type value) : v(value)
        {
        }

        static Lane load(const T *pointer)
        {
            return Lane(reg::load(pointer));
        }
        static void store(T *pointer, const Lane &lane)
        {
            reg::store(pointer, lane.v);
        }

        Lane &operator+=(const Lane &other)
        {
            v = reg::add(v, other.v);
            return *this;
        }
        Lane &operator-=(const Lane &other)
        {
            v = reg::sub(v, other.v);
            return *this;
        }

        friend Lane operator+(Lane left, const Lane &right)
        {
            return Lane(reg::add(left.v, right.v));
        }
        friend Lane operator-(Lane left, const Lane &right)
        {
            return Lane(reg::sub(left.v, right.v));
        }
        friend Lane operator*(Lane left, const Lane &right)
        {
            return Lane(reg::mul(left.v, right.v));
        }
        friend Lane operator/(Lane left, const Lane &right)
        {
            return Lane(reg::div(left.v, right.v));
        }

        friend Lane operator+(Lane left, T right)
        {
            return Lane(reg::add(left.v, reg::set1(right)));
        }
        friend Lane operator-(Lane left, T right)
        {
            return Lane(reg::sub(left.v, reg::set1(right)));
        }
        friend Lane operator*(Lane left, T right)
        {
            return Lane(reg::mul(left.v, reg::set1(right)));
        }
        friend Lane operator/(Lane left, T right)
        {
            return Lane(reg::div(left.v, reg::set1(right)));
        }

        friend Lane operator+(T left, Lane right)
        {
            return Lane(reg::add(reg::set1(left), right.v));
        }
        friend Lane operator-(T left, Lane right)
        {
            return Lane(reg::sub(reg::set1(left), right.v));
        }
        friend Lane operator*(T left, Lane right)
        {
            return Lane(reg::mul(reg::set1(left), right.v));
        }
        friend Lane operator/(T left, Lane right)
        {
            return Lane(reg::div(reg::set1(left), right.v));
        }
    };
#endif

} // namespace opencal::dynamics::relaxation
