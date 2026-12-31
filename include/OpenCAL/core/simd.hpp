#pragma once

// Runtime SIMD instruction-set detection for CPU wide-kernel dispatch.
//
// Checking CPUID at runtime avoids forcing AVX2 instructions onto callers that
// link against OpenCAL++ or run on CPUs without OS-enabled YMM state.

#include <cstdint>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#endif

namespace opencal::core
{

    enum class SimdIsa : std::uint8_t
    {
        Scalar,
        Avx2,
    };

    namespace detail
    {
        inline bool detect_avx2() noexcept
        {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
            int info[4]{};
            __cpuid(info, 0);
            const int max_leaf = info[0];
            if (max_leaf < 7)
            {
                return false;
            }
            __cpuid(info, 1);
            const bool has_osxsave = (info[2] & (1 << 27)) != 0;
            const bool has_avx = (info[2] & (1 << 28)) != 0;
            if (!has_osxsave || !has_avx)
            {
                return false;
            }
            const unsigned long long xcr0 = _xgetbv(0);
            if ((xcr0 & 0x6ULL) != 0x6ULL)
            {
                return false;
            }
            __cpuidex(info, 7, 0);
            return (info[1] & (1 << 5)) != 0;
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
            return __builtin_cpu_supports("avx2") != 0;
#else
            return false;
#endif
        }
    } // namespace detail

    /// True when the running CPU and OS support AVX2 register state.
    inline bool has_avx2() noexcept
    {
        static const bool cached = detail::detect_avx2();
        return cached;
    }

    /// Highest SIMD ISA supported at runtime by the current CPU and OS.
    inline SimdIsa active_simd_isa() noexcept
    {
        return has_avx2() ? SimdIsa::Avx2 : SimdIsa::Scalar;
    }

} // namespace opencal::core
