#pragma once
// ============================================================================
//  storage_codec.hpp — compute ↔ storage precision seam
// ============================================================================
//
//  ValueCodec<StorageT> converts between the physical element type stored in
//  a field buffer and core::compute_t. Conversion lives at the accessor
//  boundary so kernels always evaluate in one precision.
//
//  - F64 / F32 : identity conversion, compiles to a plain cast.
//  - I16       : linear fixed-point mapping value = raw * scale + offset,
//                rounded away from zero and saturated on store.
//
//  All load/store functions are OPENCAL_HOST_DEVICE so the same seam works
//  from host and device kernels.

#include <OpenCAL/core/types.hpp>

#include <cstdint>
#include <limits>

namespace opencal::domain
{

    template <class StorageT> struct ValueCodec
    {
        using storage_t = StorageT;
        struct Params
        {
        };
        static constexpr bool quantized = false;

        OPENCAL_HOST_DEVICE static core::compute_t load(storage_t v, const Params &)
        {
            return static_cast<core::compute_t>(v);
        }

        OPENCAL_HOST_DEVICE static storage_t store(core::compute_t v, const Params &)
        {
            return static_cast<storage_t>(v);
        }
    };

    template <> struct ValueCodec<std::int16_t>
    {
        using storage_t = std::int16_t;

        struct Params
        {
            float scale = 1.0f;
            float offset = 0.0f;
            float inv_scale = 1.0f;
        };

        static constexpr bool quantized = true;

        OPENCAL_HOST_DEVICE static Params make_params(float scale, float offset)
        {
            Params p;
            p.scale = scale;
            p.offset = offset;
            p.inv_scale = (scale != 0.0f) ? (1.0f / scale) : 0.0f;
            return p;
        }

        OPENCAL_HOST_DEVICE static core::compute_t load(storage_t v, const Params &p)
        {
            return static_cast<core::compute_t>(v) * static_cast<core::compute_t>(p.scale) +
                   static_cast<core::compute_t>(p.offset);
        }

        OPENCAL_HOST_DEVICE static storage_t store(core::compute_t v, const Params &p)
        {
            const double raw = (static_cast<double>(v) - static_cast<double>(p.offset)) *
                               static_cast<double>(p.inv_scale);
            // Round half away from zero, then saturate to the int16 range.
            const double rounded = (raw >= 0.0) ? (raw + 0.5) : (raw - 0.5);
            double q = static_cast<double>(static_cast<long long>(rounded));
            if (q > 32767.0)
                q = 32767.0;
            if (q < -32768.0)
                q = -32768.0;
            return static_cast<storage_t>(q);
        }
    };

    template <class StorageT> using codec_params_t = typename ValueCodec<StorageT>::Params;

} // namespace opencal::domain
