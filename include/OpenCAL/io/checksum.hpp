#pragma once

#include <OpenCAL/core/types.hpp>

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace opencal::io
{

    constexpr std::uint64_t kFnvOffset = 1469598103934665603ULL;
    constexpr std::uint64_t kFnvPrime = 1099511628211ULL;
    /// CRC-64/XZ uses the reflected form of the ECMA-182 polynomial.
    constexpr std::uint64_t kCrc64Polynomial = 0xC96C5795D7870F42ULL;

    /// Byte-wise FNV-1a update, used by the earliest checkpoint containers.
    inline void fnv1a_update(std::uint64_t &hash, const void *data, std::size_t size)
    {
        const auto *bytes = static_cast<const std::uint8_t *>(data);
        for (std::size_t i = 0; i < size; ++i)
        {
            hash ^= bytes[i];
            hash *= kFnvPrime;
        }
    }

    struct Crc64Tables
    {
        std::uint64_t entries[8][256]{};

        constexpr Crc64Tables()
        {
            for (std::uint32_t i = 0; i < 256; ++i)
            {
                std::uint64_t crc = i;
                for (int bit = 0; bit < 8; ++bit)
                    crc = (crc >> 1) ^ ((crc & 1ULL) ? kCrc64Polynomial : 0ULL);
                entries[0][i] = crc;
            }
            for (std::uint32_t i = 0; i < 256; ++i)
            {
                std::uint64_t crc = entries[0][i];
                for (int k = 1; k < 8; ++k)
                {
                    crc = entries[0][crc & 0xFF] ^ (crc >> 8);
                    entries[k][i] = crc;
                }
            }
        }
    };

    inline constexpr Crc64Tables kCrc64Tables{};

    /// Eight-byte folding CRC-64/XZ.  The independent tables keep successive
    /// lookups parallel; on big-endian hosts the byte-at-a-time path is used.
    inline void crc64_update(std::uint64_t &crc, const void *data, std::size_t size)
    {
        const auto *bytes = static_cast<const std::uint8_t *>(data);
        const auto &table = kCrc64Tables.entries;
        if constexpr (std::endian::native == std::endian::little)
        {
            while (size >= sizeof(std::uint64_t))
            {
                std::uint64_t word = 0;
                std::memcpy(&word, bytes, sizeof(word));
                word ^= crc;
                crc = table[7][word & 0xFF] ^ table[6][(word >> 8) & 0xFF] ^
                      table[5][(word >> 16) & 0xFF] ^ table[4][(word >> 24) & 0xFF] ^
                      table[3][(word >> 32) & 0xFF] ^ table[2][(word >> 40) & 0xFF] ^
                      table[1][(word >> 48) & 0xFF] ^ table[0][(word >> 56) & 0xFF];
                bytes += sizeof(std::uint64_t);
                size -= sizeof(std::uint64_t);
            }
        }
        while (size != 0)
        {
            crc = table[0][(crc ^ *bytes) & 0xFF] ^ (crc >> 8);
            ++bytes;
            --size;
        }
    }

    enum class ChecksumAlgorithm
    {
        Fnv1a,
        Crc64
    };

    class Checksum
    {
      public:
        explicit Checksum(ChecksumAlgorithm algorithm = ChecksumAlgorithm::Crc64)
            : algorithm_(algorithm)
        {
        }

        void reset(ChecksumAlgorithm algorithm)
        {
            algorithm_ = algorithm;
            fnv_ = kFnvOffset;
            crc_ = ~std::uint64_t{0};
        }

        void update(const void *data, std::size_t size)
        {
            if (algorithm_ == ChecksumAlgorithm::Crc64)
                crc64_update(crc_, data, size);
            else
                fnv1a_update(fnv_, data, size);
        }

        std::uint64_t value() const
        {
            return algorithm_ == ChecksumAlgorithm::Crc64 ? (crc_ ^ ~std::uint64_t{0}) : fnv_;
        }

      private:
        ChecksumAlgorithm algorithm_;
        std::uint64_t fnv_ = kFnvOffset;
        std::uint64_t crc_ = ~std::uint64_t{0};
    };

} // namespace opencal::io
