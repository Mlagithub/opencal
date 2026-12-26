#pragma once
// 块身份强类型；与扁平存储下标 core::Index 及三维坐标区分。

#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/types.hpp>

#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <type_traits>

namespace opencal::domain
{
    class BlockId
    {
      public:
        constexpr BlockId() noexcept = default;
        explicit constexpr BlockId(std::uint32_t value) noexcept : value_(value)
        {
        }

        /// 由 core::Index 块号显式构造，超出协议可表示范围时立即失败。
        static inline BlockId from_index(core::Index index)
        {
            ASSERT_ENSURE(
                index <= static_cast<core::Index>(std::numeric_limits<std::uint32_t>::max()),
                InvalidArgument, "BlockId",
                "block id " + std::to_string(index) + " exceeds the supported 32-bit range");
            return BlockId(static_cast<std::uint32_t>(index));
        }

        constexpr std::uint32_t value() const noexcept
        {
            return value_;
        }

        friend constexpr bool operator==(BlockId lhs, BlockId rhs) noexcept
        {
            return lhs.value_ == rhs.value_;
        }

        friend constexpr bool operator!=(BlockId lhs, BlockId rhs) noexcept
        {
            return !(lhs == rhs);
        }

        friend constexpr bool operator<(BlockId lhs, BlockId rhs) noexcept
        {
            return lhs.value_ < rhs.value_;
        }

      private:
        std::uint32_t value_ = 0;
    };

    static_assert(std::is_trivially_copyable_v<BlockId>);

    struct BlockIdHash
    {
        std::size_t operator()(BlockId block_id) const noexcept
        {
            return std::hash<std::uint32_t>{}(block_id.value());
        }
    };
} // namespace opencal::domain

namespace std
{
    template <> struct hash<opencal::domain::BlockId>
    {
        std::size_t operator()(opencal::domain::BlockId block_id) const noexcept
        {
            return std::hash<std::uint32_t>{}(block_id.value());
        }
    };
} // namespace std
