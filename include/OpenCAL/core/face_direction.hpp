#pragma once
// 面方向：轴与符号的枚举表示，以及面方向的偏移、轴与反向查询。

#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/lattice_index.hpp>

#include <cstdint>
#include <string>

namespace opencal::core
{
    enum class FaceDirection : std::uint8_t
    {
        XNeg = 0,
        XPos = 1,
        YNeg = 2,
        YPos = 3,
        ZNeg = 4,
        ZPos = 5
    };

    constexpr bool is_valid_face_direction(FaceDirection direction) noexcept
    {
        return static_cast<std::uint8_t>(direction) <=
               static_cast<std::uint8_t>(FaceDirection::ZPos);
    }

    inline LatticeIndex offset(FaceDirection direction)
    {
        ASSERT_ENSURE(is_valid_face_direction(direction), ConfigValidationFailed, "FaceDirection",
                      "invalid face direction value " +
                          std::to_string(static_cast<unsigned>(direction)));
        switch (direction)
        {
        case FaceDirection::XNeg:
            return {-1, 0, 0};
        case FaceDirection::XPos:
            return {1, 0, 0};
        case FaceDirection::YNeg:
            return {0, -1, 0};
        case FaceDirection::YPos:
            return {0, 1, 0};
        case FaceDirection::ZNeg:
            return {0, 0, -1};
        case FaceDirection::ZPos:
            return {0, 0, 1};
        }
        return {0, 0, 0};
    }

    inline int axis_of(FaceDirection direction)
    {
        ASSERT_ENSURE(is_valid_face_direction(direction), ConfigValidationFailed, "FaceDirection",
                      "invalid face direction value " +
                          std::to_string(static_cast<unsigned>(direction)));
        return static_cast<int>(direction) / 2;
    }

    inline FaceDirection opposite(FaceDirection direction)
    {
        ASSERT_ENSURE(is_valid_face_direction(direction), ConfigValidationFailed, "FaceDirection",
                      "invalid face direction value " +
                          std::to_string(static_cast<unsigned>(direction)));
        return static_cast<FaceDirection>(static_cast<std::uint8_t>(direction) ^ std::uint8_t{1});
    }

    inline FaceDirection face_direction(int axis, int sign)
    {
        ASSERT_ENSURE(axis >= 0 && axis < 3, ConfigValidationFailed, "FaceDirection",
                      "face axis must be in [0, 2], got " + std::to_string(axis));
        ASSERT_ENSURE(sign == -1 || sign == 1, ConfigValidationFailed, "FaceDirection",
                      "face sign must be -1 or +1, got " + std::to_string(sign));
        return static_cast<FaceDirection>(static_cast<std::uint8_t>(axis * 2 + (sign < 0 ? 0 : 1)));
    }
} // namespace opencal::core
