#pragma once

#include <OpenCAL/core/enums.hpp>

#include <cstdint>

namespace opencal::core
{

    /// True for every wall-like flag that occupies the solid side of the domain.
    /// Keeping the set in one place stops preprocessing, initial conditions and
    /// cut-link detection from drifting apart.
    inline constexpr bool is_solid(NodeFlag flag) noexcept
    {
        return flag == NodeFlag::SOLID_BOUNCE_BACK || flag == NodeFlag::MOVING_WALL ||
               flag == NodeFlag::SOLID_CURVED;
    }

} // namespace opencal::core
