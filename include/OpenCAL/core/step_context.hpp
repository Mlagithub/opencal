#pragma once

#include <OpenCAL/core/types.hpp>

#include <algorithm>
#include <cstddef>

namespace opencal::core
{

    /// Half-open node range `[begin, end)` passed to a sweep or engine.
    ///
    /// An empty range denotes the caller's full configured node set rather than
    /// zero work, so sweeps that do not slice by tile can ignore it safely.
    struct TileRange
    {
        Index begin = 0;
        Index end = 0;

        bool empty() const noexcept
        {
            return begin >= end;
        }

        Index size() const noexcept
        {
            return empty() ? Index{0} : (end - begin);
        }

        template <typename T> span<const T> slice(span<const T> values) const noexcept
        {
            if (empty())
                return values;
            const std::size_t total = values.size();
            const std::size_t start = std::min<std::size_t>(begin, total);
            const std::size_t finish = std::min<std::size_t>(end, total);
            return span<const T>(values.data() + start, finish - start);
        }
    };

    /// Execution context shared by stage schemes and individual sweeps.
    ///
    /// Grouping clock, refinement level and optional tile range in one value
    /// keeps stage and sweep signatures aligned as scheduling adds tiling or
    /// multi-level execution.
    struct StepContext
    {
        int parity = 0;
        Index step = 0;
        int level = 0;
        TileRange tile{};
    };

} // namespace opencal::core
