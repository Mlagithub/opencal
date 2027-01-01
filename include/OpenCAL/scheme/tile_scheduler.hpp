#pragma once

#include <OpenCAL/core/step_context.hpp>
#include <OpenCAL/core/types.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace opencal::pipeline
{

    /// Partitions a linear node domain into half-open tiles and dispatches
    /// dependency-grouped sweeps inside a shared OpenMP parallel region.
    class TileScheduler
    {
      public:
        static constexpr core::Index kDefaultTileSize = 4096;

        explicit TileScheduler(core::Index tile_size = kDefaultTileSize)
            : tile_size_(tile_size > 0 ? tile_size : core::Index{1})
        {
        }

        core::Index tile_size() const noexcept
        {
            return tile_size_;
        }

        std::size_t tile_count(core::Index total_nodes) const noexcept
        {
            if (total_nodes == 0)
                return 0;
            return static_cast<std::size_t>((total_nodes + tile_size_ - 1) / tile_size_);
        }

        core::TileRange tile_at(core::Index total_nodes, std::size_t tile_index) const noexcept
        {
            const core::Index begin = static_cast<core::Index>(tile_index) * tile_size_;
            if (begin >= total_nodes)
                return core::TileRange{};
            const core::Index end = std::min(begin + tile_size_, total_nodes);
            return core::TileRange{begin, end};
        }

        template <class Body> void for_each_tile(core::Index total_nodes, Body &&body) const
        {
            const std::size_t count = tile_count(total_nodes);
            for (std::size_t index = 0; index < count; ++index)
                body(tile_at(total_nodes, index));
        }

        /// Runs consecutive entries sharing a non-zero dependency group in one
        /// OpenMP parallel region; group 0 marks a sequential barrier entry.
        ///
        /// A barrier is implied at the end of each parallel group, preserving
        /// ordering between dependent groups without forking per sweep.
        template <class Entry, class Invoke>
        static void execute_dependency_groups(const std::vector<Entry> &entries,
                                              const core::StepContext &context, Invoke &&invoke)
        {
            const std::size_t total = entries.size();
            std::size_t cursor = 0;
            while (cursor < total)
            {
                const std::uint32_t group = entries[cursor].dependency_group;
                if (group == 0)
                {
                    invoke(cursor, entries[cursor], context);
                    ++cursor;
                    continue;
                }

                std::size_t group_end = cursor + 1;
                while (group_end < total && entries[group_end].dependency_group == group)
                    ++group_end;

                const std::size_t group_size = group_end - cursor;
                if (group_size == 1)
                {
                    invoke(cursor, entries[cursor], context);
                }
                else
                {
#ifdef _OPENMP
                    const long long begin = static_cast<long long>(cursor);
                    const long long end = static_cast<long long>(group_end);
#pragma omp parallel
                    {
#pragma omp for schedule(static) nowait
                        for (long long index = begin; index < end; ++index)
                            invoke(static_cast<std::size_t>(index),
                                   entries[static_cast<std::size_t>(index)], context);
                    }
#else
                    for (std::size_t index = cursor; index < group_end; ++index)
                        invoke(index, entries[index], context);
#endif
                }
                cursor = group_end;
            }
        }

      private:
        core::Index tile_size_;
    };

} // namespace opencal::pipeline
