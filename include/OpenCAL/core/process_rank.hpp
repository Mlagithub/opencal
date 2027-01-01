#pragma once
// ============================================================================
//  process_rank.hpp — rank/size queries for logging and I/O
// ============================================================================
//
//  The io/ layer needs to know the process rank and size for log prefixes,
//  rank-0 file ownership and checkpoint file naming.  Instead of including the
//  communication layer (which itself logs through io/), the communication
//  layer registers a small query backend here at startup.  Without a
//  registered backend the process is treated as a single serial rank.

namespace opencal::core
{

    struct ProcessRankQuery
    {
        int (*rank)() = nullptr;
        int (*size)() = nullptr;
        bool (*enabled)() = nullptr;
    };

    inline ProcessRankQuery &process_rank_query() noexcept
    {
        static ProcessRankQuery query{};
        return query;
    }

    /// Install the backend that answers rank/size queries.  Called once by the
    /// communication layer (MpiGuard); the callbacks read the live guard state
    /// so test overrides of the guard are observed as well.
    inline void set_process_rank_query(ProcessRankQuery query) noexcept
    {
        process_rank_query() = query;
    }

    inline int process_rank() noexcept
    {
        auto &query = process_rank_query();
        return query.rank != nullptr ? query.rank() : 0;
    }

    inline int process_size() noexcept
    {
        auto &query = process_rank_query();
        return query.size != nullptr ? query.size() : 1;
    }

    inline bool process_parallel() noexcept
    {
        auto &query = process_rank_query();
        return query.enabled != nullptr ? query.enabled() : false;
    }

} // namespace opencal::core
