#pragma once

#include <OpenCAL/core/types.hpp>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace opencal::core
{

    /// Declares what host-side subset an observer reads when executed.
    enum class SamplingKind : std::uint8_t
    {
        None,
        FullField,
        Nodes,
        Box,
        GlobalReduction,
    };

    /// One local node belonging to a specific `(block_ordinal, distribution)` pair.
    struct BlockNodeSample
    {
        std::size_t block_ordinal = 0;
        std::size_t distribution = 0;
        Index node = 0;
    };

    /// Sampling footprint declared by an observer for a single step.
    ///
    /// A GPU backend uses this to copy only the requested points, lines or
    /// ranges instead of downloading the entire field on every observer step.
    struct SamplingRequest
    {
        SamplingKind kind = SamplingKind::None;
        std::vector<BlockNodeSample> nodes;
        std::size_t block_ordinal = 0;
        std::size_t distribution = 0;
        Index begin = 0;
        Index end = 0;
    };

} // namespace opencal::core
