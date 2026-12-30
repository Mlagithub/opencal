#pragma once
// ============================================================================
//  link_table.hpp — per-node link closure table shared by host and device
// ============================================================================
//
//  Every lattice link from a node has one closure decision computed once from
//  the block geometry and node classification: no link, an inner swap, an
//  outer swap, or the one-sided transfer used when only one endpoint is fluid.
//  Streaming kernels on the host and the device read this table instead of
//  repeating the coordinate wrap, envelope flag and fluid checks.

#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/core/lattice_index.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/block_transform.hpp>

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace opencal::domain
{

    enum class LinkClosure : std::uint8_t
    {
        Closed = 0,
        InnerSwap = 1,
        OuterSwap = 2,
        WriteNeighbor = 3,
        ReadNeighbor = 4,
    };

    struct LinkResolution
    {
        std::int32_t neighbor = -1;
        LinkClosure closure = LinkClosure::Closed;
    };

    /// Resolve one ordered link from `cell` along `step` using the block
    /// transform (for coordinate wrapping) and the classified node state.
    /// The same function is the single source of the closure rules on host and
    /// device.
    OPENCAL_HOST_DEVICE inline LinkResolution resolve_link(const BlockTransform &transform,
                                                           const core::LatticeIndex &cell,
                                                           const core::LatticeIndex &step,
                                                           const std::uint8_t *flags,
                                                           const std::uint8_t *inner_mask)
    {
        const core::Index source_index = core::lattice_flat_index(cell, transform.nx, transform.ny);
        core::Index neighbor_index = 0;
        if (!core::lattice_neighbor_index(cell, step, transform.nx, transform.ny, transform.nz,
                                          transform.wraps_within_block(0),
                                          transform.wraps_within_block(1),
                                          transform.wraps_within_block(2), neighbor_index))
        {
            return LinkResolution{-1, LinkClosure::Closed};
        }

        const std::uint8_t fluid_flag = static_cast<std::uint8_t>(NodeFlag::FLUID);
        const std::uint8_t source_flag = flags != nullptr ? flags[source_index] : fluid_flag;
        const std::uint8_t neighbor_flag = flags != nullptr ? flags[neighbor_index] : fluid_flag;
        if (source_flag == static_cast<std::uint8_t>(NodeFlag::PHYSICAL_ENVELOPE) ||
            neighbor_flag == static_cast<std::uint8_t>(NodeFlag::PHYSICAL_ENVELOPE))
        {
            return LinkResolution{static_cast<std::int32_t>(neighbor_index), LinkClosure::Closed};
        }

        const bool source_fluid = source_flag == static_cast<std::uint8_t>(NodeFlag::FLUID);
        const bool neighbor_fluid = neighbor_flag == static_cast<std::uint8_t>(NodeFlag::FLUID);
        if (!source_fluid && !neighbor_fluid)
        {
            return LinkResolution{static_cast<std::int32_t>(neighbor_index), LinkClosure::Closed};
        }

        if (source_fluid && neighbor_fluid)
        {
            const bool source_inner = inner_mask != nullptr && inner_mask[source_index] != 0;
            const bool neighbor_inner = inner_mask != nullptr && inner_mask[neighbor_index] != 0;
            return LinkResolution{static_cast<std::int32_t>(neighbor_index),
                                  (source_inner && neighbor_inner) ? LinkClosure::InnerSwap
                                                                   : LinkClosure::OuterSwap};
        }
        return LinkResolution{static_cast<std::int32_t>(neighbor_index),
                              neighbor_fluid ? LinkClosure::WriteNeighbor
                                             : LinkClosure::ReadNeighbor};
    }

    template <int Q> struct LinkTableEntry
    {
        std::uint32_t open_mask = 0;
        std::uint8_t closure[Q] = {};
        std::int32_t neighbor[Q] = {};
    };

    static_assert(std::is_trivially_copyable_v<LinkTableEntry<9>>);

    /// Type-erased per-block link table.  Storage is laid out as contiguous
    /// LinkTableEntry<Q> records so the device receives the same array the
    /// host reads, with one entry per memory node.
    class LinkTable
    {
      public:
        LinkTable() = default;

        template <int Q> static LinkTable create(core::Index node_count)
        {
            LinkTable table;
            table.q_ = Q;
            table.entry_size_ = sizeof(LinkTableEntry<Q>);
            table.node_count_ = node_count;
            table.storage_.assign(static_cast<std::size_t>(node_count) * table.entry_size_, 0);
            return table;
        }

        int q() const noexcept
        {
            return q_;
        }
        core::Index node_count() const noexcept
        {
            return node_count_;
        }
        std::size_t entry_size() const noexcept
        {
            return entry_size_;
        }
        const void *data() const noexcept
        {
            return storage_.data();
        }
        void *data() noexcept
        {
            return storage_.data();
        }

        template <int Q> LinkTableEntry<Q> &entry(core::Index node)
        {
            return reinterpret_cast<LinkTableEntry<Q> *>(storage_.data())[node];
        }
        template <int Q> const LinkTableEntry<Q> &entry(core::Index node) const
        {
            return reinterpret_cast<const LinkTableEntry<Q> *>(storage_.data())[node];
        }

      private:
        int q_ = 0;
        std::size_t entry_size_ = 0;
        core::Index node_count_ = 0;
        std::vector<std::uint8_t> storage_;
    };

} // namespace opencal::domain
