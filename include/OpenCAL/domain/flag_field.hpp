#pragma once

#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/core/types.hpp>

#include <cstdint>
#include <vector>

namespace opencal::domain
{

    /**
     * @brief Per-node classification field using the NodeFlag enum.
     *
     * Written during preprocessing (cold path), read during runtime (hot path)
     * to build IndexLists and dispatch boundary conditions.
     */
    class FlagField
    {
      public:
        FlagField() : flags_(), size_(0)
        {
        }

        explicit FlagField(core::Index s)
            : flags_(s, static_cast<uint8_t>(NodeFlag::FLUID)), size_(s)
        {
        }

        /// Set the NodeFlag for a node.
        void set_flag(core::Index idx, NodeFlag flag)
        {
            flags_[idx] = static_cast<uint8_t>(flag);
        }

        /// Get the NodeFlag for a node.
        NodeFlag get_flag(core::Index idx) const
        {
            return static_cast<NodeFlag>(flags_[idx]);
        }

        /// Raw uint8_t access (for backward compatibility with code that
        /// uses integer material IDs during the transition period).
        void set_raw(core::Index idx, uint8_t val)
        {
            flags_[idx] = val;
        }
        uint8_t get_raw(core::Index idx) const
        {
            return flags_[idx];
        }

        core::Index num_nodes() const
        {
            return size_;
        }

        /// Raw pointer to the underlying uint8_t buffer.
        const uint8_t *data() const
        {
            return flags_.data();
        }
        uint8_t *data()
        {
            return flags_.data();
        }

      private:
        std::vector<uint8_t> flags_;
        core::Index size_;
    };

} // namespace opencal::domain
