#pragma once

#include <cstdint>

namespace opencal::core {

/**
 * @brief Identifies the per-node state layout used by a scheme.
 *
 * The value is resolved on the cold path: it selects storage allocation,
 * halo packing, and checkpoint layout before any node is processed.
 */
enum class RepresentationKind : std::uint8_t {
    Pdf,
    Moment
};

} // namespace opencal::core
