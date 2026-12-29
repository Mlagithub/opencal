#pragma once
// ============================================================================
//  zone_nodes.hpp — zone node selection shared by the representations
// ============================================================================
//
//  A zone's boundary patch is the set of local nodes whose flag equals the
//  zone's flag type.  Both representations read that set from the classifier's
//  per-flag index list, so membership and order are the same for PDF and
//  Moment; a representation that needs global coordinates converts the local
//  indices itself.  Selecting in one place keeps the two builders from
//  drifting on which nodes a zone covers.

#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/index_lists.hpp>

namespace opencal::boundaries
{

    /// Local memory indices of the nodes of one block carrying `flag`.
    /// The returned span borrows the classifier's storage and stays valid as
    /// long as the index lists do.
    inline core::span<const core::Index> select_zone_nodes(const domain::IndexLists &lists,
                                                           NodeFlag flag)
    {
        return lists.get_nodes(flag);
    }

} // namespace opencal::boundaries
