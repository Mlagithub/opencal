#pragma once
// ============================================================================
//  halo_direction_utils.hpp — shared direction and tag helpers for halos
// ============================================================================
//
//  Every exchange strategy must derive the same message tag on both sides of
//  a block pair, otherwise a receive can match the wrong send and silently
//  place another face's values into a ghost layer.  The tag therefore lives
//  in one place and is derived from the unordered block pair plus the signed
//  flow across the boundary, normalised to point from the lower block id to
//  the higher one.

#include <OpenCAL/communication/mpi_block_info.hpp>
#include <OpenCAL/core/lattice_defs.hpp>

#include <algorithm>
#include <cstddef>

namespace opencal::communication {

/// Mirrored local halo in `src` for a destination block `dst_block`.
///
/// A destination ghost layer needs the values of the source block's inner
/// layer adjacent to the shared face, which is stored in the reverse
/// direction of the source's own local halo table.
inline const MpiBlockInfo::DirectionalHalo *
find_reverse_local_halo(const MpiBlockInfo &src, LatticeTag tag,
                        core::Index dst_block, int dir)
{
    const auto off = get_lattice_offset(tag, dir);
    for (const auto &[d2, halo] : src.local_halos)
    {
        if (halo.neighbor_block != dst_block)
            continue;
        const auto o2 = get_lattice_offset(tag, d2);
        if (o2.dx == -off.dx && o2.dy == -off.dy && o2.dz == -off.dz)
            return &halo;
    }
    return nullptr;
}

/// Symmetric MPI tag for one directional halo message.
///
/// Both blocks of a pair normalise the flow direction towards the higher block
/// id, so a send and its matching receive compute the same value even when
/// their local direction indices differ.  `mask_inactive_halo_axes` drops flow
/// components on axes that carry no halo layer: such axes do not cross the
/// block boundary, and deduplicating the equivalent direction entries would
/// otherwise make the surviving entry's tag depend on unordered_map order.
inline int halo_message_tag(const domain::BlockDomain &block, LatticeTag tag,
                            core::Index neighbor_block, int dir,
                            bool mask_inactive_halo_axes)
{
    const auto off = get_lattice_offset(tag, dir);
    int flow[3] = {off.dx, off.dy, off.dz};
    if (mask_inactive_halo_axes)
    {
        if (block.halo_x() <= 0)
            flow[0] = 0;
        if (block.halo_y() <= 0)
            flow[1] = 0;
        if (block.halo_z() <= 0)
            flow[2] = 0;
    }
    if (block.block_id() > neighbor_block)
    {
        flow[0] = -flow[0];
        flow[1] = -flow[1];
        flow[2] = -flow[2];
    }
    int face_bits = 0;
    for (int axis = 0; axis < 3; ++axis)
    {
        if (flow[axis] == 0)
            continue;
        face_bits |= (flow[axis] > 0 ? 1 : 2) << (2 * axis);
    }
    const core::Index lo = std::min(block.block_id(), neighbor_block);
    const core::Index hi = std::max(block.block_id(), neighbor_block);
    return static_cast<int>(
        (lo * 1000 + hi) * 64 + static_cast<core::Index>(face_bits));
}

} // namespace opencal::communication
