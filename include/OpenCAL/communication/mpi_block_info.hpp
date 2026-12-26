#pragma once
// ============================================================================
//  mpi_block_info.hpp — Per-block MPI communication metadata
// ============================================================================
//
//  MpiBlockInfo pairs a domain::BlockDomain (spatial topology — dimensions,
//  halo, global offset, periodicity) with MPI communication metadata (owner
//  rank, per-direction halo send/recv node lists).
//
//  The DirectionalHalo stores explicit send/recv node lists for a single
//  lattice velocity direction.

#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/domain/block_id.hpp>

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace opencal::communication
{

    // ============================================================================
    //  MpiBlockInfo
    // ============================================================================

    struct MpiBlockInfo
    {
        /// Spatial topology — single source of truth for dimensions, halo,
        /// global offset, and periodicity.
        domain::BlockDomain block;

        /// MPI rank that owns this block.
        int owner_rank = 0;

        /// Lattice tag used to interpret direction indices in communication_halos.
        /// Set by HaloTopologyBuilder; consumed by MpiHaloExchange for tag
        /// computation.  Single source of truth — not derived from distributions.
        LatticeTag lattice_tag = LatticeTag::D2Q9;

        // ── Convenience accessors ──

        core::Index block_id() const
        {
            return block.block_id();
        }

        /// True when at least one axis has a halo layer (i.e. decomposed).
        bool has_halo() const
        {
            return block.halo_x() > 0 || block.halo_y() > 0 || block.halo_z() > 0;
        }

        // ── Per-direction halo metadata ──────────────────────────────────────

        struct DirectionalHalo
        {
            /// Lattice velocity index (0 .. Q-1).
            int direction = 0;

            /// Neighbouring block identity.
            domain::BlockId neighbor_block{};

            /// MPI rank that owns the neighbour block; -1 = same rank.
            int neighbor_rank = -1;

            /// AMR resolution ratio = neighbor_resolution / my_resolution.
            /// Stored as a rational pair (numerator, denominator) to support
            /// fractional ratios (e.g. 1/2 for coarse→fine prolongation).
            ///   (1, 1) = same resolution
            ///   (2, 1) = neighbour is twice as fine   → restriction
            ///   (1, 2) = neighbour is twice as coarse → prolongation
            core::Index resolution_ratio = 1; ///< numerator
            core::Index resolution_denom = 1; ///< denominator

            // ── Explicit node-index lists (universal, handles irregular faces) ──
            std::vector<core::Index> send_nodes; ///< local indices of nodes to pack
            std::vector<core::Index> recv_nodes; ///< local ghost-layer indices to unpack into
        };

        /// Only directions that cross *rank* boundaries need MPI communication.
        /// Same-rank neighbours and domain boundaries are excluded.
        std::unordered_map<int, DirectionalHalo> communication_halos;

        /// 同 rank 邻居的 halo：一个 rank 持有多块时，块之间的 ghost 层不需要
        /// MPI，直接在内存里拷贝。方向键与 communication_halos 相同。
        std::unordered_map<int, DirectionalHalo> local_halos;

        /// 查找目标块在反方向上的同 rank halo。
        ///
        /// 目标块需要的 ghost 层来自源块内侧面，这个面在源块自己的局部 halo
        /// 表里以反方向登记；按速度偏移的相反关系匹配，而不是猜测方向索引。
        const DirectionalHalo *find_reverse_local_halo(LatticeTag tag,
                                                       domain::BlockId destination_block,
                                                       int direction) const
        {
            const core::LatticeIndex forward = lattice_offset(tag, direction);
            for (const auto &[candidate_direction, halo] : local_halos)
            {
                if (halo.neighbor_block != destination_block)
                    continue;
                const core::LatticeIndex reverse = lattice_offset(tag, candidate_direction);
                if (reverse.x == -forward.x && reverse.y == -forward.y && reverse.z == -forward.z)
                    return &halo;
            }
            return nullptr;
        }
    };

} // namespace opencal::communication
