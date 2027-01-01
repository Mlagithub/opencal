#pragma once
// ============================================================================
//  ghost_marker_sync.hpp — cross-rank ghost marker exchange for IBM / FSI
// ============================================================================
//
//  A Lagrangian marker cloud is owned by the rank that holds the Eulerian
//  block containing the marker's home cell.  Multi-Direct Forcing spreads each
//  marker over a compact support of radius 1.5 lattice cells, so a marker
//  whose support crosses a rank boundary must also be applied on the
//  neighbouring rank.  This header provides the two communication steps:
//
//    1. exchange_ghost_markers(): broadcast owned markers to every rank; each
//       rank keeps copies whose support intersects its local AABB (ghosts).
//    2. reduce_ghost_forces(): send the force accumulated on each ghost back
//       to its owner, where it is summed into the owned marker.
//
//  The actual transport is injected through callbacks, so the helper stays
//  independent of MPI (the pipeline wraps MPI_Alltoallv / point-to-point
//  transports around it) and is directly unit-testable in memory.

#include <OpenCAL/dynamics/ibm/multi_direct_forcing.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace opencal::dynamics::ibm
{
    /// One ghost marker copy together with the identity of its owner.
    struct GhostMarker
    {
        LagrangianMarker marker;
        int owner_rank = 0;
        std::uint64_t owner_id = 0;
    };

    /// Axis-aligned local domain box used for the support test.
    struct MarkerSupportBox
    {
        std::array<core::real_t, 3> lower{};
        std::array<core::real_t, 3> upper{};

        bool intersects(const std::array<core::real_t, 3> &position,
                        core::real_t radius) const noexcept
        {
            for (int d = 0; d < 3; ++d)
            {
                if (position[d] + radius < lower[static_cast<std::size_t>(d)] ||
                    position[d] - radius > upper[static_cast<std::size_t>(d)])
                    return false;
            }
            return true;
        }
    };

    using MarkerSendFn =
        std::function<void(int destination_rank, const std::vector<LagrangianMarker> &markers)>;
    using MarkerRecvFn = std::function<std::vector<LagrangianMarker>(int source_rank)>;

    struct ForceContribution
    {
        std::uint64_t marker_id = 0;
        std::array<core::real_t, 3> force{};
    };

    using ForceSendFn =
        std::function<void(int destination_rank, const std::vector<ForceContribution> &forces)>;
    using ForceRecvFn = std::function<std::vector<ForceContribution>(int source_rank)>;

    /// Broadcast the owned markers to all ranks and collect the ghost copies
    /// whose regularised support intersects `local_box`.  Markers must carry
    /// globally unique ids (LagrangianMarkerCloud assigns them on add).
    inline std::size_t exchange_ghost_markers(const LagrangianMarkerCloud &owned, int rank_count,
                                              int my_rank, const MarkerSupportBox &local_box,
                                              core::real_t support_radius,
                                              std::vector<GhostMarker> &ghosts,
                                              const MarkerSendFn &send, const MarkerRecvFn &recv)
    {
        ghosts.clear();
        if (rank_count <= 1)
            return 0;

        const auto &markers = owned.markers();
        for (int destination_rank = 0; destination_rank < rank_count; ++destination_rank)
        {
            if (destination_rank != my_rank && send)
                send(destination_rank, markers);
        }
        for (int source_rank = 0; source_rank < rank_count; ++source_rank)
        {
            if (source_rank == my_rank || !recv)
                continue;
            std::vector<LagrangianMarker> incoming = recv(source_rank);
            for (const LagrangianMarker &marker : incoming)
            {
                if (!local_box.intersects(marker.position, support_radius))
                    continue;
                GhostMarker ghost;
                ghost.marker = marker;
                ghost.owner_rank = source_rank;
                ghost.owner_id = marker.id;
                ghosts.push_back(ghost);
            }
        }
        return ghosts.size();
    }

    /// Group ghost forces by owner rank.  One message per destination ranking.
    inline std::vector<std::vector<ForceContribution>> build_ghost_force_outbox(
        const std::vector<GhostMarker> &ghosts, int rank_count, int my_rank)
    {
        std::vector<std::vector<ForceContribution>> outbox(
            static_cast<std::size_t>(std::max(rank_count, 0)));
        for (const GhostMarker &ghost : ghosts)
        {
            if (ghost.owner_rank < 0 || ghost.owner_rank >= rank_count ||
                ghost.owner_rank == my_rank)
                continue;
            ForceContribution contribution;
            contribution.marker_id = ghost.owner_id;
            contribution.force = ghost.marker.force;
            outbox[static_cast<std::size_t>(ghost.owner_rank)].push_back(contribution);
        }
        return outbox;
    }

    /// Add received ghost force contributions to the owned markers (by id).
    inline std::size_t apply_ghost_force_inbox(
        LagrangianMarkerCloud &owned, const std::vector<std::vector<ForceContribution>> &inbox)
    {
        std::unordered_map<std::uint64_t, std::size_t> index_of;
        auto &markers = owned.markers();
        index_of.reserve(markers.size());
        for (std::size_t i = 0; i < markers.size(); ++i)
            index_of.emplace(markers[i].id, i);

        std::size_t applied = 0;
        for (const auto &from_source : inbox)
        {
            for (const ForceContribution &contribution : from_source)
            {
                const auto it = index_of.find(contribution.marker_id);
                if (it == index_of.end())
                    continue;
                auto &target = markers[it->second].force;
                for (int d = 0; d < 3; ++d)
                    target[static_cast<std::size_t>(d)] +=
                        contribution.force[static_cast<std::size_t>(d)];
                ++applied;
            }
        }
        return applied;
    }

    /// Send the force accumulated on each ghost back to its owner rank and
    /// add the incoming contributions to `owned`.  Convenience wrapper around
    /// build_ghost_force_outbox / apply_ghost_force_inbox for transports that
    /// expose blocking point-to-point callbacks.
    inline std::size_t reduce_ghost_forces(LagrangianMarkerCloud &owned,
                                           const std::vector<GhostMarker> &ghosts, int rank_count,
                                           int my_rank, const ForceSendFn &send,
                                           const ForceRecvFn &recv)
    {
        if (rank_count <= 1)
            return 0;

        std::vector<std::vector<ForceContribution>> outbox =
            build_ghost_force_outbox(ghosts, rank_count, my_rank);
        for (int destination_rank = 0; destination_rank < rank_count; ++destination_rank)
        {
            if (destination_rank == my_rank ||
                outbox[static_cast<std::size_t>(destination_rank)].empty())
                continue;
            if (send)
                send(destination_rank, outbox[static_cast<std::size_t>(destination_rank)]);
        }

        std::vector<std::vector<ForceContribution>> inbox(static_cast<std::size_t>(rank_count));
        for (int source_rank = 0; source_rank < rank_count; ++source_rank)
        {
            if (source_rank == my_rank || !recv)
                continue;
            inbox[static_cast<std::size_t>(source_rank)] = recv(source_rank);
        }
        return apply_ghost_force_inbox(owned, inbox);
    }

} // namespace opencal::dynamics::ibm
