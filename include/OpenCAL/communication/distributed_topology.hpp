#pragma once
// ============================================================================
//  distributed_topology.hpp — Multi-node multi-GPU domain decomposition
// ============================================================================
//
//  Manages: MPI Cartesian topology (via compi), per-rank GPU list, domain
//  grid dimensions, and 6-face halo maps.  Replaces the old empty-shell
//  halo_exchange.hpp.

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/pipeline/grid_spec.hpp>
#include <configweave/config.h>

#include <array>
#include <cstdint>
#include <vector>

// Forward: compi (available when OPENCAL_ENABLE_MPI is set)
#ifdef OPENCAL_ENABLE_MPI
namespace compi::topology { class TopologyHandle; }
#endif

namespace opencal::communication {

// ============================================================================
//  DistributedTopology
// ============================================================================

struct DistributedTopology {
    // ── MPI identity ──
    int mpi_rank = 0;
    int mpi_size = 1;

#ifdef OPENCAL_ENABLE_MPI
    /// compi-managed Cartesian topology handle (nullptr when MPI disabled).
    void* cart_topo_handle = nullptr;  // opaque; cast to compi::topology::TopologyHandle*
#endif

    /// 6 neighbours: -X, +X, -Y, +Y, -Z, +Z.  -1 = domain boundary.
    std::array<int, 6> cart_neighbors{-1, -1, -1, -1, -1, -1};

    // ── Per-rank GPU layout ──
    int gpus_per_node = 1;
    std::vector<int> local_gpu_ids{0};

    // ── Domain grid ──
    core::Index global_Nx = 0, global_Ny = 0, global_Nz = 1;
    core::Index local_Nx  = 0, local_Ny  = 0, local_Nz  = 1;
    core::Index halo_radius = 1;

    // ── Halo face maps ──
    struct FaceMap {
        std::vector<core::Index> send_nodes;  // local indices to send
        std::vector<core::Index> recv_nodes;  // local indices to write received data
        int neighbor_rank = -1;
        int neighbor_gpu  = 0;

        /// Total buffer size in bytes for N distributions × Q velocities.
        core::Index buffer_size_bytes(core::Index num_distributions, int Q) const {
            return num_distributions * Q * static_cast<core::Index>(send_nodes.size())
                   * static_cast<core::Index>(sizeof(core::real_t));
        }

        bool is_domain_boundary() const { return neighbor_rank < 0; }
        bool is_intra_node()     const { return neighbor_rank >= 0 && neighbor_gpu >= 0; }
    };
    std::array<FaceMap, 6> faces;  // -X, +X, -Y, +Y, -Z, +Z

    // ── Queries ──
    bool is_domain_boundary(int face) const { return cart_neighbors[face] < 0; }

    // ── Factory ──
    static DistributedTopology from_yaml(cfg::View root_view);
};

} // namespace opencal::communication
