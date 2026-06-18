// ============================================================================
//  distributed_topology.cpp — Factory from YAML + face map builder
// ============================================================================

#include <OpenCAL/communication/distributed_topology.hpp>
#include <OpenCAL/core/config_utils.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/core/assert_policy.hpp>

#include <algorithm>
#include <cmath>

#ifdef OPENCAL_ENABLE_MPI
#include <compi/compi.h>
#include <compi/topology.h>
#endif

#ifdef OPENCAL_ENABLE_CUDA
#include <cuda_runtime.h>
#endif

namespace opencal::communication {

DistributedTopology DistributedTopology::from_yaml(cfg::View root_view) {
    DistributedTopology topo;

    // ── 1. MPI topology (via compi if enabled) ──
#ifdef OPENCAL_ENABLE_MPI
    // Detect MPI: create Environment + Context
    // (In production, Environment is created once in main(); here we query existing)
    // For now, use MPI_COMM_WORLD directly
    auto& ctx = compi::Context::for_comm(MPI_COMM_WORLD);
    topo.mpi_rank = ctx.rank();
    topo.mpi_size = ctx.size();

    // Read decomposition dimensions from YAML
    int px = 1, py = 1, pz = 1;
    auto decomp = root_view.lookup("Domain.Decomposition");
    if (decomp) {
        if (auto dims_arr = decomp->lookup("Dims")) {
            if (auto arr = dims_arr->array_view()) {
                // cfg::View has no default constructor, so check for a
                // present value before calling get_val_or on the child.
                auto read_dim = [&](std::size_t i, int default_val) -> int {
                    if (arr->size() <= i) return default_val;
                    auto child = dims_arr->at(i);
                    if (!child) return default_val;
                    return static_cast<int>(
                        core::get_val_or<int64_t>(child.value(),
                            static_cast<int64_t>(default_val)));
                };
                px = read_dim(0, 1);
                py = read_dim(1, 1);
                pz = read_dim(2, 1);
            }
        }
    }

    // Create Cartesian topology via compi
    compi::topology::CartCreateParams cart_params;
    cart_params.dims    = {px, py, pz};
    cart_params.periods = {false, false, false};
    cart_params.reorder = true;
    cart_params.base_comm = MPI_COMM_WORLD;

    auto cart_result = compi::topology::create_cartesian(ctx, cart_params);
    ASSERT_ENSURE(!cart_result.is_error(), ConfigValidationFailed, "Domain.Decomposition",
                  "Failed to create Cartesian topology");

    auto* handle = new compi::topology::TopologyHandle(std::move(cart_result).value());
    topo.cart_topo_handle = static_cast<void*>(handle);

    // Query 6 neighbours (±X, ±Y, ±Z).
    // MPI_Cart_shift(comm, dim, displacement, &src, &dst):
    //   src = rank that sends to us (in the -displacement direction)
    //   dst = rank we send to (in the +displacement direction)
    // We store 'dst' as the neighbour rank for halo exchange.
    for (int d = 0; d < 3; ++d) {
        for (int sign = 0; sign < 2; ++sign) {
            int face = d * 2 + sign;
            int dir = (sign == 0) ? -1 : 1;
            MPI_Comm cart_comm = handle->comm();
            int src, dst;
            MPI_Cart_shift(cart_comm, d, dir, &src, &dst);
            topo.cart_neighbors[face] = dst;  // neighbour to exchange halo with
            OPENCAL_DEBUG("DistributedTopology: face=", face,
                          " dim=", d, " dir=", dir,
                          " neighbor_rank=", dst);
        }
    }
#else
    topo.mpi_rank = 0;
    topo.mpi_size = 1;
#endif

    // ── 2. GPU count ──
    topo.gpus_per_node = static_cast<int>(
        core::get_val_or<int64_t>(root_view, "Execution.GpusPerNode", int64_t(1)));
    ASSERT_ENSURE(topo.gpus_per_node >= 1, InvalidArgument,
                  "Execution.GpusPerNode",
                  "GpusPerNode must be >= 1");

#ifdef OPENCAL_ENABLE_CUDA
    {
        int device_count = 0;
        cudaError_t ce = cudaGetDeviceCount(&device_count);
        if (ce != cudaSuccess) {
            OPENCAL_WARN("DistributedTopology: cudaGetDeviceCount failed (",
                         cudaGetErrorString(ce), ") — skipping GPU count validation");
        } else if (topo.gpus_per_node > device_count) {
            OPENCAL_WARN("DistributedTopology: GpusPerNode=", topo.gpus_per_node,
                         " exceeds detected device count=", device_count,
                         ". Clamping to ", device_count);
            topo.gpus_per_node = device_count;
        }
        OPENCAL_DEBUG("DistributedTopology: detected ", device_count,
                      " CUDA device(s), using ", topo.gpus_per_node);
    }
#endif

    topo.local_gpu_ids.resize(topo.gpus_per_node);
    for (int i = 0; i < topo.gpus_per_node; ++i)
        topo.local_gpu_ids[i] = i;
    OPENCAL_DEBUG("DistributedTopology: GPU IDs assigned: 0..", topo.gpus_per_node - 1);

    // ── 3. Grid dimensions ──
    // (Populated by compile() after compute_grid — placeholder values here)
    topo.global_Nx = 0;
    topo.global_Ny = 0;
    topo.global_Nz = 1;

    // ── 4. Face maps (populated by compile() after IndexLists are built) ──
    // Face maps are built lazily in compile() once local_Nx/Ny/Nz are known.
    // For now, leave faces empty.

    OPENCAL_INFO_ALL("DistributedTopology: rank=", topo.mpi_rank, "/", topo.mpi_size,
                     " gpus=", topo.gpus_per_node);
    return topo;
}

} // namespace opencal::communication
