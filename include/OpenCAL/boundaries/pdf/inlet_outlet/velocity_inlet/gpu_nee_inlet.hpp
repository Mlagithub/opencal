#pragma once
// ============================================================================
//  gpu_nee_inlet.hpp — GPU VelocityInlet (NEE) boundary (Phase 3)
// ============================================================================
//  Non-Equilibrium Extrapolation: f_i(inlet) = feq(rho_adj, u_target)
//                                           + (f_i(adj) - feq(rho_adj, u_adj))
//  Registered as "VelocityInlet_NEE" (distinct from Equilibrium "VelocityInlet").

#ifdef OPENCAL_ENABLE_CUDA

#include <OpenCAL/backend/gpu_boundary_registry.hpp>
#include <OpenCAL/backend/gpu_dynamics.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/core/lattice_slot.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>

namespace opencal::boundaries::pdf::inlet_outlet::velocity_inlet
{

    template <typename Lattice>
    __global__ void launch_nee_inlet_kernel(core::real_t *d_pdfs, core::real_t *d_macro,
                                            const uint8_t *d_flags, const core::Index *d_indices,
                                            core::Index N_nodes, core::Index N_total,
                                            const void *d_params, int parity)
    {
        int t = blockIdx.x * blockDim.x + threadIdx.x;
        if (t >= N_nodes)
            return;

        core::Index idx = d_indices[t];
        const auto *p = static_cast<const backend::DeviceNeeInletParams *>(d_params);
        constexpr int Q = Lattice::Q;
        constexpr int D = Lattice::D;

        // Signed offset check avoids relying on unsigned wrap-around for
        // negative interior offsets.
        const std::ptrdiff_t adj_signed = static_cast<std::ptrdiff_t>(idx) +
                                          static_cast<std::ptrdiff_t>(p->interior_offset);
        if (adj_signed < 0 || adj_signed >= static_cast<std::ptrdiff_t>(N_total))
            return;
        const core::Index adj = static_cast<core::Index>(adj_signed);
        if (d_flags[adj] != static_cast<uint8_t>(NodeFlag::FLUID))
            return;

        // Read neighbor's macroscopic state
        core::real_t rho_adj = d_macro[static_cast<std::size_t>(adj)];
        core::real_t u_adj[3] = {0, 0, 0};
#pragma unroll
        for (int d = 0; d < D; ++d)
            u_adj[d] = d_macro[(1 + d) * N_total + static_cast<std::size_t>(adj)];

        core::real_t u_target[3] = {p->u[0], p->u[1], p->u[2]};

        std::size_t idx_sz = static_cast<std::size_t>(idx);
        std::size_t adj_sz = static_cast<std::size_t>(adj);

// NEE for all Q directions
#pragma unroll
        for (int i = 0; i < Q; ++i)
        {
            core::real_t feq_boundary =
                opencal::dynamics::compute_feq<Lattice>(i, rho_adj, u_target);
            core::real_t feq_adj = opencal::dynamics::compute_feq<Lattice>(i, rho_adj, u_adj);
            const int slot = core::pdf_slot<Lattice>(i, parity);
            const std::size_t base = static_cast<std::size_t>(slot) * N_total;
            core::real_t f_adj = d_pdfs[base + adj_sz];
            d_pdfs[base + idx_sz] = feq_boundary + (f_adj - feq_adj);
        }

        // Write macroscopic state at the inlet
        d_macro[idx_sz] = rho_adj;
#pragma unroll
        for (int d = 0; d < D; ++d)
            d_macro[(1 + d) * N_total + idx_sz] = u_target[d];
    }

    template <typename Lattice>
    void launch_gpu_nee_inlet(const backend::GpuBoundaryLaunchArgs &args, cudaStream_t stream)
    {
        int threads = (Lattice::Q <= 9) ? 128 : 256;
        int blocks = (static_cast<int>(args.N_indices) + threads - 1) / threads;
        launch_nee_inlet_kernel<Lattice><<<blocks, threads, 0, stream>>>(
            args.d_pdfs, args.d_macro, args.d_flags, args.d_indices, args.N_indices, args.N_total,
            args.d_params, args.parity);
    }

} // namespace opencal::boundaries::pdf::inlet_outlet::velocity_inlet

// NOLINTBEGIN(cert-err58-cpp)
OPENCAL_REGISTER_GPU_BOUNDARY(NeeVelocityInlet, D2Q9, nee_d2q9,
                              opencal::boundaries::pdf::inlet_outlet::velocity_inlet::
                                  launch_gpu_nee_inlet<opencal::core::lattice::D2Q9>);
OPENCAL_REGISTER_GPU_BOUNDARY(NeeVelocityInlet, D3Q19, nee_d3q19,
                              opencal::boundaries::pdf::inlet_outlet::velocity_inlet::
                                  launch_gpu_nee_inlet<opencal::core::lattice::D3Q19>);
OPENCAL_REGISTER_GPU_BOUNDARY(NeeVelocityInlet, D3Q27, nee_d3q27,
                              opencal::boundaries::pdf::inlet_outlet::velocity_inlet::
                                  launch_gpu_nee_inlet<opencal::core::lattice::D3Q27>);
// NOLINTEND(cert-err58-cpp)

#endif // OPENCAL_ENABLE_CUDA
