#pragma once
// ============================================================================
//  gpu_anti_bounce_back.hpp — GPU Pressure (Anti-Bounce-Back) boundary (Phase 3)
// ============================================================================
//  f_i = -f_opp[i] + 2 * compute_feq(i, rho_target, u_interior)
//  Applied to all Q directions — automatically correct for all orientations.

#ifdef OPENCAL_ENABLE_CUDA

#include <OpenCAL/backend/gpu_boundary_registry.hpp>
#include <OpenCAL/backend/gpu_dynamics.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/core/lattice_slot.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>

namespace opencal::boundaries::pdf::inlet_outlet::pressure_bc
{

    template <typename Lattice>
    __global__ void launch_anti_bounce_back_kernel(core::real_t *d_pdfs, core::real_t *d_macro,
                                                   const core::Index *d_indices,
                                                   core::Index N_nodes, core::Index N_total,
                                                   const void *d_params, int parity)
    {
        int t = blockIdx.x * blockDim.x + threadIdx.x;
        if (t >= N_nodes)
            return;

        core::Index idx = d_indices[t];
        const auto *p = static_cast<const backend::DeviceAntiBounceBackParams *>(d_params);
        constexpr int Q = Lattice::Q;
        constexpr int D = Lattice::D;

        core::real_t rho_target = p->rho;

        // Read interior velocity from macro at the boundary node itself
        core::real_t u[3] = {0, 0, 0};
#pragma unroll
        for (int d = 0; d < D; ++d)
            u[d] = d_macro[(1 + d) * N_total + idx];

// Anti-bounce-back for all Q directions
#pragma unroll
        for (int i = 0; i < Q; ++i)
        {
            int o = Lattice::opp_at(i);
            const int slot_o = core::pdf_slot<Lattice>(o, parity);
            const int slot_i = core::pdf_slot<Lattice>(i, parity);
            core::real_t f_opp =
                d_pdfs[static_cast<std::size_t>(slot_o) * N_total + static_cast<std::size_t>(idx)];
            core::real_t feq = opencal::dynamics::compute_feq<Lattice>(i, rho_target, u);
            d_pdfs[static_cast<std::size_t>(slot_i) * N_total + static_cast<std::size_t>(idx)] =
                -f_opp + core::real_t(2.0) * feq;
        }

        // Write rho_target to macro
        d_macro[static_cast<std::size_t>(idx)] = rho_target;
    }

    template <typename Lattice>
    void launch_gpu_anti_bounce_back(const backend::GpuBoundaryLaunchArgs &args,
                                     cudaStream_t stream)
    {
        int threads = (Lattice::Q <= 9) ? 128 : 256;
        int blocks = (static_cast<int>(args.N_indices) + threads - 1) / threads;
        launch_anti_bounce_back_kernel<Lattice><<<blocks, threads, 0, stream>>>(
            args.d_pdfs, args.d_macro, args.d_indices, args.N_indices, args.N_total, args.d_params,
            args.parity);
    }

} // namespace opencal::boundaries::pdf::inlet_outlet::pressure_bc

// NOLINTBEGIN(cert-err58-cpp)
OPENCAL_REGISTER_GPU_BOUNDARY(PressureOutlet, D2Q9, pabb_d2q9,
                              opencal::boundaries::pdf::inlet_outlet::pressure_bc::
                                  launch_gpu_anti_bounce_back<opencal::core::lattice::D2Q9>);
OPENCAL_REGISTER_GPU_BOUNDARY(PressureOutlet, D3Q19, pabb_d3q19,
                              opencal::boundaries::pdf::inlet_outlet::pressure_bc::
                                  launch_gpu_anti_bounce_back<opencal::core::lattice::D3Q19>);
OPENCAL_REGISTER_GPU_BOUNDARY(PressureOutlet, D3Q27, pabb_d3q27,
                              opencal::boundaries::pdf::inlet_outlet::pressure_bc::
                                  launch_gpu_anti_bounce_back<opencal::core::lattice::D3Q27>);
// NOLINTEND(cert-err58-cpp)

#endif // OPENCAL_ENABLE_CUDA
