#pragma once
// ============================================================================
//  gpu_equilibrium_inlet.hpp — GPU VelocityInlet (Equilibrium) boundary
// ============================================================================
//  Phase 2: Sets f_i = f_i^eq(rho=1.0, u=u_target) at inlet nodes.
//  Registered via OPENCAL_REGISTER_GPU_BOUNDARY.

#ifdef OPENCAL_ENABLE_CUDA

#include <OpenCAL/backend/gpu_boundary_registry.hpp>
#include <OpenCAL/backend/gpu_dynamics.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/core/lattice_slot.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>

namespace opencal::boundaries::pdf::inlet_outlet::velocity_inlet
{

    template <typename Lattice>
    __global__ void launch_equilibrium_inlet_kernel(core::real_t *d_pdfs, core::real_t *d_macro,
                                                    const core::Index *d_indices,
                                                    core::Index N_nodes, core::Index N_total,
                                                    const void *d_params, int parity)
    {
        int t = blockIdx.x * blockDim.x + threadIdx.x;
        if (t >= N_nodes)
            return;

        core::Index idx = d_indices[t];
        const auto *p = static_cast<const backend::DeviceEquilibriumInletParams *>(d_params);
        constexpr int Q = Lattice::Q;

        core::real_t rho = p->rho;
        core::real_t u[3] = {p->u[0], p->u[1], p->u[2]};

// Set all PDFs to equilibrium at inlet
#pragma unroll
        for (int i = 0; i < Q; ++i)
        {
            core::real_t feq = opencal::dynamics::compute_feq<Lattice>(i, rho, u);
            const int slot = core::pdf_slot<Lattice>(i, parity);
            d_pdfs[static_cast<std::size_t>(slot) * N_total + idx] = feq;
        }

        // Write macro fields
        d_macro[0 * N_total + idx] = rho;
#pragma unroll
        for (int d = 0; d < Lattice::D; ++d)
        {
            d_macro[(1 + d) * N_total + idx] = u[d];
        }
    }

    // ── Launcher wrapper ─────────────────────────────────────────────────────

    template <typename Lattice>
    void launch_gpu_equilibrium_inlet(const backend::GpuBoundaryLaunchArgs &args,
                                      cudaStream_t stream)
    {
        int threads = (Lattice::Q <= 9) ? 128 : 256;
        int blocks = (static_cast<int>(args.N_indices) + threads - 1) / threads;
        launch_equilibrium_inlet_kernel<Lattice><<<blocks, threads, 0, stream>>>(
            args.d_pdfs, args.d_macro, args.d_indices, args.N_indices, args.N_total, args.d_params,
            args.parity);
    }

} // namespace opencal::boundaries::pdf::inlet_outlet::velocity_inlet

// ── Self-registration ────────────────────────────────────────────────────
// NOLINTBEGIN(cert-err58-cpp)
OPENCAL_REGISTER_GPU_BOUNDARY(VelocityInlet, D2Q9, veq_d2q9,
                              opencal::boundaries::pdf::inlet_outlet::velocity_inlet::
                                  launch_gpu_equilibrium_inlet<opencal::core::lattice::D2Q9>);
OPENCAL_REGISTER_GPU_BOUNDARY(VelocityInlet, D3Q19, veq_d3q19,
                              opencal::boundaries::pdf::inlet_outlet::velocity_inlet::
                                  launch_gpu_equilibrium_inlet<opencal::core::lattice::D3Q19>);
OPENCAL_REGISTER_GPU_BOUNDARY(VelocityInlet, D3Q27, veq_d3q27,
                              opencal::boundaries::pdf::inlet_outlet::velocity_inlet::
                                  launch_gpu_equilibrium_inlet<opencal::core::lattice::D3Q27>);
// NOLINTEND(cert-err58-cpp)

#endif // OPENCAL_ENABLE_CUDA
