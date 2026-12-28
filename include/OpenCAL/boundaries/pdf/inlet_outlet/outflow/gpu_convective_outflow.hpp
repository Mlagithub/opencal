#pragma once
// ============================================================================
//  gpu_convective_outflow.hpp — GPU ConvectiveOutflow boundary (Phase 2)
// ============================================================================
//
//  Copies f_i from the interior neighbour (one cell upstream) to the outlet.
//  Reference: Lou et al. (2013), "The lattice Boltzmann method for isothermal
//  micro-gas flow and its application in filtration."

#ifdef OPENCAL_ENABLE_CUDA

#include <OpenCAL/backend/gpu_boundary_registry.hpp>
#include <OpenCAL/backend/gpu_dynamics.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/core/lattice_slot.hpp>

namespace opencal::boundaries::pdf::inlet_outlet::outflow
{

    template <typename Lattice>
    __global__ void launch_convective_outflow_kernel(core::real_t *d_pdfs, core::real_t *d_macro,
                                                     const core::Index *d_indices,
                                                     core::Index N_nodes, core::Index N_total,
                                                     const void *d_params, int parity)
    {
        int t = blockIdx.x * blockDim.x + threadIdx.x;
        if (t >= N_nodes)
            return;

        core::Index idx = d_indices[t];
        const auto *p = static_cast<const backend::DeviceConvectiveOutflowParams *>(d_params);
        constexpr int Q = Lattice::Q;

        // Interior neighbour index
        core::Index nei = idx + p->interior_offset;

        // Bounds check: if interior neighbour is out of bounds, skip
        if (nei >= N_total)
            return;

// Copy PDFs from interior neighbour to outlet
#pragma unroll
        for (int i = 0; i < Q; ++i)
        {
            const int slot = core::pdf_slot<Lattice>(i, parity);
            const std::size_t base = static_cast<std::size_t>(slot) * N_total;
            core::real_t f_nei = d_pdfs[base + nei];
            d_pdfs[base + idx] = f_nei;
        }

        // Copy macro from interior neighbour
        d_macro[0 * N_total + idx] = d_macro[0 * N_total + nei];
#pragma unroll
        for (int d = 0; d < Lattice::D; ++d)
        {
            d_macro[(1 + d) * N_total + idx] = d_macro[(1 + d) * N_total + nei];
        }
    }

    // ── Launcher wrapper ─────────────────────────────────────────────────────

    template <typename Lattice>
    void launch_gpu_convective_outflow(const backend::GpuBoundaryLaunchArgs &args,
                                       cudaStream_t stream)
    {
        int threads = (Lattice::Q <= 9) ? 128 : 256;
        int blocks = (static_cast<int>(args.N_indices) + threads - 1) / threads;
        launch_convective_outflow_kernel<Lattice><<<blocks, threads, 0, stream>>>(
            args.d_pdfs, args.d_macro, args.d_indices, args.N_indices, args.N_total, args.d_params,
            args.parity);
    }

} // namespace opencal::boundaries::pdf::inlet_outlet::outflow

// ── Self-registration ────────────────────────────────────────────────────
// NOLINTBEGIN(cert-err58-cpp)
OPENCAL_REGISTER_GPU_BOUNDARY(ConvectiveOutlet, D2Q9, co_d2q9,
                              opencal::boundaries::pdf::inlet_outlet::outflow::
                                  launch_gpu_convective_outflow<opencal::core::lattice::D2Q9>);
OPENCAL_REGISTER_GPU_BOUNDARY(ConvectiveOutlet, D3Q19, co_d3q19,
                              opencal::boundaries::pdf::inlet_outlet::outflow::
                                  launch_gpu_convective_outflow<opencal::core::lattice::D3Q19>);
OPENCAL_REGISTER_GPU_BOUNDARY(ConvectiveOutlet, D3Q27, co_d3q27,
                              opencal::boundaries::pdf::inlet_outlet::outflow::
                                  launch_gpu_convective_outflow<opencal::core::lattice::D3Q27>);
// NOLINTEND(cert-err58-cpp)

#endif // OPENCAL_ENABLE_CUDA
