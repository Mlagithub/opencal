// ============================================================================
//  gpu_ibm.cu — GPU Multi-Direct Forcing IBM & Moving IBB refill kernels
// ============================================================================

#ifdef OPENCAL_ENABLE_CUDA

#include <OpenCAL/backend/gpu_ibm.cuh>

#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/core/lattice_index.hpp>
#include <OpenCAL/core/lattice_slot.hpp>
#include <OpenCAL/core/run_status.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <OpenCAL/dynamics/ibm/multi_direct_forcing.hpp>

#include <cmath>
#include <stdexcept>
#include <string>

namespace opencal::backend
{

    namespace
    {
        void check_ibm_launch(const char *what)
        {
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess)
                throw DeviceError(std::string("GPU IBM: ") + what + ": " + cudaGetErrorName(err) +
                                  " — " + cudaGetErrorString(err));
        }

        __global__ void clear_marker_forces_kernel(DeviceIbmMarker *markers, core::Index n)
        {
            const core::Index i =
                static_cast<core::Index>(blockIdx.x) * static_cast<core::Index>(blockDim.x) +
                static_cast<core::Index>(threadIdx.x);
            if (i >= n)
                return;
            markers[i].force[0] = core::real_t(0);
            markers[i].force[1] = core::real_t(0);
            markers[i].force[2] = core::real_t(0);
        }

        // One thread per Lagrangian marker: interpolate velocity, compute
        // corrective force, and atomically spread into SoA d_force and d_macro.
        __global__ void ibm_mdf_iteration_kernel(DeviceIbmMarker *markers, core::Index num_markers,
                                                 int dimension, core::Index nx, core::Index ny,
                                                 core::Index nz, core::Index N_stride,
                                                 core::real_t *d_macro, core::real_t *d_force,
                                                 core::real_t dt)
        {
            const core::Index m =
                static_cast<core::Index>(blockIdx.x) * static_cast<core::Index>(blockDim.x) +
                static_cast<core::Index>(threadIdx.x);
            if (m >= num_markers)
                return;

            DeviceIbmMarker &marker = markers[m];
            const core::Index eff_nz = (dimension >= 3 && nz > 0) ? nz : core::Index(1);
            const int z_lo = dimension >= 3 ? -2 : 0;
            const int z_hi = dimension >= 3 ? 2 : 0;
            const core::real_t inv_dt =
                dt > core::real_t(0) ? core::real_t(1) / dt : core::real_t(1);

            const int cx = static_cast<int>(floor(marker.pos[0]));
            const int cy = static_cast<int>(floor(marker.pos[1]));
            const int cz = dimension >= 3 ? static_cast<int>(floor(marker.pos[2])) : 0;

            core::real_t *rho = d_macro;
            core::real_t *ux = d_macro + static_cast<std::size_t>(1) * N_stride;
            core::real_t *uy = d_macro + static_cast<std::size_t>(2) * N_stride;
            core::real_t *uz = d_macro + static_cast<std::size_t>(3) * N_stride;
            core::real_t *fx = d_force;
            core::real_t *fy = d_force + static_cast<std::size_t>(1) * N_stride;
            core::real_t *fz = d_force + static_cast<std::size_t>(2) * N_stride;

            core::real_t u_interp[3] = {core::real_t(0), core::real_t(0), core::real_t(0)};
            core::real_t rho_interp = core::real_t(0);

            for (int dz = z_lo; dz <= z_hi; ++dz)
            {
                const int z = cz + dz;
                if (z < 0 || z >= static_cast<int>(eff_nz))
                    continue;
                const core::real_t wz =
                    dimension >= 3
                        ? dynamics::ibm::delta_roma3(static_cast<core::real_t>(z) - marker.pos[2])
                        : core::real_t(1);
                if (wz == core::real_t(0))
                    continue;
                for (int dy = -2; dy <= 2; ++dy)
                {
                    const int y = cy + dy;
                    if (y < 0 || y >= static_cast<int>(ny))
                        continue;
                    const core::real_t wy =
                        dynamics::ibm::delta_roma3(static_cast<core::real_t>(y) - marker.pos[1]);
                    if (wy == core::real_t(0))
                        continue;
                    for (int dx = -2; dx <= 2; ++dx)
                    {
                        const int x = cx + dx;
                        if (x < 0 || x >= static_cast<int>(nx))
                            continue;
                        const core::real_t wx = dynamics::ibm::delta_roma3(
                            static_cast<core::real_t>(x) - marker.pos[0]);
                        const core::real_t w = wx * wy * wz;
                        if (w == core::real_t(0))
                            continue;
                        const core::Index node =
                            static_cast<core::Index>(x) +
                            nx * (static_cast<core::Index>(y) + ny * static_cast<core::Index>(z));
                        u_interp[0] += w * ux[node];
                        u_interp[1] += w * uy[node];
                        if (dimension >= 3)
                            u_interp[2] += w * uz[node];
                        rho_interp += w * rho[node];
                    }
                }
            }

            const core::real_t rho_eff =
                rho_interp > core::real_t(0) ? rho_interp : core::real_t(1);
            const core::real_t df_x =
                rho_eff * (marker.target_vel[0] - u_interp[0]) * inv_dt * marker.volume_weight;
            const core::real_t df_y =
                rho_eff * (marker.target_vel[1] - u_interp[1]) * inv_dt * marker.volume_weight;
            const core::real_t df_z =
                dimension >= 3
                    ? (rho_eff * (marker.target_vel[2] - u_interp[2]) * inv_dt *
                       marker.volume_weight)
                    : core::real_t(0);

            marker.force[0] += df_x;
            marker.force[1] += df_y;
            marker.force[2] += df_z;

            for (int dz = z_lo; dz <= z_hi; ++dz)
            {
                const int z = cz + dz;
                if (z < 0 || z >= static_cast<int>(eff_nz))
                    continue;
                const core::real_t wz =
                    dimension >= 3
                        ? dynamics::ibm::delta_roma3(static_cast<core::real_t>(z) - marker.pos[2])
                        : core::real_t(1);
                if (wz == core::real_t(0))
                    continue;
                for (int dy = -2; dy <= 2; ++dy)
                {
                    const int y = cy + dy;
                    if (y < 0 || y >= static_cast<int>(ny))
                        continue;
                    const core::real_t wy =
                        dynamics::ibm::delta_roma3(static_cast<core::real_t>(y) - marker.pos[1]);
                    if (wy == core::real_t(0))
                        continue;
                    for (int dx = -2; dx <= 2; ++dx)
                    {
                        const int x = cx + dx;
                        if (x < 0 || x >= static_cast<int>(nx))
                            continue;
                        const core::real_t wx = dynamics::ibm::delta_roma3(
                            static_cast<core::real_t>(x) - marker.pos[0]);
                        const core::real_t w = wx * wy * wz;
                        if (w == core::real_t(0))
                            continue;
                        const core::Index node =
                            static_cast<core::Index>(x) +
                            nx * (static_cast<core::Index>(y) + ny * static_cast<core::Index>(z));
                        const core::real_t inv_rho =
                            rho[node] > core::real_t(0) ? (core::real_t(1) / rho[node])
                                                        : core::real_t(1);
                        const core::real_t add_x = w * df_x;
                        const core::real_t add_y = w * df_y;
                        atomicAdd(&fx[node], add_x);
                        atomicAdd(&fy[node], add_y);
                        atomicAdd(&ux[node], core::real_t(0.5) * dt * add_x * inv_rho);
                        atomicAdd(&uy[node], core::real_t(0.5) * dt * add_y * inv_rho);
                        if (dimension >= 3)
                        {
                            const core::real_t add_z = w * df_z;
                            atomicAdd(&fz[node], add_z);
                            atomicAdd(&uz[node], core::real_t(0.5) * dt * add_z * inv_rho);
                        }
                    }
                }
            }
        }

        template <typename Lattice>
        __global__ void fresh_node_refill_kernel(const core::Index *d_fresh_nodes,
                                                 core::Index num_fresh,
                                                 const std::uint8_t *d_flags, core::real_t *d_pdfs,
                                                 core::real_t *d_macro, core::Index nx,
                                                 core::Index ny, core::Index nz,
                                                 core::Index N_stride, bool per_x, bool per_y,
                                                 bool per_z, int parity)
        {
            const core::Index tid =
                static_cast<core::Index>(blockIdx.x) * static_cast<core::Index>(blockDim.x) +
                static_cast<core::Index>(threadIdx.x);
            if (tid >= num_fresh)
                return;

            constexpr int Q = Lattice::Q;
            constexpr int D = Lattice::D;
            const core::Index node = d_fresh_nodes[tid];
            const core::LatticeIndex cell = core::lattice_coords_from_flat(node, nx, ny);

            core::real_t rho_avg = core::real_t(0);
            core::real_t u_avg[3] = {core::real_t(0), core::real_t(0), core::real_t(0)};
            core::real_t fneq_avg[Q];
#pragma unroll
            for (int q = 0; q < Q; ++q)
                fneq_avg[q] = core::real_t(0);

            int count = 0;
            for (int q = 1; q < Q; ++q)
            {
                const core::LatticeIndex step{Lattice::c_at(q, 0),
                                              D >= 2 ? Lattice::c_at(q, 1) : 0,
                                              D >= 3 ? Lattice::c_at(q, 2) : 0};
                core::Index nb = 0;
                if (!core::lattice_neighbor_index(cell, step, nx, ny, nz, per_x, per_y,
                                                  D == 3 && per_z, nb))
                    continue;
                if (d_flags != nullptr &&
                    d_flags[nb] != static_cast<std::uint8_t>(NodeFlag::FLUID))
                    continue;

                const core::real_t r_nb = d_macro[nb];
                core::real_t u_nb[3] = {core::real_t(0), core::real_t(0), core::real_t(0)};
#pragma unroll
                for (int d = 0; d < D; ++d)
                    u_nb[d] = d_macro[static_cast<std::size_t>(1 + d) * N_stride + nb];

                rho_avg += r_nb;
#pragma unroll
                for (int d = 0; d < D; ++d)
                    u_avg[d] += u_nb[d];
#pragma unroll
                for (int k = 0; k < Q; ++k)
                {
                    const int slot = core::pdf_slot<Lattice>(k, parity);
                    const core::real_t f_nb =
                        d_pdfs[static_cast<std::size_t>(slot) * N_stride + nb];
                    const core::real_t feq_nb =
                        dynamics::compute_feq<Lattice>(k, r_nb, u_nb);
                    fneq_avg[k] += (f_nb - feq_nb);
                }
                ++count;
            }

            if (count > 0)
            {
                const core::real_t inv_c = core::real_t(1) / static_cast<core::real_t>(count);
                rho_avg *= inv_c;
#pragma unroll
                for (int d = 0; d < D; ++d)
                    u_avg[d] *= inv_c;
#pragma unroll
                for (int k = 0; k < Q; ++k)
                    fneq_avg[k] *= inv_c;
            }
            else
            {
                rho_avg = core::real_t(1);
            }

#pragma unroll
            for (int k = 0; k < Q; ++k)
            {
                const int slot = core::pdf_slot<Lattice>(k, parity);
                const core::real_t feq = dynamics::compute_feq<Lattice>(k, rho_avg, u_avg);
                d_pdfs[static_cast<std::size_t>(slot) * N_stride + node] = feq + fneq_avg[k];
            }

            d_macro[node] = rho_avg;
#pragma unroll
            for (int d = 0; d < D; ++d)
                d_macro[static_cast<std::size_t>(1 + d) * N_stride + node] = u_avg[d];
        }
    } // namespace

    void launch_gpu_ibm_multi_direct_forcing(DeviceIbmMarker *d_markers, core::Index num_markers,
                                             int dimension, core::Index nx, core::Index ny,
                                             core::Index nz, core::Index N_stride,
                                             core::real_t *d_macro, core::real_t *d_force,
                                             core::real_t dt, int iterations, cudaStream_t stream)
    {
        if (num_markers == 0 || iterations <= 0)
            return;
        constexpr int kThreads = 128;
        const int blocks =
            static_cast<int>((num_markers + static_cast<core::Index>(kThreads) - 1) / kThreads);
        clear_marker_forces_kernel<<<blocks, kThreads, 0, stream>>>(d_markers, num_markers);
        check_ibm_launch("clear_marker_forces");
        for (int iter = 0; iter < iterations; ++iter)
        {
            ibm_mdf_iteration_kernel<<<blocks, kThreads, 0, stream>>>(
                d_markers, num_markers, dimension, nx, ny, nz, N_stride, d_macro, d_force, dt);
            check_ibm_launch("ibm_mdf_iteration");
        }
    }

    void launch_gpu_fresh_node_refill(LatticeTag lattice_tag, const core::Index *d_fresh_nodes,
                                      core::Index num_fresh, const std::uint8_t *d_flags,
                                      core::real_t *d_pdfs, core::real_t *d_macro, core::Index nx,
                                      core::Index ny, core::Index nz, core::Index N_stride,
                                      bool per_x, bool per_y, bool per_z, int parity,
                                      cudaStream_t stream)
    {
        if (num_fresh == 0)
            return;
        constexpr int kThreads = 128;
        const int blocks =
            static_cast<int>((num_fresh + static_cast<core::Index>(kThreads) - 1) / kThreads);
        switch (lattice_tag)
        {
        case LatticeTag::D2Q9:
            fresh_node_refill_kernel<core::lattice::D2Q9><<<blocks, kThreads, 0, stream>>>(
                d_fresh_nodes, num_fresh, d_flags, d_pdfs, d_macro, nx, ny, nz, N_stride, per_x,
                per_y, per_z, parity);
            break;
        case LatticeTag::D3Q19:
            fresh_node_refill_kernel<core::lattice::D3Q19><<<blocks, kThreads, 0, stream>>>(
                d_fresh_nodes, num_fresh, d_flags, d_pdfs, d_macro, nx, ny, nz, N_stride, per_x,
                per_y, per_z, parity);
            break;
        case LatticeTag::D3Q27:
            fresh_node_refill_kernel<core::lattice::D3Q27><<<blocks, kThreads, 0, stream>>>(
                d_fresh_nodes, num_fresh, d_flags, d_pdfs, d_macro, nx, ny, nz, N_stride, per_x,
                per_y, per_z, parity);
            break;
        default:
            throw std::invalid_argument("launch_gpu_fresh_node_refill: unsupported lattice");
        }
        check_ibm_launch("fresh_node_refill");
    }

} // namespace opencal::backend

#endif // OPENCAL_ENABLE_CUDA
