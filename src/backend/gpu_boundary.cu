// ============================================================================
//  gpu_boundary.cu — GPU boundary condition kernels
// ============================================================================

#ifdef OPENCAL_ENABLE_CUDA

#include <OpenCAL/backend/gpu_boundary.cuh>
#include <OpenCAL/backend/gpu_memory.hpp>
#include <OpenCAL/boundaries/pdf/wall/bounce_back_op.hpp>
#include <OpenCAL/boundaries/pdf/wall/moving_wall_op.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/core/lattice_index.hpp>
#include <OpenCAL/core/lattice_slot.hpp>

namespace opencal::backend
{

    // ============================================================================
    //  wall_neighbour — 壁面扫部按块拓扑取邻居
    // ============================================================================
    //
    //  与宿主 GridGeometry::neighbor_index 共用 core::lattice_neighbor_index：
    //  周期轴越界时回绕，非周期轴越界时视为没有邻居。不能用 idx + gather_offset
    //  直接加，否则 x 边缘的斜向会落到相邻行的错误节点。

    template <typename Lattice>
    __device__ __forceinline__ bool wall_neighbour(core::Index idx, int i,
                                                   const GpuWallTopology &topology,
                                                   core::Index &neighbour)
    {
        const int nx = static_cast<int>(topology.nx);
        const int ny = static_cast<int>(topology.ny);
        const int nz = static_cast<int>(topology.nz);
        const core::LatticeIndex cell = core::lattice_coords_from_flat(idx, nx, ny);
        const core::LatticeIndex step{Lattice::c_at(i, 0), Lattice::c_at(i, 1),
                                      Lattice::D == 3 ? Lattice::c_at(i, 2) : 0};

        core::Index flat = 0;
        if (!core::lattice_neighbor_index(cell, step, nx, ny, nz, topology.per_x, topology.per_y,
                                          Lattice::D == 3 && topology.per_z, flat))
            return false;
        neighbour = flat;
        return neighbour < topology.nx * topology.ny * topology.nz;
    }

    // ============================================================================
    //  launch_bounce_back_kernel  — half-way bounce-back
    // ============================================================================
    //
    //  For each wall node, find FLUID neighbours and set:
    //    f_i(wall) = f_opp[i](fluid_neighbour)

    template <typename Lattice>
    __global__ void launch_bounce_back_kernel(core::real_t *d_pdfs, const uint8_t *d_flag,
                                              const core::Index *d_wall_nodes, core::Index N_wall,
                                              core::Index N_total, GpuWallTopology topology,
                                              int parity)
    {
        int t = blockIdx.x * blockDim.x + threadIdx.x;
        if (t >= N_wall)
            return;

        core::Index idx = d_wall_nodes[t];
        // Boundaries write to current parity (same as CPU bounce-back semantics)

#pragma unroll
        for (int i = 0; i < Lattice::Q; ++i)
        {
            core::Index nei = 0;
            if (!wall_neighbour<Lattice>(idx, i, topology, nei))
                continue;
            if (nei >= N_total)
                continue;
            if (d_flag[nei] != static_cast<uint8_t>(NodeFlag::FLUID))
                continue;
            const int slot_opp = core::pdf_slot<Lattice>(Lattice::opp_at(i), parity);
            const int slot_i = core::pdf_slot<Lattice>(i, parity);
            core::real_t f_opp = d_pdfs[static_cast<std::size_t>(slot_opp) * N_total +
                                        static_cast<std::size_t>(nei)];
            // 与 CPU 端共用 BounceBackOp 计算方向反弹。
            d_pdfs[static_cast<std::size_t>(slot_i) * N_total + static_cast<std::size_t>(idx)] =
                opencal::boundaries::pdf::wall::BounceBackOp<Lattice>{}.apply(i, f_opp);
        }
    }

    // ============================================================================
    //  launch_periodic_kernel
    // ============================================================================
    //
    //  Copies PDF from one side of the domain to the opposite side.
    //  d_src_map / d_dst_map are pairs of (src_idx, dst_idx) for the periodic boundary.

    template <typename Lattice>
    __global__ void launch_periodic_kernel(
        core::real_t *d_pdfs,
        const core::Index *d_pair_map, // interleaved: [source0, destination0, ...]
        core::Index N_pairs, core::Index N_total, int parity)
    {
        int t = blockIdx.x * blockDim.x + threadIdx.x;
        if (t >= N_pairs)
            return;

        core::Index source_node = d_pair_map[2 * t];
        core::Index destination_node = d_pair_map[2 * t + 1];
        // Boundaries write to current parity (same as CPU bounce-back semantics)

#pragma unroll
        for (int q = 0; q < Lattice::Q; ++q)
        {
            const int slot = core::pdf_slot<Lattice>(q, parity);
            const std::size_t base = static_cast<std::size_t>(slot) * N_total;
            core::real_t val = d_pdfs[base + static_cast<std::size_t>(source_node)];
            d_pdfs[base + static_cast<std::size_t>(destination_node)] = val;
        }
    }

    // ============================================================================
    //  launch_moving_wall_kernel
    // ============================================================================
    //
    //  Sets f_i(wall) = f_opp[i](fluid) + 2 * w_i * rho * (c_i · u_w) / cs^2
    //  where rho is read from the FLUID neighbour's density (d_macro).

    template <typename Lattice>
    __global__ void launch_moving_wall_kernel(core::real_t *d_pdfs, const core::real_t *d_macro,
                                              const uint8_t *d_flag,
                                              const core::Index *d_wall_nodes, core::Index N_wall,
                                              core::Index N_total,
                                              core::Vector<core::real_t, 3> wall_u,
                                              GpuWallTopology topology, int parity)
    {
        // Defensive: bail if essential pointers are null (should never happen).
        if (d_pdfs == nullptr || d_macro == nullptr || d_flag == nullptr || d_wall_nodes == nullptr)
            return;

        int t = blockIdx.x * blockDim.x + threadIdx.x;
        if (t >= N_wall)
            return;

        core::Index idx = d_wall_nodes[t];
        constexpr int Q = Lattice::Q;

#pragma unroll
        for (int i = 0; i < Q; ++i)
        {
            core::Index nei = 0;
            if (!wall_neighbour<Lattice>(idx, i, topology, nei))
                continue;
            if (nei >= N_total)
                continue;
            if (d_flag[nei] != static_cast<uint8_t>(NodeFlag::FLUID))
                continue;

            int opp = Lattice::opp_at(i);
            std::size_t nei_sz = static_cast<std::size_t>(nei);
            const int slot_opp = core::pdf_slot<Lattice>(opp, parity);
            const int slot_i = core::pdf_slot<Lattice>(i, parity);

            core::real_t f_opp = d_pdfs[static_cast<std::size_t>(slot_opp) * N_total + nei_sz];
            core::real_t rho = d_macro[nei_sz];

            // 与 CPU 端共用 MovingWallOp 计算移动壁面反射。
            opencal::boundaries::pdf::wall::MovingWallOp<Lattice> op;
            op.wall_u[0] = wall_u[0];
            op.wall_u[1] = wall_u[1];
            op.wall_u[2] = wall_u[2];

            d_pdfs[static_cast<std::size_t>(slot_i) * N_total + static_cast<std::size_t>(idx)] =
                op.apply(i, f_opp, rho);
        }
    }

    // ============================================================================
    //  launch_zero_gradient_kernel
    // ============================================================================
    //
    //  f_i(node) = f_i(donor)，donor 是沿面法向退一个节点、并夹在域内的那个格子。
    //  与宿主 ZeroGradientOutlet 逐行同义：整条分布直接抄，不做方向筛选。

    template <typename Lattice>
    __global__ void launch_zero_gradient_kernel(core::real_t *d_pdfs, const core::Index *d_nodes,
                                                core::Index N_nodes, core::Index N_total,
                                                const DeviceZeroGradientParams *params, int parity)
    {
        int t = blockIdx.x * blockDim.x + threadIdx.x;
        if (t >= N_nodes)
            return;

        const core::Index idx = d_nodes[t];
        const core::Index nx = params->nx;
        const core::Index ny = params->ny;

        // 平面索引 -> 坐标 -> 夹紧 -> 平面索引，与宿主用同一套换算。
        const core::Index z = idx / (nx * ny);
        const core::Index y = (idx / nx) % ny;
        const core::Index x = idx % nx;

        auto clamp_axis = [](core::Index v, core::Index n, int dir) -> core::Index
        {
            const long long shifted = static_cast<long long>(v) + dir;
            if (shifted < 0)
                return 0;
            if (shifted > static_cast<long long>(n) - 1)
                return static_cast<core::Index>(n) - 1;
            return static_cast<core::Index>(shifted);
        };

        const core::Index donor = clamp_axis(x, nx, params->direction.x) +
                                  clamp_axis(y, ny, params->direction.y) * nx +
                                  clamp_axis(z, N_total / (nx * ny), params->direction.z) * nx * ny;

        for (int i = 0; i < Lattice::Q; ++i)
        {
            const int slot = core::pdf_slot<Lattice>(i, parity);
            const std::size_t base = static_cast<std::size_t>(slot) * N_total;
            d_pdfs[base + idx] = d_pdfs[base + donor];
        }
    }

    // ── Explicit instantiations ────────────────────────────────────────────────

    template __global__ void launch_bounce_back_kernel<core::lattice::D2Q9>(
        core::real_t *, const uint8_t *, const core::Index *, core::Index, core::Index,
        GpuWallTopology, int);
    template __global__ void launch_bounce_back_kernel<core::lattice::D3Q19>(
        core::real_t *, const uint8_t *, const core::Index *, core::Index, core::Index,
        GpuWallTopology, int);
    template __global__ void launch_bounce_back_kernel<core::lattice::D3Q27>(
        core::real_t *, const uint8_t *, const core::Index *, core::Index, core::Index,
        GpuWallTopology, int);

    template __global__ void launch_moving_wall_kernel<core::lattice::D2Q9>(
        core::real_t *, const core::real_t *, const uint8_t *, const core::Index *, core::Index,
        core::Index, core::Vector<core::real_t, 3>, GpuWallTopology, int);
    template __global__ void launch_moving_wall_kernel<core::lattice::D3Q19>(
        core::real_t *, const core::real_t *, const uint8_t *, const core::Index *, core::Index,
        core::Index, core::Vector<core::real_t, 3>, GpuWallTopology, int);
    template __global__ void launch_moving_wall_kernel<core::lattice::D3Q27>(
        core::real_t *, const core::real_t *, const uint8_t *, const core::Index *, core::Index,
        core::Index, core::Vector<core::real_t, 3>, GpuWallTopology, int);

    template __global__ void launch_periodic_kernel<core::lattice::D2Q9>(core::real_t *,
                                                                         const core::Index *,
                                                                         core::Index, core::Index,
                                                                         int);
    template __global__ void launch_periodic_kernel<core::lattice::D3Q19>(core::real_t *,
                                                                          const core::Index *,
                                                                          core::Index, core::Index,
                                                                          int);
    template __global__ void launch_periodic_kernel<core::lattice::D3Q27>(core::real_t *,
                                                                          const core::Index *,
                                                                          core::Index, core::Index,
                                                                          int);

    template __global__ void launch_zero_gradient_kernel<core::lattice::D2Q9>(
        core::real_t *, const core::Index *, core::Index, core::Index,
        const DeviceZeroGradientParams *, int);
    template __global__ void launch_zero_gradient_kernel<core::lattice::D3Q19>(
        core::real_t *, const core::Index *, core::Index, core::Index,
        const DeviceZeroGradientParams *, int);
    template __global__ void launch_zero_gradient_kernel<core::lattice::D3Q27>(
        core::real_t *, const core::Index *, core::Index, core::Index,
        const DeviceZeroGradientParams *, int);

} // namespace opencal::backend

#endif // OPENCAL_ENABLE_CUDA
