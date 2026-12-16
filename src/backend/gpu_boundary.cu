// ============================================================================
//  gpu_boundary.cu — GPU boundary condition kernels
// ============================================================================

#ifdef OPENCAL_ENABLE_CUDA

#include <OpenCAL/backend/gpu_boundary.cuh>
#include <OpenCAL/backend/gpu_memory.hpp>
#include <OpenCAL/boundaries/pdf/wall/bounce_back_op.hpp>
#include <OpenCAL/boundaries/pdf/wall/moving_wall_op.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/io/logger.hpp>

namespace opencal::backend {

// ============================================================================
//  launch_bounce_back_kernel  — half-way bounce-back
// ============================================================================
//
//  For each wall node, find FLUID neighbours and set:
//    f_i(wall) = f_opp[i](fluid_neighbour)

template <typename Lattice>
__global__ void launch_bounce_back_kernel(
    core::real_t*       d_pdfs,
    const uint8_t*      d_flag,
    const core::Index*  d_wall_nodes,
    core::Index         N_wall,
    core::Index         N_total,
    int                 parity)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= N_wall) return;



    core::Index idx = d_wall_nodes[t];
    // Boundaries write to current parity (same as CPU bounce-back semantics)

    #pragma unroll
    for (int i = 0; i < Lattice::Q; ++i) {
        core::Index goff = d_gather_offset<Lattice>(i);
        core::Index nei = idx - goff;  // +c_i direction for boundary lookup
        if (nei >= N_total) continue;  // unsigned: nei < 0 is always false
        if (d_flag[nei] != static_cast<uint8_t>(NodeFlag::FLUID)) continue;
        std::size_t base = static_cast<std::size_t>(parity) * Lattice::Q * N_total;
        core::real_t f_opp = d_pdfs[base
                                  + static_cast<std::size_t>(Lattice::opp_at(i)) * N_total
                                  + static_cast<std::size_t>(nei)];
        // Use shared BounceBackOp for per-direction math (Phase 1)
        d_pdfs[base
               + static_cast<std::size_t>(i) * N_total
               + static_cast<std::size_t>(idx)] =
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
    core::real_t*       d_pdfs,
    const core::Index*  d_src_dst_map,  // interleaved: [src0, dst0, src1, dst1, ...]
    core::Index         N_pairs,
    core::Index         N_total,
    int                 parity)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= N_pairs) return;

    core::Index src = d_src_dst_map[2 * t];
    core::Index dst = d_src_dst_map[2 * t + 1];
    // Boundaries write to current parity (same as CPU bounce-back semantics)

    #pragma unroll
    for (int q = 0; q < Lattice::Q; ++q) {
        std::size_t base = static_cast<std::size_t>(parity) * Lattice::Q * N_total;
        core::real_t val = d_pdfs[base
                                  + static_cast<std::size_t>(q) * N_total
                                  + static_cast<std::size_t>(src)];
        d_pdfs[base
               + static_cast<std::size_t>(q) * N_total
               + static_cast<std::size_t>(dst)] = val;
    }
}

// ============================================================================
//  launch_moving_wall_kernel
// ============================================================================
//
//  Sets f_i(wall) = f_opp[i](fluid) + 2 * w_i * rho * (c_i · u_w) / cs^2
//  where rho is read from the FLUID neighbour's density (d_macro).

template <typename Lattice>
__global__ void launch_moving_wall_kernel(
    core::real_t*       d_pdfs,
    const core::real_t* d_macro,
    const uint8_t*      d_flag,
    const core::Index*  d_wall_nodes,
    core::Index         N_wall,
    core::Index         N_total,
    core::Vector<core::real_t, 3> wall_u,
    int                 parity)
{
    // Defensive: bail if essential pointers are null (should never happen).
    if (d_pdfs == nullptr || d_macro == nullptr || d_flag == nullptr ||
        d_wall_nodes == nullptr)
        return;

    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= N_wall) return;



    core::Index idx = d_wall_nodes[t];
    constexpr int Q = Lattice::Q;
    constexpr int D = Lattice::D;
    std::size_t base = static_cast<std::size_t>(parity) * Q * N_total;

    #pragma unroll
    for (int i = 0; i < Q; ++i) {
        core::Index goff = d_gather_offset<Lattice>(i);
        core::Index nei = idx - goff;
        if (nei >= N_total) continue;
        if (d_flag[nei] != static_cast<uint8_t>(NodeFlag::FLUID)) continue;

        int opp = Lattice::opp_at(i);
        std::size_t nei_sz = static_cast<std::size_t>(nei);

        core::real_t f_opp = d_pdfs[base
                                  + static_cast<std::size_t>(opp) * N_total + nei_sz];
        core::real_t rho = d_macro[nei_sz];

        // Use shared MovingWallOp for per-direction math (Phase 1)
        opencal::boundaries::pdf::wall::MovingWallOp<Lattice> op;
        op.wall_u[0] = wall_u[0];
        op.wall_u[1] = wall_u[1];
        op.wall_u[2] = wall_u[2];

        d_pdfs[base + static_cast<std::size_t>(i) * N_total + static_cast<std::size_t>(idx)]
            = op.apply(i, f_opp, rho);
    }
}

// ============================================================================
//  launch_zero_gradient_kernel
// ============================================================================
//
//  f_i(node) = f_i(donor)，donor 是沿面法向退一个节点、并夹在域内的那个格子。
//  与宿主 ZeroGradientOutlet 逐行同义：整条分布直接抄，不做方向筛选。

template <typename Lattice>
__global__ void launch_zero_gradient_kernel(
    core::real_t*                     d_pdfs,
    const core::Index*                d_nodes,
    core::Index                       N_nodes,
    core::Index                       N_total,
    const DeviceZeroGradientParams*   params,
    int                               parity)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= N_nodes) return;

    const core::Index idx = d_nodes[t];
    const core::Index nx = params->nx;
    const core::Index ny = params->ny;

    // 平面索引 -> 坐标 -> 夹紧 -> 平面索引，与宿主用同一套换算。
    const core::Index z = idx / (nx * ny);
    const core::Index y = (idx / nx) % ny;
    const core::Index x = idx % nx;

    auto clamp_axis = [](core::Index v, core::Index n, int dir) -> core::Index {
        const long long shifted = static_cast<long long>(v) + dir;
        if (shifted < 0) return 0;
        if (shifted > static_cast<long long>(n) - 1)
            return static_cast<core::Index>(n) - 1;
        return static_cast<core::Index>(shifted);
    };

    const core::Index donor = clamp_axis(x, nx, params->dir_x) +
                              clamp_axis(y, ny, params->dir_y) * nx +
                              clamp_axis(z, N_total / (nx * ny), params->dir_z) * nx * ny;

    const std::size_t base = static_cast<std::size_t>(parity) * Lattice::Q * N_total;
    for (int i = 0; i < Lattice::Q; ++i) {
        d_pdfs[base + static_cast<std::size_t>(i) * N_total + idx] =
            d_pdfs[base + static_cast<std::size_t>(i) * N_total + donor];
    }
}

// ============================================================================
//  launch_gpu_boundary — host-callable boundary dispatch
// ============================================================================

void launch_gpu_boundary(
    LatticeTag             lattice_tag,
    const GpuBoundaryInfo& info,
    core::real_t*          d_pdfs,
    core::real_t*          d_macro,
    const uint8_t*         d_flags,
    core::Index            N_total,
    int                    parity,
    cudaStream_t           stream)
{
    if (info.N_indices == 0) return;

    // Adaptive thread count (P3): 128 for D2Q9, 256 for D3Q19/D3Q27.
    int threads = 256; // TODO: restore D2Q9→128
    int blocks = (static_cast<int>(info.N_indices) + threads - 1) / threads;

    auto* d_wall = info.d_indices;

    // Dispatch on lattice tag + boundary kind
    if (info.kind == "BounceBack") {
        switch (lattice_tag) {
            case LatticeTag::D2Q9:
                launch_bounce_back_kernel<core::lattice::D2Q9>
                    <<<blocks, threads, 0, stream>>>(
                        d_pdfs, d_flags, d_wall, info.N_indices, N_total, parity);
                break;
            case LatticeTag::D3Q19:
                launch_bounce_back_kernel<core::lattice::D3Q19>
                    <<<blocks, threads, 0, stream>>>(
                        d_pdfs, d_flags, d_wall, info.N_indices, N_total, parity);
                break;
            case LatticeTag::D3Q27:
                launch_bounce_back_kernel<core::lattice::D3Q27>
                    <<<blocks, threads, 0, stream>>>(
                        d_pdfs, d_flags, d_wall, info.N_indices, N_total, parity);
                break;
            default:
                OPENCAL_WARN("launch_gpu_boundary: BounceBack not supported for "
                             "lattice tag=", static_cast<int>(lattice_tag),
                             ". Boundary skipped.");
                break;
        }
    } else if (info.kind == "MovingWall") {
        switch (lattice_tag) {
            case LatticeTag::D2Q9:
                launch_moving_wall_kernel<core::lattice::D2Q9>
                    <<<blocks, threads, 0, stream>>>(
                        d_pdfs, d_macro, d_flags, d_wall, info.N_indices, N_total, info.wall_velocity, parity);
                break;
            case LatticeTag::D3Q19:
                launch_moving_wall_kernel<core::lattice::D3Q19>
                    <<<blocks, threads, 0, stream>>>(
                        d_pdfs, d_macro, d_flags, d_wall, info.N_indices, N_total, info.wall_velocity, parity);
                break;
            case LatticeTag::D3Q27:
                launch_moving_wall_kernel<core::lattice::D3Q27>
                    <<<blocks, threads, 0, stream>>>(
                        d_pdfs, d_macro, d_flags, d_wall, info.N_indices, N_total, info.wall_velocity, parity);
                break;
            default:
                OPENCAL_WARN("launch_gpu_boundary: MovingWall not supported for "
                             "lattice tag=", static_cast<int>(lattice_tag),
                             ". Boundary skipped.");
                break;
        }
    } else if (info.kind == "Periodic") {
        switch (lattice_tag) {
            case LatticeTag::D2Q9:
                launch_periodic_kernel<core::lattice::D2Q9>
                    <<<blocks, threads, 0, stream>>>(
                        d_pdfs, info.d_indices, info.N_indices / 2, N_total, parity);
                break;
            case LatticeTag::D3Q19:
                launch_periodic_kernel<core::lattice::D3Q19>
                    <<<blocks, threads, 0, stream>>>(
                        d_pdfs, info.d_indices, info.N_indices / 2, N_total, parity);
                break;
            case LatticeTag::D3Q27:
                launch_periodic_kernel<core::lattice::D3Q27>
                    <<<blocks, threads, 0, stream>>>(
                        d_pdfs, info.d_indices, info.N_indices / 2, N_total, parity);
                break;
            default:
                OPENCAL_WARN("launch_gpu_boundary: Periodic not supported for "
                             "lattice tag=", static_cast<int>(lattice_tag),
                             ". Boundary skipped.");
                break;
        }
    } else {
        // Other boundary types (VelocityInlet, ConvectiveOutflow, etc.)
        // are handled on CPU; the GPU launcher is not invoked for them.
        // This is expected — log at DEBUG level so it's visible in trace mode.
        OPENCAL_DEBUG("launch_gpu_boundary: kind='", info.kind,
                      "' is CPU-handled, GPU boundary launcher skipped.");
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        OPENCAL_ERROR("launch_gpu_boundary(", info.kind, ") failed: ", cudaGetErrorString(err));
    }
}

// ── Explicit instantiations ────────────────────────────────────────────────

template __global__ void launch_bounce_back_kernel<core::lattice::D2Q9>(
    core::real_t*, const uint8_t*, const core::Index*, core::Index, core::Index, int);
template __global__ void launch_bounce_back_kernel<core::lattice::D3Q19>(
    core::real_t*, const uint8_t*, const core::Index*, core::Index, core::Index, int);
template __global__ void launch_bounce_back_kernel<core::lattice::D3Q27>(
    core::real_t*, const uint8_t*, const core::Index*, core::Index, core::Index, int);

template __global__ void launch_moving_wall_kernel<core::lattice::D2Q9>(
    core::real_t*, const core::real_t*, const uint8_t*, const core::Index*,
    core::Index, core::Index, core::Vector<core::real_t, 3>, int);
template __global__ void launch_moving_wall_kernel<core::lattice::D3Q19>(
    core::real_t*, const core::real_t*, const uint8_t*, const core::Index*,
    core::Index, core::Index, core::Vector<core::real_t, 3>, int);
template __global__ void launch_moving_wall_kernel<core::lattice::D3Q27>(
    core::real_t*, const core::real_t*, const uint8_t*, const core::Index*,
    core::Index, core::Index, core::Vector<core::real_t, 3>, int);

template __global__ void launch_periodic_kernel<core::lattice::D2Q9>(
    core::real_t*, const core::Index*, core::Index, core::Index, int);
template __global__ void launch_periodic_kernel<core::lattice::D3Q19>(
    core::real_t*, const core::Index*, core::Index, core::Index, int);
template __global__ void launch_periodic_kernel<core::lattice::D3Q27>(
    core::real_t*, const core::Index*, core::Index, core::Index, int);

template __global__ void launch_zero_gradient_kernel<core::lattice::D2Q9>(
    core::real_t*, const core::Index*, core::Index, core::Index,
    const DeviceZeroGradientParams*, int);
template __global__ void launch_zero_gradient_kernel<core::lattice::D3Q19>(
    core::real_t*, const core::Index*, core::Index, core::Index,
    const DeviceZeroGradientParams*, int);
template __global__ void launch_zero_gradient_kernel<core::lattice::D3Q27>(
    core::real_t*, const core::Index*, core::Index, core::Index,
    const DeviceZeroGradientParams*, int);

} // namespace opencal::backend

#endif // OPENCAL_ENABLE_CUDA
