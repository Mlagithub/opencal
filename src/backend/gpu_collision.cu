// ============================================================================
//  gpu_collision.cu — Generic collision kernel + GPU dispatch
// ============================================================================
//  使用 dynamics/relaxation/ 中共享的 __host__ __device__ RelaxOp 仿函数，
//  以及设备可访问的 Lattice::c_at/w_at/opp_at。

#include <OpenCAL/backend/gpu_collision.cuh>
#include <OpenCAL/backend/gpu_collision_registry.hpp>

#ifdef OPENCAL_ENABLE_CUDA

#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/constants.hpp>
#include <OpenCAL/core/enums.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/core/lattice/D2Q5.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/core/lattice/D3Q7.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/core/lattice_index.hpp>
#include <OpenCAL/core/lattice_slot.hpp>
#include <OpenCAL/core/run_status.hpp>
#include <OpenCAL/core/stability_mask.hpp>
#include <OpenCAL/dynamics/collision/pdf/bgk_collision.hpp>
#include <OpenCAL/dynamics/collision/pdf/regularized_collision.hpp>
#include <OpenCAL/dynamics/collision_rules.hpp>
#include <OpenCAL/dynamics/combinator/add_sgs.hpp>
#include <OpenCAL/dynamics/combinator/add_source.hpp>
#include <OpenCAL/dynamics/combinator/lift_to_moment_space.hpp>
#include <OpenCAL/dynamics/force/guo_force.hpp>
#include <OpenCAL/dynamics/sgs/smagorinsky_sgs.hpp>
#include <OpenCAL/dynamics/sgs/wale_sgs.hpp>
#include <OpenCAL/dynamics/transform/central_moment_transform.hpp>
#include <OpenCAL/dynamics/transform/cumulant_transform.hpp>
#include <OpenCAL/dynamics/transform/mrt_transform.hpp>
#include <OpenCAL/dynamics/transform/trt_transform.hpp>
#include <OpenCAL/io/logger.hpp>

#include <stdexcept>

namespace opencal::backend
{

    using namespace opencal::dynamics;

    // ============================================================================
    //  launch_composed_collision_kernel — combinator GPU kernel
    // ============================================================================
    //
    //  与 launch_generic_collision_kernel 的区别:
    //    - 使用统一 6 参数签名调用组合子: collision(f_in, rho, u, force, d_params, f_out)
    //    - Guo 力偏移由 AddSource 组合子内部处理 (而非 kernel 硬编码)
    //    - 不使用 CollisionParamExtractor; 参数查询通过组合子的静态方法
    // ============================================================================

    template <typename Lattice, typename ComposedCollision>
    __global__ void
#ifdef __CUDACC__
        __launch_bounds__(256, 2)
#endif
            launch_composed_collision_kernel(core::real_t *d_pdfs, core::real_t *d_macro,
                                             const core::real_t *d_force, const void *d_params,
                                             uint64_t *d_global_err_mask,
                                             const core::Index *d_indices, core::Index N_nodes,
                                             core::Index N_stride, int parity)
    {
        int tid = blockIdx.x * blockDim.x + threadIdx.x;
        if (tid >= N_nodes)
            return;

        core::Index idx = d_indices[tid];
        constexpr int Q = Lattice::Q;
        constexpr int D = Lattice::D;
        int next_parity = 1 - parity;

        // ── STREAMED INPUTS (own node, next-parity slots) ──
        // The in-place streaming pass already wrote this node's streamed values
        // into the next-parity slots; the kernel only reads and writes the node's
        // own slots, so no neighbour geometry or second buffer is involved.
        core::real_t f_in[Q];
#pragma unroll
        for (int i = 0; i < Q; ++i)
        {
            const int slot = core::pdf_slot<Lattice>(i, next_parity);
            f_in[i] = d_pdfs[static_cast<std::size_t>(slot) * N_stride + idx];
        }

        // ── Macroscopic ──
        core::real_t rho = 0;
        core::Vector<core::real_t, D> u{};
#pragma unroll
        for (int i = 0; i < Q; ++i)
        {
            core::real_t fi = f_in[i];
            rho += fi;
#pragma unroll
            for (int d = 0; d < D; ++d)
                u[d] += fi * static_cast<core::real_t>(Lattice::c_at(i, d));
        }
#pragma unroll
        for (int d = 0; d < D; ++d)
            u[d] /= rho;

        // ── Stability guard ──
        const uint64_t err = core::stability_mask(rho, u.norm_sq(), Lattice::cs_sq);

        uint32_t err_lo = static_cast<uint32_t>(err & 0xFFFFFFFFULL);
        uint32_t err_hi = static_cast<uint32_t>(err >> 32);

        unsigned active_mask = __activemask();
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
        {
            err_lo |= __shfl_down_sync(active_mask, err_lo, offset);
            err_hi |= __shfl_down_sync(active_mask, err_hi, offset);
        }
        if ((threadIdx.x & 31) == 0)
        {
            uint64_t warp_err = (static_cast<uint64_t>(err_hi) << 32) | err_lo;
            atomicOr(d_global_err_mask, warp_err);
        }

        // ── Force (SoA: d_force[d * N_stride + idx]) ──
        core::real_t force[D] = {0};
        if constexpr (ComposedCollision::has_force)
        {
            if (d_force != nullptr)
            {
#pragma unroll
                for (int d = 0; d < D; ++d)
                    force[d] = d_force[d * N_stride + idx];
            }
            else
            {
                auto bf = ComposedCollision::get_body_force(d_params);
#pragma unroll
                for (int d = 0; d < D; ++d)
                    force[d] = bf[d];
            }
        }
        else
        {
            // 即使 has_force=false, 也传递 force={0} 给 combinator (统一签名)
            (void)d_force; // suppress unused warning
        }

        // ── Collision (统一 6 参数) ──
        ComposedCollision collision{};
        core::real_t u_collide[D];
#pragma unroll
        for (int d = 0; d < D; ++d)
            u_collide[d] = u[d];
        core::real_t f_out[Q];
        collision(f_in, rho, u_collide, force, d_params, f_out);

        // ── Write MacroView (SoA: component * N_stride + idx) ──
        // Match CPU's gather_then_collapse: u_phy = u + force / (2 * rho)
        d_macro[0 * N_stride + idx] = rho;
#pragma unroll
        for (int d = 0; d < D; ++d)
            d_macro[(1 + d) * N_stride + idx] = u[d] + force[d] / (2.0 * rho);

        // ── SCATTER (same slots the streamed inputs occupied) ──
#pragma unroll
        for (int i = 0; i < Q; ++i)
        {
            const int slot = core::pdf_slot<Lattice>(i, next_parity);
            d_pdfs[static_cast<std::size_t>(slot) * N_stride + idx] = f_out[i];
        }
    }

    // ============================================================================
    //  launch_pdf_stream_kernel — in-place AA-pattern streaming
    // ============================================================================

    template <typename Lattice>
    __global__ void launch_pdf_stream_kernel(core::real_t *d_pdfs, core::Index N_total,
                                             GpuStreamConfig config, int parity, int stream_phase)
    {
        const core::Index y = static_cast<core::Index>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (y >= N_total)
            return;

        constexpr int Q = Lattice::Q;
        constexpr int D = Lattice::D;
        const bool inner_phase = stream_phase == 0;
        const core::Index stride = config.pdf_stride > 0 ? config.pdf_stride : N_total;

        // Implicit-offset fast path: interior fluid nodes whose active links are
        // all in-bounds InnerSwap avoid the 100-140 B/cell AoS LinkTable read
        // entirely, reading only a 1-byte mask (L1/L2 cached).
        if (inner_phase && config.inner_fast_mask != nullptr && config.inner_fast_mask[y] != 0)
        {
            const std::ptrdiff_t nx = static_cast<std::ptrdiff_t>(config.transform.nx);
            const std::ptrdiff_t ny = static_cast<std::ptrdiff_t>(config.transform.ny);
#pragma unroll
            for (int q = 1; q < Q; ++q)
            {
                const int r = Lattice::opp_at(q);
                if (q >= r)
                    continue;
                const std::ptrdiff_t linear =
                    static_cast<std::ptrdiff_t>(Lattice::c_at(q, 0)) +
                    nx * (static_cast<std::ptrdiff_t>(Lattice::c_at(q, 1)) +
                          ny * (D >= 3 ? static_cast<std::ptrdiff_t>(Lattice::c_at(q, 2)) : 0));
                const core::Index x =
                    static_cast<core::Index>(static_cast<std::ptrdiff_t>(y) + linear);
                const int slot_q = core::pdf_slot<Lattice>(q, parity);
                const int slot_r = core::pdf_slot<Lattice>(r, parity);
                const std::size_t offset_y =
                    static_cast<std::size_t>(slot_q) * stride + static_cast<std::size_t>(y);
                const std::size_t offset_x =
                    static_cast<std::size_t>(slot_r) * stride + static_cast<std::size_t>(x);
                const core::real_t from_y = d_pdfs[offset_y];
                const core::real_t from_x = d_pdfs[offset_x];
                d_pdfs[offset_y] = from_x;
                d_pdfs[offset_x] = from_y;
            }
            return;
        }

        if (inner_phase && config.compact_links)
            return;

        const auto *links = static_cast<const domain::LinkTableEntry<Q> *>(config.link_table);
        const domain::LinkTableEntry<Q> &entry = links[y];

#pragma unroll
        for (int q = 1; q < Q; ++q)
        {
            const int r = Lattice::opp_at(q);
            if (q >= r)
                continue;
            const auto closure = static_cast<domain::LinkClosure>(entry.closure[q]);
            if (closure == domain::LinkClosure::Closed)
                continue;
            if (inner_phase)
            {
                if (closure != domain::LinkClosure::InnerSwap)
                    continue;
            }
            else if (closure == domain::LinkClosure::InnerSwap && config.split_phases)
            {
                continue;
            }

            const core::Index x = static_cast<core::Index>(entry.neighbor[q]);
            const int slot_q = core::pdf_slot<Lattice>(q, parity);
            const int slot_r = core::pdf_slot<Lattice>(r, parity);
            const std::size_t offset_y =
                static_cast<std::size_t>(slot_q) * stride + static_cast<std::size_t>(y);
            const std::size_t offset_x =
                static_cast<std::size_t>(slot_r) * stride + static_cast<std::size_t>(x);

            if (closure == domain::LinkClosure::InnerSwap ||
                closure == domain::LinkClosure::OuterSwap)
            {
                const core::real_t from_y = d_pdfs[offset_y];
                const core::real_t from_x = d_pdfs[offset_x];
                d_pdfs[offset_y] = from_x;
                d_pdfs[offset_x] = from_y;
            }
            else if (closure == domain::LinkClosure::WriteNeighbor)
            {
                d_pdfs[offset_x] = d_pdfs[offset_y];
            }
            else
            {
                d_pdfs[offset_y] = d_pdfs[offset_x];
            }
        }
    }

    // Sparse phase-1 streaming: launches only over nodes that have at least one
    // non-InnerSwap active edge, eliminating the full-grid LinkTable re-scan.
    template <typename Lattice>
    __global__ void launch_pdf_stream_sparse_kernel(core::real_t *d_pdfs, core::Index N_total,
                                                    GpuStreamConfig config, int parity)
    {
        const core::Index tid = static_cast<core::Index>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (tid >= config.outer_edge_count)
            return;
        const core::Index y = config.outer_edge_indices[tid];

        constexpr int Q = Lattice::Q;
        const core::Index stride = config.pdf_stride > 0 ? config.pdf_stride : N_total;
        const auto *links = static_cast<const domain::LinkTableEntry<Q> *>(config.link_table);
        const domain::LinkTableEntry<Q> &entry =
            config.compact_links ? links[static_cast<std::size_t>(config.inner_slow_count) + tid]
                                 : links[y];

#pragma unroll
        for (int q = 1; q < Q; ++q)
        {
            const int r = Lattice::opp_at(q);
            if (q >= r)
                continue;
            const auto closure = static_cast<domain::LinkClosure>(entry.closure[q]);
            if (closure == domain::LinkClosure::Closed || closure == domain::LinkClosure::InnerSwap)
                continue;

            const core::Index x = static_cast<core::Index>(entry.neighbor[q]);
            const int slot_q = core::pdf_slot<Lattice>(q, parity);
            const int slot_r = core::pdf_slot<Lattice>(r, parity);
            const std::size_t offset_y =
                static_cast<std::size_t>(slot_q) * stride + static_cast<std::size_t>(y);
            const std::size_t offset_x =
                static_cast<std::size_t>(slot_r) * stride + static_cast<std::size_t>(x);

            if (closure == domain::LinkClosure::OuterSwap)
            {
                const core::real_t from_y = d_pdfs[offset_y];
                const core::real_t from_x = d_pdfs[offset_x];
                d_pdfs[offset_y] = from_x;
                d_pdfs[offset_x] = from_y;
            }
            else if (closure == domain::LinkClosure::WriteNeighbor)
            {
                d_pdfs[offset_x] = d_pdfs[offset_y];
            }
            else
            {
                d_pdfs[offset_y] = d_pdfs[offset_x];
            }
        }
    }

    // Compact phase-0 streaming for the small subset of nodes whose InnerSwap
    // edges do not match the implicit linear stride (e.g. periodic wrap or
    // boundary-adjacent cells).  Reads compact `links[tid]`.
    template <typename Lattice>
    __global__ void launch_pdf_stream_inner_slow_kernel(core::real_t *d_pdfs, core::Index N_total,
                                                        GpuStreamConfig config, int parity)
    {
        const core::Index tid = static_cast<core::Index>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (tid >= config.inner_slow_count)
            return;
        const core::Index y = config.inner_slow_indices[tid];

        constexpr int Q = Lattice::Q;
        const core::Index stride = config.pdf_stride > 0 ? config.pdf_stride : N_total;
        const auto *links = static_cast<const domain::LinkTableEntry<Q> *>(config.link_table);
        const domain::LinkTableEntry<Q> &entry = links[tid];

#pragma unroll
        for (int q = 1; q < Q; ++q)
        {
            const int r = Lattice::opp_at(q);
            if (q >= r)
                continue;
            const auto closure = static_cast<domain::LinkClosure>(entry.closure[q]);
            if (closure != domain::LinkClosure::InnerSwap)
                continue;

            const core::Index x = static_cast<core::Index>(entry.neighbor[q]);
            const int slot_q = core::pdf_slot<Lattice>(q, parity);
            const int slot_r = core::pdf_slot<Lattice>(r, parity);
            const std::size_t offset_y =
                static_cast<std::size_t>(slot_q) * stride + static_cast<std::size_t>(y);
            const std::size_t offset_x =
                static_cast<std::size_t>(slot_r) * stride + static_cast<std::size_t>(x);
            const core::real_t from_y = d_pdfs[offset_y];
            const core::real_t from_x = d_pdfs[offset_x];
            d_pdfs[offset_y] = from_x;
            d_pdfs[offset_x] = from_y;
        }
    }

    // ============================================================================
    //  launch_gpu_collision — host-callable kernel dispatch
    // ============================================================================

    void launch_gpu_collision(LatticeTag lattice_tag, const std::string &collision_type,
                              core::real_t *d_pdfs, core::real_t *d_macro,
                              const core::real_t *d_force, const void *d_params,
                              uint64_t *d_err_mask, const core::Index *d_indices,
                              core::Index N_nodes, core::Index N_stride, int parity,
                              cudaStream_t stream)
    {
        // 在模型中自注册的 GPU 碰撞实现表里查找对应条目。查不到就报错：静默
        // 回退到 BGK 会让配置的碰撞模型在设备上变成另一种物理。
        const auto entry = find_gpu_collision(collision_type.c_str(), lattice_tag);
        ASSERT_ENSURE(entry.has_value(), ConfigValidationFailed, "Execution.Backend",
                      "no GPU collision kernel is registered for '" + collision_type + "' on " +
                          std::string(lattice_name(lattice_tag)) +
                          "; use CpuSerial or CpuOmp for this collision rule");

        GpuCollisionLaunchArgs args{};
        args.d_pdfs = d_pdfs;
        args.d_macro = d_macro;
        args.d_force = d_force;
        args.d_params = d_params;
        args.d_err_mask = d_err_mask;
        args.d_indices = d_indices;
        args.N_nodes = N_nodes;
        args.N_stride = N_stride;
        args.parity = parity;
        entry->launcher(args, stream);
    }

    // ============================================================================
    //  launch_gpu_stream — host-callable in-place streaming dispatch
    // ============================================================================

    void launch_gpu_stream(LatticeTag lattice_tag, core::real_t *d_pdfs, core::Index N_total,
                           const GpuStreamConfig &config, int parity, int stream_phase,
                           cudaStream_t stream)
    {
        const int threads = 256;
        if (stream_phase == 1 && config.split_phases && config.outer_edge_indices != nullptr)
        {
            if (config.outer_edge_count == 0)
                return;
            const int blocks = static_cast<int>((config.outer_edge_count + threads - 1) / threads);
            switch (lattice_tag)
            {
            case LatticeTag::D2Q5:
                launch_pdf_stream_sparse_kernel<core::lattice::D2Q5>
                    <<<blocks, threads, 0, stream>>>(d_pdfs, N_total, config, parity);
                break;
            case LatticeTag::D3Q7:
                launch_pdf_stream_sparse_kernel<core::lattice::D3Q7>
                    <<<blocks, threads, 0, stream>>>(d_pdfs, N_total, config, parity);
                break;
            case LatticeTag::D2Q9:
                launch_pdf_stream_sparse_kernel<core::lattice::D2Q9>
                    <<<blocks, threads, 0, stream>>>(d_pdfs, N_total, config, parity);
                break;
            case LatticeTag::D3Q19:
                launch_pdf_stream_sparse_kernel<core::lattice::D3Q19>
                    <<<blocks, threads, 0, stream>>>(d_pdfs, N_total, config, parity);
                break;
            case LatticeTag::D3Q27:
                launch_pdf_stream_sparse_kernel<core::lattice::D3Q27>
                    <<<blocks, threads, 0, stream>>>(d_pdfs, N_total, config, parity);
                break;
            default:
                throw std::invalid_argument("launch_gpu_stream: unsupported lattice");
            }
            cudaError_t launch_err = cudaGetLastError();
            if (launch_err != cudaSuccess)
            {
                throw DeviceError(std::string("sparse stream kernel launch failed: ") +
                                  cudaGetErrorName(launch_err) + " — " +
                                  cudaGetErrorString(launch_err));
            }
            return;
        }

        const int blocks = static_cast<int>((N_total + threads - 1) / threads);
        switch (lattice_tag)
        {
        case LatticeTag::D2Q5:
            launch_pdf_stream_kernel<core::lattice::D2Q5>
                <<<blocks, threads, 0, stream>>>(d_pdfs, N_total, config, parity, stream_phase);
            break;
        case LatticeTag::D3Q7:
            launch_pdf_stream_kernel<core::lattice::D3Q7>
                <<<blocks, threads, 0, stream>>>(d_pdfs, N_total, config, parity, stream_phase);
            break;
        case LatticeTag::D2Q9:
            launch_pdf_stream_kernel<core::lattice::D2Q9>
                <<<blocks, threads, 0, stream>>>(d_pdfs, N_total, config, parity, stream_phase);
            break;
        case LatticeTag::D3Q19:
            launch_pdf_stream_kernel<core::lattice::D3Q19>
                <<<blocks, threads, 0, stream>>>(d_pdfs, N_total, config, parity, stream_phase);
            break;
        case LatticeTag::D3Q27:
            launch_pdf_stream_kernel<core::lattice::D3Q27>
                <<<blocks, threads, 0, stream>>>(d_pdfs, N_total, config, parity, stream_phase);
            break;
        default:
            throw std::invalid_argument("launch_gpu_stream: unsupported lattice");
        }
        cudaError_t launch_err = cudaGetLastError();
        if (launch_err != cudaSuccess)
        {
            throw DeviceError(std::string("stream kernel launch failed: ") +
                              cudaGetErrorName(launch_err) + " — " +
                              cudaGetErrorString(launch_err));
        }

        if (stream_phase == 0 && config.compact_links && config.inner_slow_indices != nullptr &&
            config.inner_slow_count > 0)
        {
            const int slow_blocks =
                static_cast<int>((config.inner_slow_count + threads - 1) / threads);
            switch (lattice_tag)
            {
            case LatticeTag::D2Q5:
                launch_pdf_stream_inner_slow_kernel<core::lattice::D2Q5>
                    <<<slow_blocks, threads, 0, stream>>>(d_pdfs, N_total, config, parity);
                break;
            case LatticeTag::D3Q7:
                launch_pdf_stream_inner_slow_kernel<core::lattice::D3Q7>
                    <<<slow_blocks, threads, 0, stream>>>(d_pdfs, N_total, config, parity);
                break;
            case LatticeTag::D2Q9:
                launch_pdf_stream_inner_slow_kernel<core::lattice::D2Q9>
                    <<<slow_blocks, threads, 0, stream>>>(d_pdfs, N_total, config, parity);
                break;
            case LatticeTag::D3Q19:
                launch_pdf_stream_inner_slow_kernel<core::lattice::D3Q19>
                    <<<slow_blocks, threads, 0, stream>>>(d_pdfs, N_total, config, parity);
                break;
            case LatticeTag::D3Q27:
                launch_pdf_stream_inner_slow_kernel<core::lattice::D3Q27>
                    <<<slow_blocks, threads, 0, stream>>>(d_pdfs, N_total, config, parity);
                break;
            default:
                throw std::invalid_argument("launch_gpu_stream: unsupported lattice");
            }
            cudaError_t slow_err = cudaGetLastError();
            if (slow_err != cudaSuccess)
            {
                throw DeviceError(std::string("inner slow stream kernel launch failed: ") +
                                  cudaGetErrorName(slow_err) + " — " +
                                  cudaGetErrorString(slow_err));
            }
        }
    }

    // ============================================================================
    //  launch_fused_aa_kernel — true 1-Pass fused pull AA-pattern kernel
    // ============================================================================
    //
    //  Zero LinkTable reads: neighbour indices derive from BlockTransform and
    //  1-byte NodeFlag/Owned bitmaps.  The kernel is a single-pass fused
    //  pull-stream + collide that reproduces the standard single-buffer
    //  convention exactly at every step (no half-step phase shift):
    //    - parity even: direction q lives in slot q; read f_q at y-c_q from
    //      slot q (bounce-back reads slot opp(q) locally); write f_out[q] to
    //      slot opp(q) (next parity 1 storage).
    //    - parity odd: direction q lives in slot opp(q); read f_q at y-c_q from
    //      slot opp(q) (bounce-back reads slot q locally); write f_out[q] to
    //      slot q (next parity 0 storage).
    //  Only local memory is written, so ghost layers filled by the standard
    //  halo exchange are read at block boundaries and multi-block runs work.

    template <typename Lattice, typename ComposedCollision>
    __global__ void
#ifdef __CUDACC__
        __launch_bounds__(256, 2)
#endif
            launch_fused_aa_kernel(core::real_t *d_pdfs, core::real_t *d_macro,
                                   const std::uint8_t *d_flags, const std::uint8_t *d_owned,
                                   const core::real_t *d_force, const void *d_params,
                                   uint64_t *d_global_err_mask,
                                   const domain::BlockTransform transform, core::Index N_stride,
                                   int parity)
    {
        const core::Index node =
            static_cast<core::Index>(blockIdx.x) * static_cast<core::Index>(blockDim.x) +
            static_cast<core::Index>(threadIdx.x);
        const core::Index n_total = static_cast<core::Index>(transform.nx) *
                                    static_cast<core::Index>(transform.ny) *
                                    static_cast<core::Index>(transform.nz);
        if (node >= n_total)
            return;
        if (d_owned != nullptr && d_owned[node] == 0)
            return;
        if (d_flags != nullptr && d_flags[node] != static_cast<std::uint8_t>(NodeFlag::FLUID))
            return;

        constexpr int Q = Lattice::Q;
        constexpr int D = Lattice::D;
        const bool is_even = (parity & 1) == 0;
        const core::LatticeIndex cell = core::lattice_coords_from_flat(
            node, static_cast<core::Index>(transform.nx), static_cast<core::Index>(transform.ny));
        const bool wrap_x = transform.wraps_within_block(0);
        const bool wrap_y = transform.wraps_within_block(1);
        const bool wrap_z = transform.wraps_within_block(2);

        core::real_t f_in[Q];
        f_in[0] = d_pdfs[node]; // rest direction lives in slot 0 at every parity
#pragma unroll
        for (int q = 1; q < Q; ++q)
        {
            const int opp = Lattice::opp_at(q);
            // Slot holding direction q at the current parity, and the local
            // slot holding the opposite direction for half-way bounce-back.
            const int cur_slot = is_even ? q : opp;
            const int bounce_slot = is_even ? opp : q;
            const core::LatticeIndex pull_step{-Lattice::c_at(q, 0),
                                               D >= 2 ? -Lattice::c_at(q, 1) : 0,
                                               D >= 3 ? -Lattice::c_at(q, 2) : 0};
            core::Index neighbor = 0;
            const bool ok = core::lattice_neighbor_index(
                cell, pull_step, static_cast<core::Index>(transform.nx),
                static_cast<core::Index>(transform.ny), static_cast<core::Index>(transform.nz),
                wrap_x, wrap_y, wrap_z, neighbor);
            if (ok && (d_flags == nullptr ||
                       d_flags[neighbor] == static_cast<std::uint8_t>(NodeFlag::FLUID)))
                f_in[q] = d_pdfs[static_cast<std::size_t>(cur_slot) * N_stride + neighbor];
            else
                f_in[q] = d_pdfs[static_cast<std::size_t>(bounce_slot) * N_stride + node];
        }

        core::real_t rho = 0;
        core::Vector<core::real_t, D> u{};
#pragma unroll
        for (int q = 0; q < Q; ++q)
        {
            const core::real_t fq = f_in[q];
            rho += fq;
#pragma unroll
            for (int d = 0; d < D; ++d)
                u[d] += fq * static_cast<core::real_t>(Lattice::c_at(q, d));
        }
#pragma unroll
        for (int d = 0; d < D; ++d)
            u[d] /= rho;

        const uint64_t err = core::stability_mask(rho, u.norm_sq(), Lattice::cs_sq);
        uint32_t err_lo = static_cast<uint32_t>(err & 0xFFFFFFFFULL);
        uint32_t err_hi = static_cast<uint32_t>(err >> 32);
        unsigned active_mask = __activemask();
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
        {
            err_lo |= __shfl_down_sync(active_mask, err_lo, offset);
            err_hi |= __shfl_down_sync(active_mask, err_hi, offset);
        }
        if ((threadIdx.x & 31) == 0 && d_global_err_mask != nullptr)
        {
            const uint64_t warp_err = (static_cast<uint64_t>(err_hi) << 32) | err_lo;
            atomicOr(d_global_err_mask, warp_err);
        }

        core::real_t force[D] = {0};
        if constexpr (ComposedCollision::has_force)
        {
            if (d_force != nullptr)
            {
#pragma unroll
                for (int d = 0; d < D; ++d)
                    force[d] = d_force[d * N_stride + node];
            }
            else
            {
                auto bf = ComposedCollision::get_body_force(d_params);
#pragma unroll
                for (int d = 0; d < D; ++d)
                    force[d] = bf[d];
            }
        }

        ComposedCollision collision{};
        core::real_t u_collide[D];
#pragma unroll
        for (int d = 0; d < D; ++d)
            u_collide[d] = u[d];
        core::real_t f_out[Q];
        collision(f_in, rho, u_collide, force, d_params, f_out);

        if (d_macro != nullptr)
        {
            d_macro[0 * N_stride + node] = rho;
#pragma unroll
            for (int d = 0; d < D; ++d)
                d_macro[(1 + d) * N_stride + node] = u[d] + force[d] / (2.0 * rho);
        }

        if (is_even)
        {
            // Next parity (1) stores direction q in slot opp(q).
#pragma unroll
            for (int q = 0; q < Q; ++q)
                d_pdfs[static_cast<std::size_t>(Lattice::opp_at(q)) * N_stride + node] = f_out[q];
        }
        else
        {
            // Next parity (0) stores direction q in slot q.
#pragma unroll
            for (int q = 0; q < Q; ++q)
                d_pdfs[static_cast<std::size_t>(q) * N_stride + node] = f_out[q];
        }
    }

    void launch_gpu_fused_aa_bgk(LatticeTag lattice_tag, core::real_t *d_pdfs,
                                 core::real_t *d_macro, const std::uint8_t *d_flags,
                                 const std::uint8_t *d_owned, const core::real_t *d_force,
                                 const void *d_params, uint64_t *d_err_mask,
                                 const domain::BlockTransform &transform, core::Index N_stride,
                                 int parity, cudaStream_t stream)
    {
        const core::Index n_total = static_cast<core::Index>(transform.nx) *
                                    static_cast<core::Index>(transform.ny) *
                                    static_cast<core::Index>(transform.nz);
        if (n_total == 0)
            return;
        constexpr int threads = 256;
        const int blocks = static_cast<int>((n_total + threads - 1) / threads);
        switch (lattice_tag)
        {
        case LatticeTag::D2Q9:
            launch_fused_aa_kernel<core::lattice::D2Q9,
                                   AddSource<BgkCollision<core::lattice::D2Q9>,
                                             GuoForce<core::lattice::D2Q9>, core::lattice::D2Q9>>
                <<<blocks, threads, 0, stream>>>(d_pdfs, d_macro, d_flags, d_owned, d_force,
                                                 d_params, d_err_mask, transform, N_stride, parity);
            break;
        case LatticeTag::D3Q19:
            launch_fused_aa_kernel<core::lattice::D3Q19,
                                   AddSource<BgkCollision<core::lattice::D3Q19>,
                                             GuoForce<core::lattice::D3Q19>, core::lattice::D3Q19>>
                <<<blocks, threads, 0, stream>>>(d_pdfs, d_macro, d_flags, d_owned, d_force,
                                                 d_params, d_err_mask, transform, N_stride, parity);
            break;
        case LatticeTag::D3Q27:
            launch_fused_aa_kernel<core::lattice::D3Q27,
                                   AddSource<BgkCollision<core::lattice::D3Q27>,
                                             GuoForce<core::lattice::D3Q27>, core::lattice::D3Q27>>
                <<<blocks, threads, 0, stream>>>(d_pdfs, d_macro, d_flags, d_owned, d_force,
                                                 d_params, d_err_mask, transform, N_stride, parity);
            break;
        default:
            throw std::invalid_argument("launch_gpu_fused_aa_bgk: unsupported lattice");
        }
        cudaError_t launch_err = cudaGetLastError();
        if (launch_err != cudaSuccess)
        {
            throw DeviceError(std::string("fused AA kernel launch failed: ") +
                              cudaGetErrorName(launch_err) + " — " +
                              cudaGetErrorString(launch_err));
        }
    }

    // ============================================================================
    //  Composed collision kernel — explicit instantiations
    // ============================================================================

#define OPENCAL_INSTANTIATE_GPU_COLLISION(lattice_type, ...)                                       \
    template __global__ void launch_composed_collision_kernel<lattice_type, __VA_ARGS__>(          \
        core::real_t *, core::real_t *, const core::real_t *, const void *, uint64_t *,            \
        const core::Index *, core::Index, core::Index, int);

    OPENCAL_GPU_COLLISION_INSTANTIATIONS(OPENCAL_INSTANTIATE_GPU_COLLISION)

#undef OPENCAL_INSTANTIATE_GPU_COLLISION

} // namespace opencal::backend

#endif // OPENCAL_ENABLE_CUDA
