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
#include <OpenCAL/dynamics/collision/pdf/bgk_collision.hpp>
#include <OpenCAL/dynamics/collision/pdf/regularized_collision.hpp>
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
                                             core::Index N_stride, int parity,
                                             GpuGatherConfig gather)
    {
        int tid = blockIdx.x * blockDim.x + threadIdx.x;
        if (tid >= N_nodes)
            return;

        core::Index idx = d_indices[tid];
        constexpr int Q = Lattice::Q;
        constexpr int D = Lattice::D;
        int next_parity = 1 - parity;

        // ── STREAMED INPUTS (single-buffer slots at next parity) ──
        core::real_t f_in[Q];
        if (!gather.fused_stream)
        {
#pragma unroll
            for (int i = 0; i < Q; ++i)
            {
                const int slot = core::pdf_slot<Lattice>(i, next_parity);
                f_in[i] = d_pdfs[static_cast<std::size_t>(slot) * N_stride + idx];
            }
        }
        else if (gather.mode == GpuGatherConfig::Offsets)
        {
            // Inner nodes: every neighbour lies in the same memory array, so the
            // pull source is a flat offset.  Read the current parity slot of the
            // source node (state before streaming), matching the in-place pass.
            const int nx = gather.transform.nx;
            const int ny = gather.transform.ny;
            const int nz = gather.transform.nz;
            (void)nz;
#pragma unroll
            for (int i = 0; i < Q; ++i)
            {
                const int slot = core::pdf_slot<Lattice>(i, parity);
                const std::ptrdiff_t offset =
                    -static_cast<std::ptrdiff_t>(Lattice::c_at(i, 0)) -
                    static_cast<std::ptrdiff_t>(Lattice::c_at(i, 1)) * nx -
                    (D == 3 ? static_cast<std::ptrdiff_t>(Lattice::c_at(i, 2)) * nx * ny : 0);
                const core::Index source =
                    static_cast<core::Index>(static_cast<std::ptrdiff_t>(idx) + offset);
                f_in[i] = d_pdfs[static_cast<std::size_t>(slot) * N_stride + source];
            }
        }
        else
        {
            // Outer nodes: resolve each neighbour with the same coordinate rules
            // as the streaming pass.  A missing/envelope neighbour keeps the
            // opposite direction at the target (half-way bounce-back); a solid or
            // boundary neighbour is read directly, which is the value the boundary
            // sweep wrote into its current parity slots.
            const domain::BlockTransform &transform = gather.transform;
            const int nx = transform.nx;
            const int ny = transform.ny;
            const int nz = transform.nz;
            const core::LatticeIndex cell = core::lattice_coords_from_flat(idx, nx, ny);
            const bool has_flags = gather.flags != nullptr;
#pragma unroll
            for (int i = 0; i < Q; ++i)
            {
                const core::LatticeIndex step{Lattice::c_at(i, 0), Lattice::c_at(i, 1),
                                              D == 3 ? Lattice::c_at(i, 2) : 0};
                // Source = target - c_i, so step the opposite direction.
                const core::LatticeIndex back{-step.x, -step.y, -step.z};
                core::Index x = 0;
                const bool found = core::lattice_neighbor_index(
                    cell, back, nx, ny, nz, transform.wraps_within_block(0),
                    transform.wraps_within_block(1), D == 3 && transform.wraps_within_block(2), x);
                bool envelope = false;
                if (found && has_flags)
                    envelope = static_cast<int>(gather.flags[x]) ==
                               static_cast<int>(NodeFlag::PHYSICAL_ENVELOPE);
                if (!found || envelope || x >= N_stride)
                {
                    const int own_slot = core::pdf_slot<Lattice>(Lattice::opp_at(i), parity);
                    f_in[i] = d_pdfs[static_cast<std::size_t>(own_slot) * N_stride + idx];
                }
                else
                {
                    const int slot = core::pdf_slot<Lattice>(i, parity);
                    f_in[i] = d_pdfs[static_cast<std::size_t>(slot) * N_stride + x];
                }
            }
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
        uint64_t err = 0;
        err |= (rho <= 0) ? GPU_ERR_NEGATIVE_DENSITY : 0;
        err |= isnan(rho) ? GPU_ERR_NAN_DENSITY : 0;
        err |= (u.norm_sq() >= Lattice::cs_sq) ? GPU_ERR_MACH_EXCEEDED : 0;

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
        core::real_t *d_out = gather.d_pdfs_out != nullptr ? gather.d_pdfs_out : d_pdfs;
#pragma unroll
        for (int i = 0; i < Q; ++i)
        {
            const int slot = core::pdf_slot<Lattice>(i, next_parity);
            d_out[static_cast<std::size_t>(slot) * N_stride + idx] = f_out[i];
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
        const domain::BlockTransform &transform = config.transform;
        const int nx = transform.nx;
        const int ny = transform.ny;
        const int nz = transform.nz;
        const core::LatticeIndex cell = core::lattice_coords_from_flat(y, nx, ny);
        const int next_parity = 1 - parity;
        const bool has_flags = config.flags != nullptr;
        const bool inner_phase = stream_phase == 0;

        auto is_inner = [&](core::Index node)
        { return config.inner_mask != nullptr && config.inner_mask[node] != 0; };
        auto is_envelope = [&](core::Index node)
        {
            return has_flags && static_cast<int>(config.flags[node]) ==
                                    static_cast<int>(NodeFlag::PHYSICAL_ENVELOPE);
        };
        auto is_fluid = [&](core::Index node)
        {
            return !has_flags ||
                   static_cast<int>(config.flags[node]) == static_cast<int>(NodeFlag::FLUID);
        };

        if (inner_phase && !is_inner(y))
            return;

#pragma unroll
        for (int q = 1; q < Q; ++q)
        {
            const int r = Lattice::opp_at(q);
            if (q >= r)
                continue;

            const core::LatticeIndex step{Lattice::c_at(q, 0), Lattice::c_at(q, 1),
                                          Lattice::D == 3 ? Lattice::c_at(q, 2) : 0};
            core::Index x = 0;
            if (!core::lattice_neighbor_index(
                    cell, step, nx, ny, nz, transform.wraps_within_block(0),
                    transform.wraps_within_block(1),
                    Lattice::D == 3 && transform.wraps_within_block(2), x))
                continue;
            if (x >= N_total)
                continue;

            const bool both_inner = is_inner(y) && is_inner(x);
            if (inner_phase)
            {
                if (!both_inner)
                    continue;
            }
            else if (both_inner)
            {
                continue;
            }

            if (is_envelope(y) || is_envelope(x))
                continue;

            const bool fluid_y = is_fluid(y);
            const bool fluid_x = is_fluid(x);
            if (!fluid_y && !fluid_x)
                continue;

            const int slot_y = core::pdf_slot<Lattice>(q, parity);
            const int slot_x = core::pdf_slot<Lattice>(r, parity);
            const int target_y = core::pdf_slot<Lattice>(r, next_parity);
            const int target_x = core::pdf_slot<Lattice>(q, next_parity);

            const core::real_t from_y = d_pdfs[static_cast<std::size_t>(slot_y) * N_total + y];
            const core::real_t from_x = d_pdfs[static_cast<std::size_t>(slot_x) * N_total + x];

            if (fluid_y && fluid_x)
            {
                d_pdfs[static_cast<std::size_t>(target_x) * N_total + x] = from_y;
                d_pdfs[static_cast<std::size_t>(target_y) * N_total + y] = from_x;
            }
            else if (fluid_x)
            {
                d_pdfs[static_cast<std::size_t>(target_x) * N_total + x] = from_y;
            }
            else
            {
                d_pdfs[static_cast<std::size_t>(target_y) * N_total + y] = from_x;
            }
        }
    }

    template <typename Lattice>
    static void launch_gpu_pdf_stream_typed(core::real_t *d_pdfs, core::Index N_total,
                                            GpuStreamConfig config, int parity,
                                            PdfStreamPhase phase, cudaStream_t stream)
    {
        const int threads = 256;
        const int blocks = static_cast<int>((N_total + threads - 1) / threads);
        const int phase_value = phase == PdfStreamPhase::InnerEdges ? 0 : 1;
        launch_pdf_stream_kernel<Lattice>
            <<<blocks, threads, 0, stream>>>(d_pdfs, N_total, config, parity, phase_value);
    }

    void launch_gpu_pdf_stream(LatticeTag tag, core::real_t *d_pdfs, core::Index N_total,
                               GpuStreamConfig config, int parity, PdfStreamPhase phase,
                               cudaStream_t stream)
    {
        switch (tag)
        {
        case LatticeTag::D2Q5:
            launch_gpu_pdf_stream_typed<core::lattice::D2Q5>(d_pdfs, N_total, config, parity, phase,
                                                             stream);
            break;
        case LatticeTag::D3Q7:
            launch_gpu_pdf_stream_typed<core::lattice::D3Q7>(d_pdfs, N_total, config, parity, phase,
                                                             stream);
            break;
        case LatticeTag::D2Q9:
            launch_gpu_pdf_stream_typed<core::lattice::D2Q9>(d_pdfs, N_total, config, parity, phase,
                                                             stream);
            break;
        case LatticeTag::D3Q19:
            launch_gpu_pdf_stream_typed<core::lattice::D3Q19>(d_pdfs, N_total, config, parity,
                                                              phase, stream);
            break;
        case LatticeTag::D3Q27:
            launch_gpu_pdf_stream_typed<core::lattice::D3Q27>(d_pdfs, N_total, config, parity,
                                                              phase, stream);
            break;
        default:
            break;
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
                              GpuGatherConfig gather, cudaStream_t stream)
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
        args.gather = gather;
        entry->launcher(args, stream);
    }

    // ============================================================================
    //  Composed collision kernel — explicit instantiations
    // ============================================================================

    // BgkCollision (all lattice sizes)
    template __global__ void launch_composed_collision_kernel<
        core::lattice::D2Q5, opencal::dynamics::BgkCollision<core::lattice::D2Q5>>(
        core::real_t *, core::real_t *, const core::real_t *, const void *, uint64_t *,
        const core::Index *, core::Index, core::Index, int, GpuGatherConfig);
    template __global__ void launch_composed_collision_kernel<
        core::lattice::D3Q7, opencal::dynamics::BgkCollision<core::lattice::D3Q7>>(
        core::real_t *, core::real_t *, const core::real_t *, const void *, uint64_t *,
        const core::Index *, core::Index, core::Index, int, GpuGatherConfig);
    template __global__ void launch_composed_collision_kernel<
        core::lattice::D2Q9, opencal::dynamics::BgkCollision<core::lattice::D2Q9>>(
        core::real_t *, core::real_t *, const core::real_t *, const void *, uint64_t *,
        const core::Index *, core::Index, core::Index, int, GpuGatherConfig);
    template __global__ void launch_composed_collision_kernel<
        core::lattice::D3Q19, opencal::dynamics::BgkCollision<core::lattice::D3Q19>>(
        core::real_t *, core::real_t *, const core::real_t *, const void *, uint64_t *,
        const core::Index *, core::Index, core::Index, int, GpuGatherConfig);
    template __global__ void launch_composed_collision_kernel<
        core::lattice::D3Q27, opencal::dynamics::BgkCollision<core::lattice::D3Q27>>(
        core::real_t *, core::real_t *, const core::real_t *, const void *, uint64_t *,
        const core::Index *, core::Index, core::Index, int, GpuGatherConfig);

    // AddSource<Bgk, Guo>
    template __global__ void launch_composed_collision_kernel<
        core::lattice::D2Q9, AddSource<BgkCollision<core::lattice::D2Q9>,
                                       GuoForce<core::lattice::D2Q9>, core::lattice::D2Q9>>(
        core::real_t *, core::real_t *, const core::real_t *, const void *, uint64_t *,
        const core::Index *, core::Index, core::Index, int, GpuGatherConfig);
    template __global__ void launch_composed_collision_kernel<
        core::lattice::D3Q19, AddSource<BgkCollision<core::lattice::D3Q19>,
                                        GuoForce<core::lattice::D3Q19>, core::lattice::D3Q19>>(
        core::real_t *, core::real_t *, const core::real_t *, const void *, uint64_t *,
        const core::Index *, core::Index, core::Index, int, GpuGatherConfig);
    template __global__ void launch_composed_collision_kernel<
        core::lattice::D3Q27, AddSource<BgkCollision<core::lattice::D3Q27>,
                                        GuoForce<core::lattice::D3Q27>, core::lattice::D3Q27>>(
        core::real_t *, core::real_t *, const core::real_t *, const void *, uint64_t *,
        const core::Index *, core::Index, core::Index, int, GpuGatherConfig);

    // AddSGS<Bgk, Smagorinsky>
    template __global__ void launch_composed_collision_kernel<
        core::lattice::D2Q9,
        AddSGS<BgkCollision<core::lattice::D2Q9>, SmagorinskySgs, core::lattice::D2Q9>>(
        core::real_t *, core::real_t *, const core::real_t *, const void *, uint64_t *,
        const core::Index *, core::Index, core::Index, int, GpuGatherConfig);
    template __global__ void launch_composed_collision_kernel<
        core::lattice::D3Q19,
        AddSGS<BgkCollision<core::lattice::D3Q19>, SmagorinskySgs, core::lattice::D3Q19>>(
        core::real_t *, core::real_t *, const core::real_t *, const void *, uint64_t *,
        const core::Index *, core::Index, core::Index, int, GpuGatherConfig);
    template __global__ void launch_composed_collision_kernel<
        core::lattice::D3Q27,
        AddSGS<BgkCollision<core::lattice::D3Q27>, SmagorinskySgs, core::lattice::D3Q27>>(
        core::real_t *, core::real_t *, const core::real_t *, const void *, uint64_t *,
        const core::Index *, core::Index, core::Index, int, GpuGatherConfig);

    // AddSGS<AddSource<Bgk, Guo>, Smagorinsky> (全组合)
    template __global__ void launch_composed_collision_kernel<
        core::lattice::D2Q9, AddSGS<AddSource<BgkCollision<core::lattice::D2Q9>,
                                              GuoForce<core::lattice::D2Q9>, core::lattice::D2Q9>,
                                    SmagorinskySgs, core::lattice::D2Q9>>(
        core::real_t *, core::real_t *, const core::real_t *, const void *, uint64_t *,
        const core::Index *, core::Index, core::Index, int, GpuGatherConfig);
    template __global__ void launch_composed_collision_kernel<
        core::lattice::D3Q19,
        AddSGS<AddSource<BgkCollision<core::lattice::D3Q19>, GuoForce<core::lattice::D3Q19>,
                         core::lattice::D3Q19>,
               SmagorinskySgs, core::lattice::D3Q19>>(core::real_t *, core::real_t *,
                                                      const core::real_t *, const void *,
                                                      uint64_t *, const core::Index *, core::Index,
                                                      core::Index, int, GpuGatherConfig);
    template __global__ void launch_composed_collision_kernel<
        core::lattice::D3Q27,
        AddSGS<AddSource<BgkCollision<core::lattice::D3Q27>, GuoForce<core::lattice::D3Q27>,
                         core::lattice::D3Q27>,
               SmagorinskySgs, core::lattice::D3Q27>>(core::real_t *, core::real_t *,
                                                      const core::real_t *, const void *,
                                                      uint64_t *, const core::Index *, core::Index,
                                                      core::Index, int, GpuGatherConfig);

    // ── MRT (LiftToMomentSpace) (LiftToMomentSpace<BgkCollision, MrtTransform>) ─────────────
    template __global__ void launch_composed_collision_kernel<
        core::lattice::D2Q9,
        LiftToMomentSpace<BgkCollision<core::lattice::D2Q9>, MrtTransform<core::lattice::D2Q9>>>(
        core::real_t *, core::real_t *, const core::real_t *, const void *, uint64_t *,
        const core::Index *, core::Index, core::Index, int, GpuGatherConfig);
    template __global__ void launch_composed_collision_kernel<
        core::lattice::D3Q19,
        LiftToMomentSpace<BgkCollision<core::lattice::D3Q19>, MrtTransform<core::lattice::D3Q19>>>(
        core::real_t *, core::real_t *, const core::real_t *, const void *, uint64_t *,
        const core::Index *, core::Index, core::Index, int, GpuGatherConfig);
    template __global__ void launch_composed_collision_kernel<
        core::lattice::D3Q27,
        LiftToMomentSpace<BgkCollision<core::lattice::D3Q27>, MrtTransform<core::lattice::D3Q27>>>(
        core::real_t *, core::real_t *, const core::real_t *, const void *, uint64_t *,
        const core::Index *, core::Index, core::Index, int, GpuGatherConfig);

    // ── TRT (LiftToMomentSpace) (LiftToMomentSpace<BgkCollision, TrtTransform>) ─────────────
    template __global__ void launch_composed_collision_kernel<
        core::lattice::D2Q9,
        LiftToMomentSpace<BgkCollision<core::lattice::D2Q9>, TrtTransform<core::lattice::D2Q9>>>(
        core::real_t *, core::real_t *, const core::real_t *, const void *, uint64_t *,
        const core::Index *, core::Index, core::Index, int, GpuGatherConfig);
    template __global__ void launch_composed_collision_kernel<
        core::lattice::D3Q19,
        LiftToMomentSpace<BgkCollision<core::lattice::D3Q19>, TrtTransform<core::lattice::D3Q19>>>(
        core::real_t *, core::real_t *, const core::real_t *, const void *, uint64_t *,
        const core::Index *, core::Index, core::Index, int, GpuGatherConfig);
    template __global__ void launch_composed_collision_kernel<
        core::lattice::D3Q27,
        LiftToMomentSpace<BgkCollision<core::lattice::D3Q27>, TrtTransform<core::lattice::D3Q27>>>(
        core::real_t *, core::real_t *, const core::real_t *, const void *, uint64_t *,
        const core::Index *, core::Index, core::Index, int, GpuGatherConfig);

    // ── CentralMoment (LiftToMomentSpace + CentralMomentTransform) ──────────
    template __global__ void launch_composed_collision_kernel<
        core::lattice::D2Q9, LiftToMomentSpace<BgkCollision<core::lattice::D2Q9>,
                                               CentralMomentTransform<core::lattice::D2Q9>>>(
        core::real_t *, core::real_t *, const core::real_t *, const void *, uint64_t *,
        const core::Index *, core::Index, core::Index, int, GpuGatherConfig);
    template __global__ void launch_composed_collision_kernel<
        core::lattice::D3Q19, LiftToMomentSpace<BgkCollision<core::lattice::D3Q19>,
                                                CentralMomentTransform<core::lattice::D3Q19>>>(
        core::real_t *, core::real_t *, const core::real_t *, const void *, uint64_t *,
        const core::Index *, core::Index, core::Index, int, GpuGatherConfig);
    template __global__ void launch_composed_collision_kernel<
        core::lattice::D3Q27, LiftToMomentSpace<BgkCollision<core::lattice::D3Q27>,
                                                CentralMomentTransform<core::lattice::D3Q27>>>(
        core::real_t *, core::real_t *, const core::real_t *, const void *, uint64_t *,
        const core::Index *, core::Index, core::Index, int, GpuGatherConfig);

    // ── Cumulant (LiftToMomentSpace + CumulantTransform) ────────────────────
    template __global__ void launch_composed_collision_kernel<
        core::lattice::D2Q9, LiftToMomentSpace<BgkCollision<core::lattice::D2Q9>,
                                               CumulantTransform<core::lattice::D2Q9>>>(
        core::real_t *, core::real_t *, const core::real_t *, const void *, uint64_t *,
        const core::Index *, core::Index, core::Index, int, GpuGatherConfig);
    template __global__ void launch_composed_collision_kernel<
        core::lattice::D3Q19, LiftToMomentSpace<BgkCollision<core::lattice::D3Q19>,
                                                CumulantTransform<core::lattice::D3Q19>>>(
        core::real_t *, core::real_t *, const core::real_t *, const void *, uint64_t *,
        const core::Index *, core::Index, core::Index, int, GpuGatherConfig);
    template __global__ void launch_composed_collision_kernel<
        core::lattice::D3Q27, LiftToMomentSpace<BgkCollision<core::lattice::D3Q27>,
                                                CumulantTransform<core::lattice::D3Q27>>>(
        core::real_t *, core::real_t *, const core::real_t *, const void *, uint64_t *,
        const core::Index *, core::Index, core::Index, int, GpuGatherConfig);

    // ── Regularized_v2 ──────────────────────────────────────────────────────
    template __global__ void launch_composed_collision_kernel<
        core::lattice::D2Q9, RegularizedCollision<core::lattice::D2Q9>>(
        core::real_t *, core::real_t *, const core::real_t *, const void *, uint64_t *,
        const core::Index *, core::Index, core::Index, int, GpuGatherConfig);
    template __global__ void launch_composed_collision_kernel<
        core::lattice::D3Q19, RegularizedCollision<core::lattice::D3Q19>>(
        core::real_t *, core::real_t *, const core::real_t *, const void *, uint64_t *,
        const core::Index *, core::Index, core::Index, int, GpuGatherConfig);
    template __global__ void launch_composed_collision_kernel<
        core::lattice::D3Q27, RegularizedCollision<core::lattice::D3Q27>>(
        core::real_t *, core::real_t *, const core::real_t *, const void *, uint64_t *,
        const core::Index *, core::Index, core::Index, int, GpuGatherConfig);

    // ── MRT_Smag_v2 (D2Q9) ─────────────────────────────────────────────────
    template __global__ void launch_composed_collision_kernel<
        core::lattice::D2Q9, AddSGS<LiftToMomentSpace<BgkCollision<core::lattice::D2Q9>,
                                                      MrtTransform<core::lattice::D2Q9>>,
                                    SmagorinskySgs, core::lattice::D2Q9>>(
        core::real_t *, core::real_t *, const core::real_t *, const void *, uint64_t *,
        const core::Index *, core::Index, core::Index, int, GpuGatherConfig);

    // ── AddSGS<Bgk, Wale> ─────────────────────────────────────────────────
    template __global__ void launch_composed_collision_kernel<
        core::lattice::D2Q9,
        AddSGS<BgkCollision<core::lattice::D2Q9>, WaleSgs, core::lattice::D2Q9>>(
        core::real_t *, core::real_t *, const core::real_t *, const void *, uint64_t *,
        const core::Index *, core::Index, core::Index, int, GpuGatherConfig);
    template __global__ void launch_composed_collision_kernel<
        core::lattice::D3Q19,
        AddSGS<BgkCollision<core::lattice::D3Q19>, WaleSgs, core::lattice::D3Q19>>(
        core::real_t *, core::real_t *, const core::real_t *, const void *, uint64_t *,
        const core::Index *, core::Index, core::Index, int, GpuGatherConfig);
    template __global__ void launch_composed_collision_kernel<
        core::lattice::D3Q27,
        AddSGS<BgkCollision<core::lattice::D3Q27>, WaleSgs, core::lattice::D3Q27>>(
        core::real_t *, core::real_t *, const core::real_t *, const void *, uint64_t *,
        const core::Index *, core::Index, core::Index, int, GpuGatherConfig);

    // ── AddSGS<MRT, Wale> (D2Q9) ──────────────────────────────────────────
    template __global__ void launch_composed_collision_kernel<
        core::lattice::D2Q9, AddSGS<LiftToMomentSpace<BgkCollision<core::lattice::D2Q9>,
                                                      MrtTransform<core::lattice::D2Q9>>,
                                    WaleSgs, core::lattice::D2Q9>>(
        core::real_t *, core::real_t *, const core::real_t *, const void *, uint64_t *,
        const core::Index *, core::Index, core::Index, int, GpuGatherConfig);

} // namespace opencal::backend

#endif // OPENCAL_ENABLE_CUDA
