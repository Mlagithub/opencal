#include <OpenCAL/backend/gpu_boundary.cuh>
#include <OpenCAL/backend/gpu_boundary_registry.hpp>
#include <OpenCAL/backend/gpu_sweep_boundary.hpp>
#include <OpenCAL/boundaries/boundary_capabilities.hpp>
#include <OpenCAL/boundaries/boundary_constraint.hpp>
#include <OpenCAL/boundaries/boundary_kind.hpp>
#include <OpenCAL/boundaries/pdf/pdf_boundary_projector.hpp>
#include <OpenCAL/boundaries/zone_boundary.hpp>
#include <OpenCAL/boundaries/zone_nodes.hpp>
#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/face_direction.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/pipeline/sweeps.hpp>
#include <OpenCAL/representation/pdf/view.hpp>

#include "pdf_builder_internal.hpp"

namespace opencal
{
    // ═══ 10. Boundaries ═══

    void compile_pdf_boundaries(CompileContext &ctx)
    {
        auto &s = ctx.spec;
        auto &sim = ctx.sim;

        // 每个 zone 的标量配置只解析一次；逐块只补上该块坐标空间里的 patch。
        std::vector<boundaries::BoundarySpec> base_specs(ctx.prep->zones.size());
        for (std::size_t zi = 0; zi < ctx.prep->zones.size(); ++zi)
        {
            const auto &zd = ctx.prep->zones[zi];
            if (!zd.boundary_kind.empty())
            {
                base_specs[zi] =
                    boundaries::make_boundary_spec_base(zd, static_cast<std::int16_t>(zi));
                // 字段校验按 zone 在块循环之前完成：每个 rank 看到同一份配置，
                // 无节点的 rank 也不能跳过，否则会出现单边抛错。
                boundaries::validate_boundary_constraint_spec(base_specs[zi], zd.name);
            }
        }

        // 边界作用于本块的索引表与标志场（区域在分解后只保留本块节点），
        // 因此逐块注册。
        for (std::size_t block_index = 0; block_index < sim.blocks.size(); ++block_index)
        {
            ctx.select_block(block_index);
            auto &blk = ctx.block();
            auto &idx_lists = *blk.index_lists;

            for (std::size_t zi = 0; zi < ctx.prep->zones.size(); ++zi)
            {
                const auto &zd = ctx.prep->zones[zi];
                if (zd.boundary_kind.empty())
                    continue;

                const BoundaryKind kind = base_specs[zi].kind;
                const auto indices = boundaries::select_zone_nodes(idx_lists, zd.flag_type);
                if (indices.empty())
                    continue;

                const std::string capability_error = boundaries::boundary_capability_error(
                    RepresentationKind::Pdf, kind, BackendKind::CpuSerial);
                ASSERT_ENSURE(capability_error.empty(), ConfigValidationFailed, "Zones.boundary",
                              capability_error);

                boundaries::BoundarySpec spec = base_specs[zi];
                if (kind == BoundaryKind::CurvedWall)
                {
                    spec.block = blk.domain();
                    spec.global_grid = ctx.global_domain;
                }
                boundaries::attach_boundary_patch(spec, indices, blk.nx, blk.ny, blk.nz,
                                                  blk.distributions[0].d());
                const std::vector<core::Index> vec = spec.node_indices();

                const auto register_host_boundary = [&]()
                {
                    const boundaries::BoundaryConstraint constraint =
                        boundaries::make_boundary_constraint(spec);
                    dispatch_by_lattice(
                        blk.distributions[0].lattice_tag,
                        [&](auto lat)
                        {
                            using L = typename decltype(lat)::type;
                            auto layer = blk.distributions[0].state_layer<L>();
                            auto &macro = *blk.distributions[0].macro_view;
                            auto bc = std::make_unique<boundaries::pdf::PdfBoundaryCondition<L>>(
                                constraint, layer, macro, *blk.flag_field, blk.nx, blk.ny, blk.nz);
                            register_pdf_sweep(
                                ctx, SweepPhase::Boundary,
                                std::make_shared<pipeline::BoundarySweep>(std::move(bc)),
                                zd.boundary_kind);
                        });
                };

#ifdef OPENCAL_ENABLE_CUDA
                bool use_gpu_boundaries = (s.backend == BackendKind::Cuda);

                if (use_gpu_boundaries)
                {
                    auto lattice_tag = blk.distributions[0].lattice_tag;
                    auto entry =
                        backend::find_gpu_boundary(backend::GpuBoundaryKey{kind, lattice_tag});

                    if (!ctx.gpu_boundary_sweeps.empty())
                    {
                        const std::string device_capability_error =
                            boundaries::boundary_capability_error(RepresentationKind::Pdf, kind,
                                                                  BackendKind::Cuda);
                        ASSERT_ENSURE(device_capability_error.empty(), ConfigValidationFailed,
                                      "Zones.boundary", device_capability_error);
                        // 设备持有权威状态：宿主 sweep 改的是过期副本，等于这条边界被
                        // 静默丢弃。没有内核就立刻失败，让用户补内核或换 CPU 后端。
                        ASSERT_ENSURE(entry.has_value(), ConfigValidationFailed, "Zones.boundary",
                                      "boundary '" + zd.boundary_kind +
                                          "' has no device kernel for " +
                                          std::string(lattice_name(lattice_tag)) +
                                          "; run this case with CpuSerial or CpuOmp");
                        OPENCAL_TRACE("GPU boundary '", zd.boundary_kind, "' zone='", zd.name,
                                      "' N=", static_cast<long long>(vec.size()),
                                      " flag_type=", static_cast<int>(zd.flag_type),
                                      " lattice=", lattice_name(lattice_tag));
                        core::Index N = static_cast<core::Index>(vec.size());
                        core::Index N_indices = N;
                        core::Index *d_indices = nullptr;
                        std::size_t idx_bytes =
                            static_cast<std::size_t>(N_indices) * sizeof(core::Index);
                        OPENCAL_CUDA_CHECK(cudaMalloc(&d_indices, idx_bytes),
                                           "boundary/cudaMalloc d_indices");
                        OPENCAL_CUDA_CHECK(
                            cudaMemcpy(d_indices, vec.data(),
                                       static_cast<std::size_t>(N) * sizeof(core::Index),
                                       cudaMemcpyHostToDevice),
                            "boundary/cudaMemcpy d_indices");

                        void *d_boundary_params = nullptr;
                        core::real_t *d_spatial_field_raw = nullptr;
                        bool boundary_params_on_host = false; // true → use delete; false → cudaFree
                        if (kind == BoundaryKind::MovingWall)
                        {
                            // MovingWall kernel receives wall_u BY VALUE (host→device copy by
                            // CUDA runtime).  Velocity must stay in HOST memory so the launcher
                            // can dereference it safely.  Using device memory here would cause
                            // a segfault when the launcher does *vel on the host side.
                            auto *vel = new core::Vector<core::real_t, 3>{
                                spec.velocity[0], spec.velocity[1], spec.velocity[2]};
                            d_boundary_params = static_cast<void *>(vel);
                            boundary_params_on_host = true;
                        }
                        else if (kind == BoundaryKind::VelocityInlet)
                        {
                            backend::DeviceEquilibriumInletParams hp;
                            hp.rho = spec.rho;
                            hp.u[0] = spec.velocity[0];
                            hp.u[1] = spec.velocity[1];
                            hp.u[2] = spec.velocity[2];
                            OPENCAL_CUDA_CHECK(cudaMalloc(&d_boundary_params, sizeof(hp)),
                                               "boundary/cudaMalloc VelocityInlet params");
                            OPENCAL_CUDA_CHECK(cudaMemcpy(d_boundary_params, &hp, sizeof(hp),
                                                          cudaMemcpyHostToDevice),
                                               "boundary/cudaMemcpy VelocityInlet params");
                        }
                        else if (kind == BoundaryKind::ConvectiveOutlet)
                        {
                            backend::DeviceConvectiveOutflowParams hp;
                            core::Index stride = 1;
                            if (spec.axis == 0)
                                stride = 1;
                            else if (spec.axis == 1)
                                stride = blk.nx;
                            else
                                stride = blk.nx * blk.ny;
                            hp.interior_offset = static_cast<core::Index>(spec.wall_dir) * stride;
                            OPENCAL_CUDA_CHECK(cudaMalloc(&d_boundary_params, sizeof(hp)),
                                               "boundary/cudaMalloc ConvectiveOutflow params");
                            OPENCAL_CUDA_CHECK(cudaMemcpy(d_boundary_params, &hp, sizeof(hp),
                                                          cudaMemcpyHostToDevice),
                                               "boundary/cudaMemcpy ConvectiveOutflow params");
                        }
                        else if (kind == BoundaryKind::ZeroGradientOutlet)
                        {
                            backend::DeviceZeroGradientParams hp;
                            hp.nx = blk.nx;
                            hp.ny = blk.ny;
                            hp.direction = core::offset(spec.direction());
                            OPENCAL_CUDA_CHECK(cudaMalloc(&d_boundary_params, sizeof(hp)),
                                               "boundary/cudaMalloc ZeroGradient params");
                            OPENCAL_CUDA_CHECK(cudaMemcpy(d_boundary_params, &hp, sizeof(hp),
                                                          cudaMemcpyHostToDevice),
                                               "boundary/cudaMemcpy ZeroGradient params");
                        }
                        else if (kind == BoundaryKind::PressureOutlet)
                        {
                            backend::DeviceAntiBounceBackParams hp;
                            hp.rho = spec.rho;
                            OPENCAL_CUDA_CHECK(cudaMalloc(&d_boundary_params, sizeof(hp)),
                                               "boundary/cudaMalloc Pressure_AntiBB params");
                            OPENCAL_CUDA_CHECK(cudaMemcpy(d_boundary_params, &hp, sizeof(hp),
                                                          cudaMemcpyHostToDevice),
                                               "boundary/cudaMemcpy Pressure_AntiBB params");
                        }
                        else if (kind == BoundaryKind::NeeVelocityInlet)
                        {
                            backend::DeviceNeeInletParams hp{};
                            hp.u[0] = spec.velocity[0];
                            hp.u[1] = spec.velocity[1];
                            hp.u[2] = spec.velocity[2];
                            hp.nx = blk.nx;
                            hp.ny = blk.ny;
                            hp.nz = blk.nz;
                            hp.direction = core::offset(spec.direction());
                            hp.per_x = blk.per_x;
                            hp.per_y = blk.per_y;
                            hp.per_z = blk.per_z;
                            hp.ramp_steps = spec.ramp_steps;
                            OPENCAL_CUDA_CHECK(cudaMalloc(&d_boundary_params, sizeof(hp)),
                                               "boundary/cudaMalloc VelocityInlet_NEE params");
                            OPENCAL_CUDA_CHECK(cudaMemcpy(d_boundary_params, &hp, sizeof(hp),
                                                          cudaMemcpyHostToDevice),
                                               "boundary/cudaMemcpy VelocityInlet_NEE params");
                            if (!spec.node_velocity.empty() &&
                                spec.node_velocity.size() == static_cast<std::size_t>(N_indices))
                            {
                                std::vector<core::real_t> flat_vel(
                                    static_cast<std::size_t>(N_indices) * 3, core::real_t(0));
                                for (core::Index k = 0; k < N_indices; ++k)
                                {
                                    const auto &v = spec.node_velocity[static_cast<std::size_t>(k)];
                                    flat_vel[static_cast<std::size_t>(k) * 3 + 0] = v[0];
                                    flat_vel[static_cast<std::size_t>(k) * 3 + 1] = v[1];
                                    flat_vel[static_cast<std::size_t>(k) * 3 + 2] = v[2];
                                }
                                const std::size_t vel_bytes =
                                    flat_vel.size() * sizeof(core::real_t);
                                OPENCAL_CUDA_CHECK(cudaMalloc(&d_spatial_field_raw, vel_bytes),
                                                   "boundary/cudaMalloc VelocityInlet_NEE profile");
                                OPENCAL_CUDA_CHECK(
                                    cudaMemcpy(d_spatial_field_raw, flat_vel.data(), vel_bytes,
                                               cudaMemcpyHostToDevice),
                                    "boundary/cudaMemcpy VelocityInlet_NEE profile");
                            }
                        }

                        for (std::size_t di = 0; di < ctx.gpu_boundary_sweeps.size(); ++di)
                        {
                            auto &bs = ctx.gpu_boundary_sweeps[di];
                            auto &dispatch = ctx.gpu_boundary_dispatches[di];
                            // 索引是块的本地索引，只能挂到本块自己的设备数组上。
                            if (dispatch.block != ctx.block_index)
                                continue;
                            // 1-pass Even/Odd fused AA already handles periodic wrap and
                            // static solid half-way bounce-back inside the fused kernel.
                            if (bs->is_fused_aa() &&
                                (zd.boundary_kind == "BounceBack" ||
                                 zd.boundary_kind == "Periodic"))
                                continue;

                            auto d_idx_ptr = std::shared_ptr<core::Index>(
                                d_indices, [](core::Index *p) { cudaFree(p); });
                            auto d_param_ptr =
                                boundary_params_on_host
                                    ? std::shared_ptr<void>(
                                          d_boundary_params,
                                          [](void *p)
                                          {
                                              delete static_cast<core::Vector<core::real_t, 3> *>(
                                                  p);
                                          })
                                    : std::shared_ptr<void>(d_boundary_params,
                                                            [](void *p)
                                                            {
                                                                if (p)
                                                                    cudaFree(p);
                                                            });
                            auto d_spatial_ptr = std::shared_ptr<core::real_t>(
                                d_spatial_field_raw,
                                [](core::real_t *p)
                                {
                                    if (p)
                                        cudaFree(p);
                                });

                            bs->add_boundary(
                                [launcher = entry->launcher, d_pdf = dispatch.d_pdf,
                                 d_macro = dispatch.d_macro, d_flags_ptr = dispatch.d_flags_ptr,
                                 N_total = dispatch.N_total, N_idx = N_indices, d_idx = d_idx_ptr,
                                 d_par = d_param_ptr, d_spatial = d_spatial_ptr, Nx = blk.nx,
                                 Ny = blk.ny, Nz = blk.nz, PerX = blk.per_x, PerY = blk.per_y,
                                 PerZ = blk.per_z](int parity, core::Index step, void *st_void)
                                {
                                    backend::GpuBoundaryLaunchArgs args{};
                                    args.d_pdfs = d_pdf;
                                    args.d_macro = d_macro;
                                    args.d_flags = d_flags_ptr;
                                    args.d_indices = d_idx.get();
                                    args.N_indices = N_idx;
                                    args.N_total = N_total;
                                    args.d_params = d_par.get();
                                    args.d_spatial_field = d_spatial.get();
                                    args.parity = parity;
                                    args.step = step;
                                    args.nx = Nx;
                                    args.ny = Ny;
                                    args.nz = Nz;
                                    args.per_x = PerX;
                                    args.per_y = PerY;
                                    args.per_z = PerZ;
                                    launcher(args, static_cast<cudaStream_t>(st_void));
                                },
                                sim.device_assemblies.empty()
                                    ? nullptr
                                    : static_cast<void *>(sim.device_assemblies[0].compute_stream));
                        }
                    }
                    else
                    {
                        // 没有任何分布落到设备上（碰撞模型或配置不支持），宿主就是
                        // 权威状态，所有边界和 CPU 后端一样在宿主上执行。
                        register_host_boundary();
                    }
                }
                else
#endif // OPENCAL_ENABLE_CUDA
                {
                    // ── CPU boundary path ──
                    register_host_boundary();
                }
            }
        }
        ctx.select_block(0);

#ifdef OPENCAL_ENABLE_CUDA
        // Register GPU boundary sweeps to Scheduler Phase B1
        int gpu_boundary_total = 0;
        for (auto &gbs : ctx.gpu_boundary_sweeps)
        {
            if (gbs && gbs->count() > 0)
            {
                register_pdf_sweep(ctx, SweepPhase::Boundary, gbs, "gpu_boundary");
                gpu_boundary_total += static_cast<int>(gbs->count());
            }
        }
        OPENCAL_TRACE("GPU boundaries registered: sweeps=", ctx.gpu_boundary_sweeps.size(),
                      " total_boundary_ops=", gpu_boundary_total);
#endif
    }

} // namespace opencal
