#include <OpenCAL/backend/cpu_omp.hpp>
#include <OpenCAL/backend/cpu_serial.hpp>
#include <OpenCAL/config/lbm_keys.hpp>
#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <OpenCAL/dynamics/registered_models.hpp>
#include <OpenCAL/scheme/pdf_scheme_factory.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/physics/IPhysicsModel.hpp>
#include <OpenCAL/pipeline/sweeps.hpp>
#include <OpenCAL/representation/pdf/view.hpp>
#include <OpenCAL/scheme/pdf_scheme.hpp>

#include <paramweave/parameter.h>

#include "pdf_builder_internal.hpp"

namespace opencal
{
    // ═══ 9. collision sweeps ═══

    void compile_pdf_collision_sweeps(CompileContext &ctx)
    {
        auto &s = ctx.spec;
        auto &sim = ctx.sim;
        const std::string sgs_type =
            paramweave::get_or_default<paramweave::PhysicsSgsKey>(ctx.root);

        auto make_sweep = [&](core::IPdfEngine &step, auto span) -> std::shared_ptr<core::ISweep>
        {
            auto kind = BackendKind::CpuSerial;
            if (s.backend == BackendKind::CpuOmp)
                kind = BackendKind::CpuOmp;
            if (auto *pdf = dynamic_cast<scheme::IPdfScheme *>(&step))
                pdf->set_backend(kind);
            return std::make_shared<pipeline::DynamicsSweep>(step, span);
        };

        const auto body_force_cfg = core::Vector<core::real_t, 3>::from_config(
            paramweave::get_or_default<paramweave::PhysicsBodyforceKey>(ctx.root));
        bool has_body_force = false;
        for (int d = 0; d < 3; ++d)
            has_body_force = has_body_force || body_force_cfg[d] != core::real_t(0);

        // 扫部绑定的是块的分布视图与索引表，因此逐块创建。
        for (std::size_t block_ordinal = 0; block_ordinal < sim.blocks.size(); ++block_ordinal)
        {
            ctx.select_block(block_ordinal);

            auto &blk = ctx.block();
            auto &idx_lists = *blk.index_lists;

            for (int i = 0; i < static_cast<int>(blk.distributions.size()); ++i)
            {
                auto &d = blk.distributions[i];

                // 纯流体分布可按材质解析粘度；标量分布保持各自的松弛率。
                bool material_per_node = false;
                const bool is_fluid_distribution = d.scalar_views.empty() && d.has_macro_fields;
                if (is_fluid_distribution && blk.material_properties && !blk.material_ids.empty())
                {
                    const core::span<const int16_t> material_ids(blk.material_ids.data(),
                                                                 blk.material_ids.size());
                    core::real_t material_viscosity = 0;
                    if (blk.material_properties->uniform_constant_for(material_ids,
                                                                      material_viscosity))
                    {
                        d.tau = dynamics::tau_from_viscosity(material_viscosity);
                    }
                    else if (blk.material_properties->has_override_for(material_ids))
                    {
                        material_per_node = true;
                        ASSERT_ENSURE(s.backend != BackendKind::Cuda, ConfigValidationFailed,
                                      "Materials.viscosity_model",
                                      "non-uniform or field-dependent material viscosity is "
                                      "not supported on the Cuda backend");
                    }
                }

                // Build the update scheme if the model did not install one.  A block
                // that carries scalar fields is a scalar block even when it also has a
                // macro view (phase-field), so test it first.
                if (!d.engine)
                {
                    if (!d.scalar_views.empty())
                    {
                        auto &fluid_macro = *blk.distributions[0].macro_view;
                        auto &scalar = d.scalar_views.begin()->second;
                        d.engine = dynamics::create_scalar_scheme(
                            d.lattice_tag, d.collision_type, d.pdf_view_any(), scalar,
                            d.macro_view ? &*d.macro_view : nullptr, fluid_macro, d.omega());
                        if (auto *pdf = dynamic_cast<scheme::IPdfScheme *>(d.engine.get()))
                        {
                            if (d.has_force_field && d.force_view)
                                pdf->set_force_field(&d.force_view.value());
                            pdf->set_channels(&d.channels);
                        }
                    }
                    else if (d.has_macro_fields)
                    {
                        d.engine = dynamics::create_fluid_scheme(
                            d.lattice_tag, d.collision_type, sgs_type, s.backend, d.pdf_view_any(),
                            *d.macro_view, d.omega(), has_body_force);
                        if (auto *pdf = dynamic_cast<scheme::IPdfScheme *>(d.engine.get()))
                        {
                            if (d.has_force_field && d.force_view)
                                pdf->set_force_field(&d.force_view.value());
                            // Connect ChannelStorage (for ZCS m^(φC)/∇ρ, scalar advection, etc.)
                            pdf->set_channels(&d.channels);
                        }
                    }
                }

                // Configure the collision operator from YAML (body force, SGS constants).
                if (auto *pdf = dynamic_cast<scheme::IPdfScheme *>(d.engine.get()))
                {
                    pdf->configure(ctx.model.physics_config());
                    // 碰撞拉取要靠标志场识别物理面包络；必须在任何一步执行前绑定。
                    pdf->set_flag_field(blk.flag_field.get());
                    pdf->set_link_table(d.link_table.get());
                    if (material_per_node)
                        pdf->set_material_properties(blk.material_properties,
                                                     blk.material_ids.data());
                }

                if (!d.engine)
                    continue;

#ifdef OPENCAL_ENABLE_CUDA
                bool const use_gpu = (s.backend == BackendKind::Cuda);
#else
                bool const use_gpu = false;
#endif
                auto fluid_all = idx_lists.fluid();

                if (!use_gpu)
                {
                    bool is_primary = (d.lattice_tag == blk.distributions[0].lattice_tag);
                    auto partition = is_primary && block_ordinal < ctx.pdf_stream_partitions.size()
                                         ? ctx.pdf_stream_partitions[block_ordinal]
                                         : nullptr;

                    if (partition && !fluid_all.empty())
                    {
                        auto kind = BackendKind::CpuSerial;
                        if (s.backend == BackendKind::CpuOmp)
                            kind = BackendKind::CpuOmp;
                        if (auto *pdf = dynamic_cast<scheme::IPdfScheme *>(d.engine.get()))
                        {
                            pdf->set_backend(kind);
                            pdf->set_stream_partition(partition);
                        }

                        if (d.engine->supports_fused_inner_brick())
                        {
                            register_pdf_sweep(
                                ctx, SweepPhase::InnerCollision,
                                std::make_shared<pipeline::PdfFusedInnerSweep>(*d.engine),
                                d.name + ":fused_inner");
                            register_pdf_sweep(ctx, SweepPhase::OuterCollision,
                                               std::make_shared<pipeline::PdfStreamingSweep>(
                                                   *d.engine, PdfStreamPhase::RemainingEdges),
                                               d.name + ":stream_outer");
                            if (!partition->late_runs.empty())
                                register_pdf_sweep(
                                    ctx, SweepPhase::OuterCollision,
                                    std::make_shared<pipeline::PdfLateRunsSweep>(*d.engine),
                                    d.name + ":outer_runs");
                        }
                        else
                        {
                            // 内点相关的边先流式，随后在 EndHalo 前执行内点碰撞，恢复与
                            // Halo 传输的重叠；边界读取步前外点状态的约束使与边界相邻的
                            // 内点及外点留到边界之后的第二段。
                            register_pdf_sweep(ctx, SweepPhase::InnerCollision,
                                               std::make_shared<pipeline::PdfStreamingSweep>(
                                                   *d.engine, PdfStreamPhase::InnerEdges),
                                               d.name + ":stream_inner");
                            auto deep_inner =
                                core::span<const core::Index>(partition->deep_inner_nodes.data(),
                                                              partition->deep_inner_nodes.size());
                            if (!deep_inner.empty())
                                dispatch_by_lattice(d.lattice_tag,
                                                    [&](auto lat)
                                                    {
                                                        register_pdf_sweep(
                                                            ctx, SweepPhase::InnerCollision,
                                                            make_sweep(*d.engine, deep_inner),
                                                            d.name + ":inner");
                                                    });

                            register_pdf_sweep(ctx, SweepPhase::OuterCollision,
                                               std::make_shared<pipeline::PdfStreamingSweep>(
                                                   *d.engine, PdfStreamPhase::RemainingEdges),
                                               d.name + ":stream_outer");
                            auto late_nodes = core::span<const core::Index>(
                                partition->late_nodes.data(), partition->late_nodes.size());
                            if (!late_nodes.empty())
                                dispatch_by_lattice(d.lattice_tag,
                                                    [&](auto lat)
                                                    {
                                                        register_pdf_sweep(
                                                            ctx, SweepPhase::OuterCollision,
                                                            make_sweep(*d.engine, late_nodes),
                                                            d.name + ":outer");
                                                    });
                        }
                    }
                    else if (!fluid_all.empty())
                    {
                        // 次级分布（如温度）的碰撞读取主分布的宏观速度，必须排在主分布
                        // 外点碰撞之后，否则块界面外点会在本步读到上一步的速度。
                        register_pdf_sweep(ctx, SweepPhase::OuterCollision,
                                           std::make_shared<pipeline::PdfStreamingSweep>(
                                               *d.engine, PdfStreamPhase::RemainingEdges),
                                           d.name + ":stream");
                        dispatch_by_lattice(d.lattice_tag,
                                            [&](auto lat)
                                            {
                                                register_pdf_sweep(ctx, SweepPhase::OuterCollision,
                                                                   make_sweep(*d.engine, fluid_all),
                                                                   d.name);
                                            });
                    }
                }
                // Backend: Cuda 时节点由 compile_pdf_gpu_setup 注册的设备扫部处理：
                // 流式扫部先原位搬槽位，碰撞核只读本节点 next-parity 槽位；这里再
                // 注册一份宿主扫部只会写进设备读不到的副本。
            }
        }
        ctx.select_block(0);
    }

} // namespace opencal
