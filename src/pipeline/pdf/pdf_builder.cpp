// ============================================================================
//  pdf_builder.cpp — orchestration of the PDF representation factories
// ============================================================================
//
//  The shared compile phases (grid, decomposition, storage) run in
//  compile_case.  This file only drives the PDF-specific factories in their
//  required order: classification, collision sweeps, device setup, boundary
//  projection, observers, halo codec and diagnostics.

#include <OpenCAL/boundaries/boundary_constraint.hpp>
#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/domain/field_storage.hpp>
#include <OpenCAL/initialization/projector.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/pipeline/interaction_registry.hpp>
#include <OpenCAL/pipeline/model_boundary_builder.hpp>
#include <OpenCAL/pipeline/observation.hpp>
#include <OpenCAL/pipeline/scheme_registry.hpp>
#include <OpenCAL/pipeline/simulation.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/scheme/pdf_scheme.hpp>

#include <memory>
#include <string>
#include <utility>

#include "../representation_compiler.hpp"
#include "pdf_builder_internal.hpp"

namespace opencal
{

    void register_pdf_sweep(CompileContext &ctx, SweepPhase phase,
                            std::shared_ptr<core::ISweep> sweep, std::string label)
    {
        if (ctx.sweep_host && ctx.sweep_host->add_sweep(phase, std::move(sweep), std::move(label)))
            return;
        OPENCAL_ERROR("compile: scheme rejected sweep registration (phase ",
                      static_cast<int>(phase), ")");
        ASSERT_ENSURE(false, ConfigValidationFailed, "SweepAssembly",
                      "scheme rejected sweep registration");
    }

    namespace
    {

        std::shared_ptr<core::IStepScheme> assemble_pdf_scheme(CompileContext &ctx,
                                                               pipeline::Observation &observations)
        {
            auto &sim = ctx.sim;

            auto pdf = std::make_shared<scheme::PdfScheme>(sim.driver->perf_registry());
            sim.scheme = pdf;
            ctx.sweep_host = pdf.get();

            pdf->set_mpi_enabled(ctx.use_mpi);
            pdf->set_stability_check_interval(
                static_cast<core::Index>(ctx.spec.stability_check_interval));

            // 显式初值在通用存储阶段之后写入分布存储；该表示在装配 sweeps 前
            // 完成投影，后续阶段读到的就是最终初值。
            initialization::apply_initial_conditions(sim, ctx.spec, *ctx.prep,
                                                     ctx.model.definition());

            compile_pdf_force_fields(ctx, *pdf);
            compile_pdf_classification(ctx);
            compile_pdf_collision_sweeps(ctx);
            // 模型的冷路径配置也按块进行：通道、标志场指针都是块内的对象。
            for (auto &blk : sim.blocks)
                ctx.model.configure_schemes(blk, blk.model_blocks);
            apply_interactions(sim, *ctx.sweep_host, ctx.model.coupling_specs(), ctx.spec.backend);
            compile_pdf_gpu_setup(ctx);

            // Mixture velocity (lazy — only when >= 2 fluid distributions), per block
            for (auto &blk : sim.blocks)
            {
                if (blk.fluid_count() >= 2)
                {
                    blk.mixture_velocity_storage =
                        std::make_shared<domain::FieldStorage>(blk.num_nodes(), 4);
                    blk.mixture_velocity.emplace(*blk.mixture_velocity_storage, blk.nx, blk.ny,
                                                 blk.nz, blk.per_x, blk.per_y, blk.per_z);
                }
            }

            compile_pdf_boundaries(ctx);
            // Model-declared scalar boundaries are typed values; this builder owns
            // their construction and installs them in the post-collision stage.
            for (auto &blk : sim.blocks)
                pipeline::ModelBoundaryBuilder(blk, *ctx.sweep_host)
                    .add_all(ctx.model.scalar_boundaries());

            observations.compile(ctx.spec, ctx.root, sim, *ctx.prep, ctx.output_dir);
            compile_pdf_convergence(ctx, observations);
            compile_pdf_mpi_halo(ctx, *pdf);
            compile_pdf_diagnostics(ctx);
            return pdf;
        }

    } // namespace

    namespace pipeline
    {

        std::shared_ptr<core::IStepScheme> build_pdf_scheme(SchemeBuildContext &ctx)
        {
            auto *state = ctx.compile;
            ASSERT_ENSURE(state != nullptr, InvalidArgument, "SchemeBuildContext",
                          "PDF builder requires the in-flight compile context");
            return assemble_pdf_scheme(*state, ctx.observations);
        }

        const RepresentationCompiler &pdf_representation_compiler()
        {
            static const RepresentationCompiler compiler{RepresentationKind::Pdf, &build_pdf_scheme,
                                                         nullptr};
            return compiler;
        }

    } // namespace pipeline

} // namespace opencal
