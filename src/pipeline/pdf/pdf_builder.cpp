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
#include <OpenCAL/observers/pdf_observation_services.hpp>
#include <OpenCAL/pipeline/interaction_registry.hpp>
#include <OpenCAL/pipeline/model_boundary_builder.hpp>
#include <OpenCAL/pipeline/observation.hpp>
#include <OpenCAL/pipeline/pdf/pdf_level_transfer.hpp>
#include <OpenCAL/pipeline/scheme_registry.hpp>
#include <OpenCAL/pipeline/simulation.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/scheme/pdf_scheme.hpp>

#include <memory>
#include <string>
#include <utility>

#include "../compile_phases.hpp"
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

        std::shared_ptr<core::IStepScheme> assemble_pdf_assembly(
            CompileContext &ctx, pipeline::Observation &observations, bool auxiliary)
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

            if (sim.omega_override.has_value())
            {
                const core::real_t tau = core::real_t(1) / *sim.omega_override;
                for (auto &blk : sim.blocks)
                    for (auto &d : blk.distributions)
                        d.tau = tau;
                sim.resolved_tau = static_cast<double>(tau);
            }

            compile_pdf_force_fields(ctx, *pdf);
            compile_pdf_classification(ctx);
            compile_pdf_collision_sweeps(ctx);
            // 模型的冷路径配置也按块进行：通道、标志场指针都是块内的对象。
            for (auto &blk : sim.blocks)
                ctx.model.configure_schemes(blk, blk.model_blocks);
            if (sim.omega_override.has_value())
            {
                const int ratio = sim.refinement_ratio > 1 ? sim.refinement_ratio : 2;
                const core::real_t scale = core::real_t(1) / static_cast<core::real_t>(ratio);
                for (auto &blk : sim.blocks)
                    for (auto &d : blk.distributions)
                    {
                        auto *pdf = dynamic_cast<scheme::IPdfScheme *>(d.engine.get());
                        if (pdf == nullptr)
                            continue;
                        auto force = pdf->body_force();
                        for (int axis = 0; axis < 3; ++axis)
                            force[axis] *= scale;
                        pdf->set_body_force(force);
                    }
            }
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

            if (!auxiliary)
            {
                observations.compile(ctx.spec, ctx.root, sim, *ctx.prep, ctx.output_dir);
                compile_pdf_convergence(ctx, observations);
            }
            else
            {
                pipeline::ensure_observation_services(sim);
            }
            compile_pdf_mpi_halo(ctx, *pdf);
            if (!auxiliary)
                compile_pdf_diagnostics(ctx);
            return pdf;
        }

        std::shared_ptr<core::IStepScheme> assemble_pdf_scheme(CompileContext &ctx,
                                                               pipeline::Observation &observations)
        {
            if (!ctx.sim.fine_level)
                return assemble_pdf_assembly(ctx, observations, /*auxiliary=*/false);

            SimulationAssembly &fine_assembly = *ctx.sim.fine_level;
            CompileContext fine_ctx{.spec = ctx.spec,
                                    .model = ctx.model,
                                    .root = ctx.root,
                                    .output_dir = ctx.output_dir,
                                    .sim = fine_assembly};
            fine_ctx.prep = ctx.prep;
            fine_ctx.zone_material_ids = ctx.zone_material_ids;
            fine_ctx.material_table = ctx.material_table;
            fine_ctx.global_domain = ctx.fine_global_domain;
            fine_ctx.global_Nx = fine_ctx.global_domain.Nx;
            fine_ctx.global_Ny = fine_ctx.global_domain.Ny;
            fine_ctx.global_Nz = fine_ctx.global_domain.Nz;
            fine_ctx.use_mpi = ctx.use_mpi;
            fine_ctx.use_explicit_blocks = true;
            fine_ctx.local_domain.blocks = ctx.fine_local_blocks;
            fine_ctx.local_domain.owner_rank = ctx.local_domain.owner_rank;
            fine_ctx.all_mpi_blocks = ctx.fine_mpi_blocks;
            fine_ctx.refinement_enabled = ctx.refinement_enabled;
            fine_ctx.refinement_ratio = ctx.refinement_ratio;
            fine_ctx.hierarchy_forest = ctx.hierarchy_forest;

            pipeline::Observation scratch_observations;
            auto fine = assemble_pdf_assembly(fine_ctx, scratch_observations, /*auxiliary=*/true);
            auto coarse = assemble_pdf_assembly(ctx, observations, /*auxiliary=*/false);

            auto synchronizer =
                std::make_shared<pipeline::PdfLevelSynchronizer>(ctx.sim, fine_assembly);
            ctx.sim.auxiliary_scheme = fine;
            ASSERT_ENSURE(ctx.sim.hierarchy_forest != nullptr, ConfigValidationFailed,
                          "Domain.Refinement", "refinement hierarchy forest is missing");
            ctx.sim.driver->configure_levels(
                *ctx.sim.hierarchy_forest, {{0, coarse.get()}, {1, fine.get()}},
                [synchronizer]() { synchronizer->synchronize(); },
                [synchronizer]() { synchronizer->begin_coarse_step(); },
                [synchronizer](int /*level*/, int substep, int substeps)
                { synchronizer->interpolate_fine(substep, substeps); });
            return coarse;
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
                                                         &prepare_refined_fine_level};
            return compiler;
        }

    } // namespace pipeline

} // namespace opencal
