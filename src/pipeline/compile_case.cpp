// ============================================================================
//  compile_case.cpp — cold-path orchestration of a SimulationAssembly
// ============================================================================
//
//  This file only drives the shared compile phases in order and hands the
//  representation-specific work to the registered scheme builder.  Preprocessing,
//  materials, decomposition and storage live in compile_phases.cpp; each
//  representation owns its factories.

#include "compile_case.hpp"

#include <OpenCAL/backend/cpu_omp.hpp>
#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/pipeline/observation.hpp>
#include <OpenCAL/pipeline/scheme_registry.hpp>
#include <OpenCAL/pipeline/simulation.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/pipeline/state_factory.hpp>

#include <memory>

#include "compile_context.hpp"
#include "compile_phases.hpp"

namespace opencal
{

    void compile_case(const Config &config, IPhysicsModel &model, SimulationAssembly &sim,
                      const std::string &output_dir)
    {
        CompileContext ctx{.spec = config,
                           .model = model,
                           .root = config.root,
                           .output_dir = output_dir,
                           .sim = sim};

        // Runtime thread selection must precede the first parallel region
        // (preprocessing already uses OpenMP).
        if (config.backend == BackendKind::CpuOmp)
        {
            backend::CpuOmp::set_threads(config.threads);
            OPENCAL_INFO("OpenMP threads: ", backend::CpuOmp::max_threads(),
                         config.threads > 0 ? "" : " (auto)");
        }

        // Grid, zones and node classification are shared by every
        // representation, so preprocessing always runs first.
        compile_preprocessing(ctx);
        compile_materials(ctx);

        // Both representations run over the decomposed block set: PDF exchanges
        // distributions and the moment scheme exchanges the post-collision
        // moments, but both consume the same local block metadata.  Without an
        // MPI environment the step is a no-op and one global block is built.
        compile_mpi_decomposition(ctx);
        compile_common_storage(ctx);
        sim.hierarchy_forest = ctx.hierarchy_forest;

        // 表示专属的装配钩子（静态加密的细层装配）由注册表按表示分派，编排
        // 层不出现表示名或加密细节。
        pipeline::SchemeRegistry::instance().prepare_assemblies(ctx);

        // The driver is representation-agnostic: it advances whatever scheme
        // the registry returns.
        sim.driver = std::make_unique<pipeline::Driver>();

        // Every observer — user, representation, infrastructure — lands in one
        // collection; install() is the only place that touches the driver's
        // observer list.  Termination inputs are registered by their builders
        // directly on the driver.
        pipeline::Observation observations;

        pipeline::SchemeBuildContext build_ctx{.spec = config,
                                               .root = config.root,
                                               .model = model,
                                               .prep = *ctx.prep,
                                               .assembly = sim,
                                               .output_dir = output_dir,
                                               .compile = &ctx,
                                               .observations = observations};
        sim.scheme = pipeline::SchemeRegistry::instance().create(build_ctx);

        // 装配一致性必须在观测器交给 driver 之前定稿：任一 rank 缺块、缺
        // 宏观视图或安装集合不同，都会让它在采样时本地返回、跳过集合通信。
        observations.validate_collective(sim);
        observations.install(*sim.driver);

        OPENCAL_INFO("Compilation complete: '", config.name, "'");
    }

} // namespace opencal
