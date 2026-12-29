#pragma once
// ============================================================================
//  pdf_builder_internal.hpp — PDF compile-phase entry points
// ============================================================================
//
//  The PDF builder is split into per-concern translation units.  This header
//  is the private contract between them: the orchestration file calls these
//  phases in the fixed order, and each phase owns one representation-specific
//  factory (classification, collision sweeps, device setup, boundary
//  projection, halo codec, diagnostics).

#include <OpenCAL/interfaces/ISweep.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>

#include <memory>
#include <string>

#include "../compile_context.hpp"

namespace opencal
{
    namespace scheme
    {
        class PdfScheme;
    }
    namespace pipeline
    {
        class Observation;
    }

    /// Register a sweep through the scheme's assembly surface and fail loudly
    /// when the scheme does not support the requested phase.
    void register_pdf_sweep(CompileContext &ctx, SweepPhase phase,
                            std::shared_ptr<core::ISweep> sweep, std::string label = "");

    void compile_pdf_force_fields(CompileContext &ctx, scheme::PdfScheme &pdf);
    void compile_pdf_classification(CompileContext &ctx);
    void compile_pdf_collision_sweeps(CompileContext &ctx);
    void compile_pdf_gpu_setup(CompileContext &ctx);
    void compile_pdf_boundaries(CompileContext &ctx);
    void compile_pdf_convergence(CompileContext &ctx, pipeline::Observation &observations);
    void compile_pdf_mpi_halo(CompileContext &ctx, scheme::PdfScheme &pdf);
    void compile_pdf_diagnostics(const CompileContext &ctx);

} // namespace opencal
