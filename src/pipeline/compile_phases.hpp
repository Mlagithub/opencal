#pragma once
// ============================================================================
//  compile_phases.hpp — shared cold-path compile phases
// ============================================================================
//
//  These phases are representation-independent: grid and zone preprocessing,
//  material tables, MPI decomposition and common storage allocation.  The
//  compile_case orchestration calls them in order and then hands control to
//  the selected representation's builder.

#include <OpenCAL/domain/domain_decomposer.hpp>

#include "compile_context.hpp"

namespace opencal
{
    void compile_preprocessing(CompileContext &ctx);
    void compile_materials(CompileContext &ctx);
    void compile_mpi_decomposition(CompileContext &ctx);
    void compile_common_storage(CompileContext &ctx);

    /// Parse and validate a static refinement configuration.  Returns false
    /// when the case has no refinement block.
    bool parse_refinement_spec(CompileContext &ctx, domain::RefinementSpec &out);

    /// Build the level-1 assembly of a static refinement case: fine global
    /// grid, viscosity-matched relaxation rate and its own common storage.
    void prepare_refined_fine_level(CompileContext &ctx);
} // namespace opencal
