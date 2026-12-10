#pragma once
// ============================================================================
//  convergence_builder.hpp — representation-neutral convergence assembly
// ============================================================================
//
//  Parses Execution.Convergence once and creates the monitor selected by the
//  config variant.  The caller supplies how to pull the current macro view
//  (PDF: distribution view, Moment: observation services), so the builder is
//  shared by both schemes.

#include <OpenCAL/core/config.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/observers/convergence_monitor.hpp>
#include <OpenCAL/pipeline/observation.hpp>

#include <string>

namespace opencal {
struct SimulationAssembly;
}

namespace opencal::pipeline {

/// @param spec        Parsed configuration (ConvergenceSpec + root view)
/// @param root        Full YAML view (reads Execution.Convergence.OutputPath)
/// @param sim         Assembly that receives the driver monitors
/// @param source      Pulls the current macro field for residual sampling
/// @param fluid_nodes Nodes used for the statistics; empty means whole view
/// @param output_dir  Case output directory for the CSV
void compile_convergence(const Config& spec,
                         cfg::View root,
                         SimulationAssembly& sim,
                         observers::MacroSource source,
                         core::span<const core::Index> fluid_nodes,
                         const std::string& output_dir,
                         Observation& observations);

} // namespace opencal::pipeline
