#pragma once
// ============================================================================
//  observer_compiler.hpp — representation-agnostic user observer compilation
// ============================================================================
//
//  One loop for both representations:
//    - generic keys (interval, output_path) are parsed here, once;
//    - observers self-configure from their own cfg::View and the common
//      capability bundle;
//    - lattice-templated PDF observers are created by a small PDF-only
//      fallback, kept out of the builders.

#include <configweave/config.h>

#include <string>

namespace opencal {

struct Config;
struct SimulationAssembly;

namespace preprocessing {
struct PreprocessingResult;
}

namespace pipeline {

class ObservationPlan;

void compile_configured_observers(
    const Config& config,
    cfg::View root,
    SimulationAssembly& sim,
    const preprocessing::PreprocessingResult& prep,
    const std::string& output_dir,
    ObservationPlan& observations);

} // namespace pipeline
} // namespace opencal
