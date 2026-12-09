#pragma once
// ============================================================================
//  compile_case.hpp — cold-path compilation entry point
// ============================================================================
//
//  `Simulation` is only a facade: it owns the lifecycle and the run loop.
//  Everything that turns a `Config` + model into a runnable `SimulationAssembly`
//  lives here, so the facade file stays small and the compile phases can be
//  read (and tested) on their own.

#include <string>

namespace opencal {

struct Config;
class IPhysicsModel;
struct SimulationAssembly;

/// Fill `sim` from `config` and `model`: preprocessing, materials, MPI
/// decomposition, common storage, scheme construction, observers and the
/// termination strategy.  Cold path only; must be called once per assembly.
void compile_case(const Config &config,
                  IPhysicsModel &model,
                  SimulationAssembly &sim,
                  const std::string &output_dir);

} // namespace opencal
