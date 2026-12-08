#pragma once

#include <OpenCAL/physics/model_definition.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>

#include <string>
#include <unordered_map>

namespace opencal::pipeline {

using BlockMap =
    std::unordered_map<std::string, SimulationAssembly::Distribution*>;

/**
 * @brief Creates the storage blocks a model declares.
 *
 * The factory is the only place that turns ModelDefinition into distributions.
 * Models keep ownership of parameter derivation and initial values, but not of
 * storage layout, so a different representation can reuse the same declaration.
 */
class StateFactory {
public:
    static BlockMap create(SimulationAssembly& sim,
                           const ModelDefinition& definition);
};

} // namespace opencal::pipeline
