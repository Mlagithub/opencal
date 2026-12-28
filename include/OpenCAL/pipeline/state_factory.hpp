#pragma once

#include <OpenCAL/physics/model_definition.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>

#include <string>
#include <unordered_map>

namespace opencal::pipeline
{

    using BlockMap = std::unordered_map<std::string, SimulationAssembly::Distribution *>;

    /**
     * @brief Creates the storage blocks a model declares.
     *
     * The factory is the only place that turns ModelDefinition into distributions.
     * Models keep ownership of parameter derivation and initial values, but not of
     * storage layout, so a different representation can reuse the same declaration.
     */
    class StateFactory
    {
      public:
        /// 存储按块分配：同一份模型声明在每个块上各自实例化一次。
        static BlockMap create(SimulationAssembly::BlockState &block,
                               const ModelDefinition &definition);
    };

} // namespace opencal::pipeline
