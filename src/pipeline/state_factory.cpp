#include <OpenCAL/pipeline/state_factory.hpp>

#include <OpenCAL/core/assert_policy.hpp>

#include <unordered_set>

namespace opencal::pipeline {

BlockMap StateFactory::create(SimulationAssembly& sim,
                              const ModelDefinition& definition)
{
    ASSERT_ENSURE(!definition.blocks.empty(), InvalidArgument,
                  "ModelDefinition.blocks",
                  "a model must declare at least one storage block");

    std::unordered_set<std::string> names;
    const auto first = sim.distributions.size();

    for (const auto& block : definition.blocks) {
        ASSERT_ENSURE(!block.name.empty(), InvalidArgument,
                      "ModelDefinition.blocks.name",
                      "block name must not be empty");
        ASSERT_ENSURE(names.insert(block.name).second, InvalidArgument,
                      "ModelDefinition.blocks.name",
                      "block names must be unique");

        switch (block.kind) {
        case BlockKind::Fluid: {
            if (block.representation == core::RepresentationKind::Moment) {
                auto& d = sim.add_moment_distribution(block.name, block.lattice);
                if (!block.dynamics.empty()) {
                    d.collision_type = block.dynamics;
                }
                break;
            }
            auto& d = sim.add_fluid_distribution(
                block.name, block.lattice, block.has_force, block.has_macro);
            if (!block.dynamics.empty()) {
                d.collision_type = block.dynamics;
            }
            break;
        }
        case BlockKind::Scalar: {
            ASSERT_ENSURE(!block.scalar_fields.empty(), InvalidArgument,
                          "ModelDefinition.blocks.scalar_fields",
                          "a scalar block must name its scalar fields");
            auto& d = sim.add_scalar_distribution(
                block.name, block.lattice, block.scalar_fields,
                block.has_force, block.has_macro);
            if (!block.dynamics.empty()) {
                d.collision_type = block.dynamics;
            }
            break;
        }
        default:
            ASSERT_ENSURE(false, InvalidArgument,
                          "ModelDefinition.blocks.kind",
                          "unsupported block kind");
        }
    }

    BlockMap blocks;
    for (auto i = first; i < sim.distributions.size(); ++i) {
        auto& d = sim.distributions[i];
        blocks.emplace(d.name, &d);
    }
    return blocks;
}

} // namespace opencal::pipeline
