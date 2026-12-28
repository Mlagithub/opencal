#include <OpenCAL/pipeline/state_factory.hpp>

#include <OpenCAL/core/assert_policy.hpp>

#include <unordered_set>

namespace opencal::pipeline
{

    BlockMap StateFactory::create(SimulationAssembly::BlockState &block,
                                  const ModelDefinition &definition)
    {
        ASSERT_ENSURE(!definition.blocks.empty(), InvalidArgument, "ModelDefinition.blocks",
                      "a model must declare at least one storage block");

        std::unordered_set<std::string> names;
        const auto first = block.distributions.size();

        for (const auto &decl : definition.blocks)
        {
            ASSERT_ENSURE(!decl.name.empty(), InvalidArgument, "ModelDefinition.blocks.name",
                          "block name must not be empty");
            ASSERT_ENSURE(names.insert(decl.name).second, InvalidArgument,
                          "ModelDefinition.blocks.name", "block names must be unique");

            switch (decl.kind)
            {
            case BlockKind::Fluid:
            {
                if (decl.representation == RepresentationKind::Moment)
                {
                    auto &d =
                        block.add_moment_distribution(decl.name, decl.lattice, decl.has_force);
                    if (!decl.dynamics.empty())
                    {
                        d.collision_type = decl.dynamics;
                    }
                    break;
                }
                auto &d = block.add_fluid_distribution(decl.name, decl.lattice, decl.has_force,
                                                       decl.has_macro);
                if (!decl.dynamics.empty())
                {
                    d.collision_type = decl.dynamics;
                }
                break;
            }
            case BlockKind::Scalar:
            {
                ASSERT_ENSURE(!decl.scalar_fields.empty(), InvalidArgument,
                              "ModelDefinition.blocks.scalar_fields",
                              "a scalar block must name its scalar fields");
                auto &d = block.add_scalar_distribution(decl.name, decl.lattice, decl.scalar_fields,
                                                        decl.has_force, decl.has_macro);
                if (!decl.dynamics.empty())
                {
                    d.collision_type = decl.dynamics;
                }
                break;
            }
            default:
                ASSERT_ENSURE(false, InvalidArgument, "ModelDefinition.blocks.kind",
                              "unsupported block kind");
            }
        }

        BlockMap blocks;
        for (auto i = first; i < block.distributions.size(); ++i)
        {
            auto &d = block.distributions[i];
            blocks.emplace(d.name, &d);
        }
        return blocks;
    }

} // namespace opencal::pipeline
