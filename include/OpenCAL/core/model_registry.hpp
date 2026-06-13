#pragma once
// ============================================================================
//  model_registry.hpp — runtime physics model factory
// ============================================================================
//
//  ModelRegistry maps (model_name, LatticeTag) → model factory.
//  Models self-register at static-init time via explicit template instantiation.
//
//  detect_lattice() infers the lattice tag from YAML configuration:
//    1. Physics.Lattice explicit field
//    2. Zone AABB dimensionality (3D → D3Q19, 2D → D2Q9)

#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/config_utils.hpp>
#include <configweave/config.h>

#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/core/assert_policy.hpp>

namespace opencal {

// Forward
class IPhysicsModel;

// ============================================================================
//  detect_lattice — infer LatticeTag from YAML config
// ============================================================================

LatticeTag detect_lattice(cfg::View root_view);

// ============================================================================
//  ModelRegistry — singleton factory
// ============================================================================

class ModelRegistry {
public:
    using Creator = std::function<std::unique_ptr<IPhysicsModel>(cfg::View)>;

    static ModelRegistry& instance() {
        static ModelRegistry reg;
        return reg;
    }

    /// Register a model creator for a specific lattice tag.
    void regist(const std::string& model_name, LatticeTag tag, Creator creator) {
        registry_[model_name][tag] = std::move(creator);
    }

    /// Create a model instance.  Lattice tag is detected from the full config;
    /// the full config is passed to configure() so models can read Physics
    /// and Materials sections.
std::unique_ptr<IPhysicsModel> create(
        const std::string& model_name,
        cfg::View full_config) const;

    /// Query registered model names (for diagnostics).
std::vector<std::string> model_names() const;

private:
    std::unordered_map<std::string,
        std::unordered_map<LatticeTag, Creator>> registry_;
};

// ============================================================================
//  ModelRegistrar — static variable, constructor → auto-register
// ============================================================================
//  Usage (at namespace scope, after the class is fully defined):
//    static const ModelRegistrar<IsothermalFlowModel<D2Q9>>
//        _reg_iso_d2q9{ "IsothermalFlow", LatticeTag::D2Q9 };
//
//  Same pattern as ComponentRegistrar: one declaration, construct → registered.

template <typename ImplType>
struct ModelRegistrar {
    ModelRegistrar(const std::string& name, LatticeTag tag) {
        ModelRegistry::instance().regist(name, tag,
            [](cfg::View v) -> std::unique_ptr<IPhysicsModel> {
                auto m = std::make_unique<ImplType>();
                m->configure(v);
                return m;
            });
    }
};

} // namespace opencal
