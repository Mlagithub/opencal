#pragma once
// ============================================================================
//  observer_factory_registry.hpp — Registry for observer construction
// ============================================================================
//
//  Replaces the monolithic if-else chain in compile_observers() with a
//  self-registration pattern matching GpuBoundaryRegistry and ComponentFactory.
//
//  Each observer type registers a factory function at static-init time.
//  Factory functions receive the full compilation context and return a
//  constructed observer (or nullptr on failure).
//
//  Registration (in observer header, at namespace scope):
//    static const auto _reg_<name> = ObserverFactoryRegistry::registrar(
//        "ObserverName", [](auto& args) -> std::shared_ptr<IObserver> { ... });

#include <OpenCAL/core/interfaces/ObserverConfig.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/field_view.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/index_lists.hpp>
#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>
#include <OpenCAL/pipeline/distribution_spec.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace opencal {

// fwd
struct SimulationSpec;

namespace pipeline {

// ============================================================================
//  ObserverFactoryArgs — bundled compilation context for factory functions
// ============================================================================

struct ObserverFactoryArgs {
    cfg::View             config;              // observer's YAML sub-object
    core::Index           interval;
    std::string           output_path;
    SimulationAssembly&   sim;
    const SimulationSpec& spec;
    const preprocessing::PreprocessingResult& prep;
    const domain::IndexLists& idx_lists;
    pipeline::Scheduler&  scheduler;
};

// ============================================================================
//  ObserverFactoryRegistry (header-only)
// ============================================================================

class ObserverFactoryRegistry {
public:
    using Creator = std::function<std::shared_ptr<core::IObserver>(
        const ObserverFactoryArgs&)>;

    static ObserverFactoryRegistry& instance()
    {
        static ObserverFactoryRegistry reg;
        return reg;
    }

    /// Register a creator function for the given observer type.
    bool regist(std::string_view name, Creator creator)
    {
        return creators_.emplace(std::string(name), std::move(creator)).second;
    }

    /// Create an observer by name.  Returns nullptr if not found.
    std::shared_ptr<core::IObserver> create(
        std::string_view name, const ObserverFactoryArgs& args) const
    {
        auto it = creators_.find(name);
        if (it == creators_.end())
            return nullptr;
        return it->second(args);
    }

    /// For diagnostics: list all registered observer types.
    std::vector<std::string> names() const
    {
        std::vector<std::string> result;
        result.reserve(creators_.size());
        for (const auto& [k, _] : creators_)
            result.push_back(k);
        return result;
    }

private:
    ObserverFactoryRegistry() = default;
    std::map<std::string, Creator, std::less<>> creators_;
};

// ============================================================================
//  Registrar helper — static-init-time registration
// ============================================================================

struct ObserverFactoryRegistrar {
    ObserverFactoryRegistrar(std::string_view name,
                             ObserverFactoryRegistry::Creator creator)
    {
        ObserverFactoryRegistry::instance().regist(name, std::move(creator));
    }
};

} // namespace pipeline
} // namespace opencal
