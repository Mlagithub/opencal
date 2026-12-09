#pragma once
// ============================================================================
//  observer_factory_args.hpp — compilation context for observer factories
// ============================================================================
//
//  Observers are constructed by the generic core::Registry; this struct is
//  the bundle of compile-time objects their configure() step needs.

#include <OpenCAL/core/config_utils.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/index_lists.hpp>
#include <OpenCAL/observers/observation_services.hpp>
#include <OpenCAL/pipeline/distribution_spec.hpp>
#include <OpenCAL/pipeline/driver.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>

#include <configweave/config.h>

#include <string>
#include <vector>

namespace opencal {

struct Config;

namespace pipeline {

/// One `Execution.Observers` entry.  Observers read their own parameters from
/// `config`, so no per-observer mirror type is needed.
struct ObserverEntry {
    std::string type;
    cfg::View config{nullptr};
};

/// Parse `Execution.Observers` directly from the YAML root.
inline std::vector<ObserverEntry> parse_observers(cfg::View root)
{
    std::vector<ObserverEntry> entries;
    auto list = root.lookup("Execution.Observers");
    if (!list)
        return entries;
    auto array = list->array_view();
    if (!array)
        return entries;
    for (std::size_t i = 0; i < array->size(); ++i)
    {
        auto item = list->at(i);
        if (!item)
            continue;
        ObserverEntry entry;
        entry.type = core::get_val_or<std::string>(item.value(), "type",
                                                   std::string{});
        if (entry.type.empty())
            continue;
        entry.config = item.value();
        entries.push_back(std::move(entry));
    }
    return entries;
}

struct ObserverFactoryArgs {
    cfg::View             config;
    core::Index           interval;
    std::string           output_path;
    SimulationAssembly&   sim;
    const Config&         run_config;
    const preprocessing::PreprocessingResult& prep;
    const domain::IndexLists& idx_lists;
    Driver&               driver;
    /// Representation capabilities.  Common (macro) accessors are always
    /// available; optional extensions (moment) may return nullptr.
    observers::IObservationServices& services;
};

} // namespace pipeline
} // namespace opencal
