#pragma once
// ============================================================================
//  observer_factory_args.hpp — compilation context for observer factories
// ============================================================================
//
//  Observers are constructed by the generic core::Registry; this struct is
//  the bundle of compile-time objects their configure() step needs.

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/index_lists.hpp>
#include <OpenCAL/pipeline/distribution_spec.hpp>
#include <OpenCAL/pipeline/driver.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>

#include <configweave/config.h>

#include <string>

namespace opencal {

struct SimulationSpec;

namespace pipeline {

struct ObserverFactoryArgs {
    cfg::View             config;
    core::Index           interval;
    std::string           output_path;
    SimulationAssembly&   sim;
    const SimulationSpec& spec;
    const preprocessing::PreprocessingResult& prep;
    const domain::IndexLists& idx_lists;
    Driver&               driver;
};

} // namespace pipeline
} // namespace opencal
