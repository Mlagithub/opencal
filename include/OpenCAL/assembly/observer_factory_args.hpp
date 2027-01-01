#pragma once
// ============================================================================
//  observer_factory_args.hpp — compilation bundle passed to observers
// ============================================================================
//
//  Lives in the assembly layer because every observer's configure() reads it,
//  while the pipeline layer above owns compiling and installing the observers.
//  Members are references to already-declared types, so this header stays
//  light and only forward-declares the pipeline-side owners.

#include <OpenCAL/core/types.hpp>

#include <configweave/config.h>

#include <string>

namespace opencal
{

    struct Config;
    struct SimulationAssembly;

    namespace preprocessing
    {
        struct PreprocessingResult;
    }

    namespace observers
    {
        class IObservationServices;
    }

    namespace pipeline
    {

        class Driver;

        /// Compilation bundle received by every observer's `configure()`.
        struct ObserverFactoryArgs
        {
            cfg::View config;
            core::Index interval;
            std::string output_path;
            /// Root output directory.  Observers that own several files (snapshots)
            /// build their own output manager from it.
            std::string output_dir;
            SimulationAssembly &sim;
            const Config &run_config;
            const preprocessing::PreprocessingResult &prep;
            Driver &driver;
            /// Representation capabilities.  Common (macro) accessors are always
            /// available; optional extensions (moment) may return nullptr.
            observers::IObservationServices &services;
        };

    } // namespace pipeline
} // namespace opencal
