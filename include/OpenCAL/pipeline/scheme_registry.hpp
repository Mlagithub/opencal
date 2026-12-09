#pragma once
// ============================================================================
//  scheme_registry.hpp — cold-path selection of an update scheme
// ============================================================================
//
//  A case names a representation (PDF / Moment) and an update scheme (Pull /
//  Home).  This registry maps that pair to a builder, so the
//  compiler never branches on a representation: it asks for a scheme and the
//  builder assembles it (and the observers that go with it).
//
//  Builders run on the cold path only; the hot path has already been fixed by
//  the time a scheme is returned.

#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/interfaces/IObserver.hpp>
#include <OpenCAL/interfaces/IStepScheme.hpp>

#include <configweave/config.h>

#include <memory>
#include <string_view>
#include <utility>
#include <vector>

namespace opencal {
struct SimulationAssembly;
struct Config;
struct CompileContext;
class IPhysicsModel;

namespace preprocessing {
struct PreprocessingResult;
}
} // namespace opencal

namespace opencal::pipeline {

class ObservationPlan;

SchemeKind scheme_kind_from_string(std::string_view name);
const char *to_string(SchemeKind kind);

/// Whether the representation and scheme may be combined at all.
bool is_combination_supported(RepresentationKind representation,
                              SchemeKind scheme);

/// Everything a scheme builder needs.  `compile` is the typed in-flight
/// compile state; representation builders that need it receive a non-null
/// pointer from the assembler.
struct SchemeBuildContext {
    const Config& spec;
    cfg::View root;
    IPhysicsModel& model;
    const preprocessing::PreprocessingResult& prep;
    SimulationAssembly& assembly;
    const std::string& output_dir;
    CompileContext* compile = nullptr;
    /// Cold-path observer collection.  Builders append the observers they can
    /// build (lattice-typed probes, user observers, convergence monitors);
    /// compile_case installs the whole plan on the driver afterwards.
    ObservationPlan& observations;
};

using SchemeKey = std::pair<RepresentationKind, SchemeKind>;
using SchemeRegistry =
    core::Registry<SchemeKey, std::shared_ptr<core::IStepScheme>,
                   SchemeBuildContext&>;

/// The registry instance lives beside the registrations in scheme_registry.cpp,
/// so linking any entry point below also links the builders.
SchemeRegistry& scheme_registry();

/// Builds the scheme selected by a case and appends its observers to
/// `ctx.observations`.  Throws on an unknown combination.
std::shared_ptr<core::IStepScheme> create_scheme(
    RepresentationKind representation, SchemeKind scheme,
    SchemeBuildContext& ctx);

/// Assemblers installed by the two representation front-ends.
std::shared_ptr<core::IStepScheme> build_pdf_scheme(SchemeBuildContext& ctx);
std::shared_ptr<core::IStepScheme> build_moment_scheme(SchemeBuildContext& ctx);

} // namespace opencal::pipeline
