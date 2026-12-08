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
#include <OpenCAL/core/representation_kind.hpp>
#include <OpenCAL/interfaces/IObserver.hpp>
#include <OpenCAL/interfaces/IStepScheme.hpp>

#include <configweave/config.h>

#include <memory>
#include <string_view>
#include <utility>
#include <vector>

namespace opencal {
struct SimulationAssembly;
struct SimulationSpec;
class IPhysicsModel;

namespace preprocessing {
struct PreprocessingResult;
}
} // namespace opencal

namespace opencal::pipeline {

/// Update schemes a case can request.  The value names the algorithm, not the
/// storage representation: a scheme is only valid with a compatible one.
enum class SchemeKind {
    Pull,
    Home
};

SchemeKind scheme_kind_from_string(std::string_view name);
const char *to_string(SchemeKind kind);

/// Whether the representation and scheme may be combined at all.
bool is_combination_supported(core::RepresentationKind representation,
                              SchemeKind scheme);

/// Everything a scheme builder needs.  `representation_state` is opaque to the
/// registry: the assembler that calls create() owns it (the PDF builder, for
/// example, receives the in-flight compile context).
struct SchemeBuildContext {
    SimulationSpec& spec;
    cfg::View root;
    IPhysicsModel& model;
    const preprocessing::PreprocessingResult& prep;
    SimulationAssembly& assembly;
    const std::string& output_dir;
    void* representation_state = nullptr;
};

struct SchemeBuildResult {
    std::shared_ptr<core::IStepScheme> scheme;
    std::vector<std::shared_ptr<core::IObserver>> observers;
};

using SchemeKey = std::pair<core::RepresentationKind, SchemeKind>;
using SchemeRegistry =
    core::Registry<SchemeKey, SchemeBuildResult, SchemeBuildContext&>;

/// The registry instance lives beside the registrations in scheme_registry.cpp,
/// so linking any entry point below also links the builders.
SchemeRegistry& scheme_registry();

/// Builds the scheme selected by a case.  Throws on an unknown combination.
SchemeBuildResult create_scheme(core::RepresentationKind representation,
                                SchemeKind scheme, SchemeBuildContext& ctx);

/// Assemblers installed by the two representation front-ends.
SchemeBuildResult build_pdf_scheme(SchemeBuildContext& ctx);
SchemeBuildResult build_moment_scheme(SchemeBuildContext& ctx);

} // namespace opencal::pipeline
