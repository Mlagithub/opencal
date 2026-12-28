#pragma once
// ============================================================================
//  scheme_registry.hpp — cold-path selection of an update scheme
// ============================================================================
//
//  A case names a representation (PDF / Moment).  The representation decides
//  the update scheme (Pdf → Pull, Moment → Home), so the registry is keyed by
//  RepresentationKind alone; there is no separate (representation, scheme)
//  key to keep in sync.
//
//  `SchemeBuildContext` is the bundle every builder receives.  The builders
//  are private members of the registry; callers only see `instance()`,
//  `create()` and the scheme-name helpers.
//
//  Builders run on the cold path only; the hot path has already been fixed by
//  the time a scheme is returned.

#include <OpenCAL/core/enums.hpp>
#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/interfaces/IStepScheme.hpp>

#include <configweave/config.h>

#include <memory>

namespace opencal
{
    struct SimulationAssembly;
    struct Config;
    struct CompileContext;
    class IPhysicsModel;

    namespace preprocessing
    {
        struct PreprocessingResult;
    }
} // namespace opencal

namespace opencal::pipeline
{

    class Observation;

    /// Everything a scheme builder needs.  `compile` is the typed in-flight
    /// compile state; representation builders that need it receive a non-null
    /// pointer from the assembler.
    struct SchemeBuildContext
    {
        const Config &spec;
        cfg::View root;
        IPhysicsModel &model;
        const preprocessing::PreprocessingResult &prep;
        SimulationAssembly &assembly;
        const std::string &output_dir;
        CompileContext *compile = nullptr;
        /// Cold-path observer collection.  Builders append the observers they can
        /// build (lattice-typed probes, user observers, convergence monitors);
        /// compile_case installs the whole collection on the driver afterwards.
        Observation &observations;
    };

    /// Representation → scheme builder.  One builder per representation.
    class SchemeRegistry
    {
      public:
        static SchemeRegistry &instance();

        bool contains(RepresentationKind representation) const;

        /// Builds the scheme selected by `ctx.spec.representation`.  Throws when
        /// the representation has no builder.
        std::shared_ptr<core::IStepScheme> create(SchemeBuildContext &ctx) const;

      private:
        using Registry = core::Registry<RepresentationKind, std::shared_ptr<core::IStepScheme>,
                                        SchemeBuildContext &>;

        SchemeRegistry();

        static std::shared_ptr<core::IStepScheme> build_pdf(SchemeBuildContext &);
        static std::shared_ptr<core::IStepScheme> build_moment(SchemeBuildContext &);

        Registry builders_;
    };

} // namespace opencal::pipeline
