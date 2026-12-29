// ============================================================================
//  moment_dispatch.cpp — lattice/SGS selection and scheme construction
// ============================================================================
//
//  Instantiates one MomentAssembler per supported lattice and subgrid model
//  and registers the moment builder with SchemeRegistry.  The assembler
//  template bodies are explicitly instantiated in moment_builder.cpp.

#include <OpenCAL/core/config.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/dynamics/capability_table.hpp>
#include <OpenCAL/dynamics/physics_config.hpp>
#include <OpenCAL/dynamics/registered_models.hpp>
#include <OpenCAL/dynamics/sgs/smagorinsky_sgs.hpp>
#include <OpenCAL/dynamics/sgs/wale_sgs.hpp>
#include <OpenCAL/interfaces/IStepScheme.hpp>
#include <OpenCAL/physics/IPhysicsModel.hpp>
#include <OpenCAL/pipeline/level_transfer.hpp>
#include <OpenCAL/pipeline/moment/moment_observation_services.hpp>
#include <OpenCAL/pipeline/observation.hpp>
#include <OpenCAL/pipeline/scheme_registry.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>
#include <OpenCAL/scheme/moment_scheme.hpp>

#include <paramweave/parameter.h>

#include <memory>
#include <string>
#include <utility>

#include "../compile_phases.hpp"
#include "../representation_compiler.hpp"
#include "moment_assembler.hpp"

namespace opencal
{
    namespace
    {
        /// Construct one concrete moment assembler and lower it into a scheme.
        template <class Lattice, class SgsModel>
        std::shared_ptr<core::IStepScheme> assemble_moment_scheme(
            const Config &spec, cfg::View root, const IPhysicsModel &model,
            const preprocessing::PreprocessingResult &prep, SimulationAssembly &assembly,
            const std::string &output_dir, pipeline::Observation &observations,
            const dynamics::NormalizedPhysics &physics,
            const core::Vector<core::real_t, 3> &body_force, SgsModel sgs)
        {
            if (!assembly.fine_level)
                return pipeline::MomentAssembler<Lattice, SgsModel>(
                           spec, root, model, prep, assembly, output_dir, observations, physics,
                           body_force, sgs)
                    .build();

            using SchemeT = scheme::MomentScheme<Lattice, core::real_t, core::real_t, SgsModel>;
            pipeline::Observation scratch_observations;
            SimulationAssembly &fine_assembly = *assembly.fine_level;
            // A lattice body force is a per-step velocity increment in lattice
            // units: a_f = F * dt^2 / dx.  The fine level divides both dt and dx
            // by the refinement ratio, so the same physical acceleration needs
            // F_fine = F_coarse / ratio.
            const int ratio =
                fine_assembly.refinement_ratio > 1 ? fine_assembly.refinement_ratio : 2;
            const core::Vector<core::real_t, 3> fine_body_force =
                body_force * (core::real_t(1) / static_cast<core::real_t>(ratio));
            // Build the fine level first: its observation services must exist
            // before the coarse level compiles its observers, because composite
            // sampling derives its targets from both levels.
            auto fine = pipeline::MomentAssembler<Lattice, SgsModel>(
                            spec, root, model, prep, fine_assembly, output_dir,
                            scratch_observations, physics, fine_body_force, sgs)
                            .build();
            auto *fine_scheme = dynamic_cast<SchemeT *>(fine.get());
            ASSERT_ENSURE(fine_scheme != nullptr, ConfigValidationFailed, "Domain.Refinement",
                          "the fine level must be a Moment scheme of the configured lattice and "
                          "subgrid model");
            {
                const GridSpec &fine_grid = fine_scheme->engine().grid_spec();
                const int fine_dim = fine_grid.Nz > 1 ? 3 : 2;
                fine_assembly.observation_services = std::make_shared<
                    pipeline::moment::MomentObservationServices<Lattice, SgsModel>>(
                    fine_scheme->engine(), fine_grid.Nx * fine_grid.Ny * fine_grid.Nz, fine_dim,
                    fine_grid.Nx, fine_grid.Ny, fine_grid.Nz);
            }

            auto coarse = pipeline::MomentAssembler<Lattice, SgsModel>(
                              spec, root, model, prep, assembly, output_dir, observations, physics,
                              body_force, sgs)
                              .build();
            auto *coarse_scheme = dynamic_cast<SchemeT *>(coarse.get());
            ASSERT_ENSURE(coarse_scheme != nullptr, ConfigValidationFailed, "Domain.Refinement",
                          "the coarse level must be a Moment scheme of the configured lattice and "
                          "subgrid model");
            ASSERT_ENSURE(assembly.hierarchy_forest != nullptr, ConfigValidationFailed,
                          "Domain.Refinement", "refinement hierarchy forest is missing");

            using Sync = pipeline::MomentLevelSynchronizer<typename SchemeT::engine_t>;
            auto synchronizer = std::make_shared<Sync>(
                coarse_scheme->engine(), fine_scheme->engine(),
                core::real_t(1) / coarse_scheme->engine().omega(),
                core::real_t(1) / fine_scheme->engine().omega(), assembly.use_mpi);
            assembly.auxiliary_scheme = fine;
            assembly.driver->configure_levels(
                *assembly.hierarchy_forest, {{0, coarse.get()}, {1, fine.get()}},
                [synchronizer]() { synchronizer->synchronize(); },
                [synchronizer]() { synchronizer->begin_coarse_step(); },
                [synchronizer](int /*level*/, int substep, int substeps)
                { synchronizer->interpolate_fine(substep, substeps); });
            return coarse;
        }

        /// Select the concrete subgrid model the validated configuration asks for.
        /// The model type threads through the engine, block, halo strategy and
        /// observability adapter, so the choice has to be made here rather than inside
        /// the assembly body where it would be erased behind a runtime branch.
        template <class Lattice>
        std::shared_ptr<core::IStepScheme> dispatch_moment_scheme(
            const Config &spec, cfg::View root, const IPhysicsModel &model,
            const preprocessing::PreprocessingResult &prep, SimulationAssembly &assembly,
            const std::string &output_dir, pipeline::Observation &observations,
            const dynamics::NormalizedPhysics &physics,
            const core::Vector<core::real_t, 3> &body_force)
        {
            switch (physics.sgs)
            {
            case SgsVariant::None:
                return assemble_moment_scheme<Lattice, dynamics::relaxation::NoSgs>(
                    spec, root, model, prep, assembly, output_dir, observations, physics,
                    body_force, dynamics::relaxation::NoSgs{});
            case SgsVariant::Smagorinsky:
                return assemble_moment_scheme<Lattice, dynamics::SmagorinskySgs>(
                    spec, root, model, prep, assembly, output_dir, observations, physics,
                    body_force, dynamics::SmagorinskySgs(physics.smagorinsky_cs));
            case SgsVariant::Wale:
                return assemble_moment_scheme<Lattice, dynamics::WaleSgs>(
                    spec, root, model, prep, assembly, output_dir, observations, physics,
                    body_force, dynamics::WaleSgs(physics.wale_cw));
            }
            ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Sgs",
                          "the Moment representation does not implement this SGS "
                          "selection");
            return nullptr;
        }

    } // namespace

    namespace pipeline
    {

        std::shared_ptr<core::IStepScheme> build_moment_scheme(SchemeBuildContext &ctx)
        {
            const Config &spec = ctx.spec;
            cfg::View root = ctx.root;
            const IPhysicsModel &model = ctx.model;
            const preprocessing::PreprocessingResult &prep = ctx.prep;
            SimulationAssembly &assembly = ctx.assembly;
            const std::string &output_dir = ctx.output_dir;
            Observation &observations = ctx.observations;

            const int dim = spec.grid.Nz <= 1 ? 2 : 3;
            LatticeTag tag = dim == 2 ? LatticeTag::D2Q9 : LatticeTag::D3Q27;

            const std::string requested =
                paramweave::get_if_present<paramweave::PhysicsLatticeKey>(root).value_or(
                    std::string{});
            if (!requested.empty())
            {
                if (requested == "D2Q9")
                    tag = LatticeTag::D2Q9;
                else if (requested == "D3Q19")
                    tag = LatticeTag::D3Q19;
                else if (requested == "D3Q27")
                    tag = LatticeTag::D3Q27;
                else
                    ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Lattice",
                                  "Moment supports D2Q9/D3Q19/D3Q27, got '" + requested + "'");
                ASSERT_ENSURE(lattice_d(tag) == dim, ConfigValidationFailed, "Physics.Lattice",
                              "lattice dimension does not match the grid");
            }

            // Resolve and validate the physics selection once before instantiating a
            // subgrid model, so an illegal combination is rejected before any block or
            // halo structure is built and every backend sees the same capability rules.
            const dynamics::NormalizedPhysics physics = dynamics::parse_physics_config(root);
            const core::Vector<core::real_t, 3> body_force =
                core::Vector<core::real_t, 3>::from_config(
                    paramweave::get_or_default<paramweave::PhysicsBodyforceKey>(root));
            bool has_body_force = false;
            for (int d = 0; d < dim; ++d)
                has_body_force = has_body_force || body_force[d] != core::real_t(0);
            dynamics::validate_physics(RepresentationKind::Moment, tag, physics, spec.backend,
                                       has_body_force);

            switch (tag)
            {
            case LatticeTag::D2Q9:
                return dispatch_moment_scheme<core::lattice::D2Q9>(
                    spec, root, model, prep, assembly, output_dir, observations, physics,
                    body_force);
            case LatticeTag::D3Q19:
                return dispatch_moment_scheme<core::lattice::D3Q19>(
                    spec, root, model, prep, assembly, output_dir, observations, physics,
                    body_force);
            case LatticeTag::D3Q27:
                return dispatch_moment_scheme<core::lattice::D3Q27>(
                    spec, root, model, prep, assembly, output_dir, observations, physics,
                    body_force);
            default:
                ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Lattice",
                              "unsupported lattice for the Moment representation");
            }
            return nullptr;
        }

        const RepresentationCompiler &moment_representation_compiler()
        {
            static const RepresentationCompiler compiler{
                RepresentationKind::Moment, &build_moment_scheme, &prepare_refined_fine_level};
            return compiler;
        }

    } // namespace pipeline

} // namespace opencal
