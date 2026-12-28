#pragma once
// ============================================================================
//  IPhysicsModel.hpp — physical model abstraction interface (cold-path only)
// ============================================================================
//
//  IPhysicsModel defines the contract for LBM physical models.
//  It is called once during initialization — NEVER in the time-stepping loop.
//
//  Contract:
//    name() / description() / supported_dimensions()  → metadata
//    configure(view)                                   → YAML → parameters
//    definition()                                      → storage declaration
//    coupling_specs() / scalar_boundaries()            → declared needs
//    initialize_fields(block, blocks, spec, zones)     → initial values only
//    configure_schemes(block, blocks)                  → cold-path scheme config
//    physics_config()                                  → cfg::View for pipeline
//
//  Models declare storage and cold-path needs; the pipeline allocates blocks,
//  builds schemes and registers sweeps.  Models only write initial values and
//  configure already-created objects.

#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/config.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/initialization/initial_condition.hpp>
#include <OpenCAL/physics/model_definition.hpp>
#include <OpenCAL/pipeline/distribution_spec.hpp>
#include <OpenCAL/pipeline/state_factory.hpp>

#include <configweave/config.h>

#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace opencal
{

    // Forward declarations
    struct SimulationAssembly;
    struct Config;

    namespace preprocessing
    {
        struct ZoneDescriptor;
        class DistanceField;
    } // namespace preprocessing

    /// Lattice-unit transport coefficients derived from the model's Physics
    /// parameters.  Representation builders consume this instead of re-parsing
    /// Physics.Re / Physics.LatticeVelocity themselves.
    struct TransportCoefficients
    {
        /// Kinematic viscosity in lattice units.
        core::real_t nu = 0;
        /// Relaxation time tau = 3 nu + 1/2.
        core::real_t tau() const
        {
            return core::real_t(3) * nu + core::real_t(0.5);
        }
        core::real_t omega() const
        {
            return core::real_t(1) / tau();
        }
    };

    // ============================================================================
    //  IPhysicsModel — physical model abstraction (cold-path only)
    // ============================================================================

    class IPhysicsModel
    {
      public:
        virtual ~IPhysicsModel() = default;

        // ── Metadata ──────────────────────────────────────────────────────

        virtual std::string_view name() const = 0;
        virtual std::string_view description() const = 0;
        virtual std::vector<int> supported_dimensions() const
        {
            return {2, 3};
        }

        // ── Configuration ──────────────────────────────────────────────────

        /// Extract and validate physics parameters from the full YAML config.
        /// Models read Physics.* and Materials.* sections.
        virtual void configure(cfg::View full_config) = 0;

        /// Return the physics sub-view stored during configure().
        /// Used by the pipeline to call dynamics->configure(cfg) on default dynamics.
        virtual cfg::View physics_config() const
        {
            return cfg::View{nullptr};
        }

        /// Primary lattice tag (used by MPI halo topology before distributions exist).
        virtual LatticeTag primary_lattice() const = 0;

        /// Cold-path storage declaration; allocation happens in the state factory.
        virtual ModelDefinition definition() const = 0;

        /// Lattice-unit transport coefficients for this spec.  Returning
        /// nullopt means the model does not expose them; a representation
        /// builder that needs them rejects such a model explicitly.
        virtual std::optional<TransportCoefficients> transport(const Config & /*spec*/) const
        {
            return std::nullopt;
        }

        /// Inter-distribution couplings the model needs.  The pipeline applies
        /// them through the interaction registry; the model never touches the
        /// scheduler.
        virtual std::vector<CouplingSpec> coupling_specs() const
        {
            return {};
        }

        /// Typed boundary conditions on auxiliary blocks.
        virtual std::vector<ScalarBoundarySpec> scalar_boundaries() const
        {
            return {};
        }

        // ── Initialization & assembly ─────────────────────────────────────

        /// Write initial values and bind channels into one already-allocated
        /// block.  Storage allocation, scheme construction and sweep
        /// registration are owned by the pipeline.  The hook is called once per
        /// locally owned block, so it must not assume a rank-wide array.
        virtual void initialize_fields(SimulationAssembly::BlockState &block,
                                       const pipeline::BlockMap &blocks, const Config &spec,
                                       const std::vector<preprocessing::ZoneDescriptor> &zones,
                                       const preprocessing::DistanceField *sdf = nullptr) const = 0;

        /// Representation-neutral default initial state.
        /// The pipeline resets `fields` to the uniform rest state before
        /// calling this, then projects the result into PDF or moment storage.
        /// Models with non-uniform defaults override this hook; models whose
        /// default is representation-specific keep it in initialize_fields().
        virtual void initialize_default_state(const Config & /*spec*/,
                                              initialization::InitialFieldSet &fields) const
        {
            for (core::Index i = 0; i < fields.n; ++i)
            {
                fields.rho[i] = core::RHO_0;
                for (auto &component : fields.u)
                    component[i] = core::real_t(0);
            }
        }

        /// Configure the schemes the pipeline created from definition(), for one
        /// block at a time.
        virtual void configure_schemes(SimulationAssembly::BlockState &block,
                                       const pipeline::BlockMap &blocks) const
        {
            (void)block;
            (void)blocks;
        }
    };

    // ============================================================================
    //  Model registry — one generic core::Registry, keyed by name + lattice
    // ============================================================================

    /// One entry per (model name, supported lattice) pair.
    using ModelKey = core::Key<std::string, LatticeTag>;

    using ModelRegistry = core::Registry<ModelKey, std::unique_ptr<IPhysicsModel>, cfg::View>;

    /// Builds a model: default-construct, then let it read the configuration.
    /// Models have no constructor arguments, so core::Registrar (which forwards
    /// constructor arguments) does not apply; registrations use
    /// OPENCAL_REGISTER_BUILDER with this function instead.
    template <typename ImplType> std::unique_ptr<IPhysicsModel> make_model(cfg::View config)
    {
        auto model = std::make_unique<ImplType>();
        model->configure(config);
        return model;
    }

} // namespace opencal
