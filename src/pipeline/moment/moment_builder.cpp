// ============================================================================
//  moment_builder.cpp — compile-time construction of the moment engine
// ============================================================================
//
//  This file owns only the moment lowering: it binds the shared moment
//  storage to the HOME engine, applies the moment-specific boundaries, and
//  appends its observers to the run's Observation collection.  Storage allocation,
//  default and explicit initial conditions live in the common compile phases.

#include <OpenCAL/backend/executor.hpp>
#include <OpenCAL/backend/moment_gpu.hpp>
#include <OpenCAL/boundaries/boundary_capabilities.hpp>
#include <OpenCAL/boundaries/moment/boundary_kind_traits.hpp>
#include <OpenCAL/boundaries/zone_boundary.hpp>
#include <OpenCAL/communication/global_reduce.hpp>
#include <OpenCAL/communication/halo_transport.hpp>
#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/config/lbm_keys.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/domain/block_geometry.hpp>
#include <OpenCAL/domain/grid_classifier.hpp>
#include <OpenCAL/dynamics/capability_table.hpp>
#include <OpenCAL/dynamics/material_property.hpp>
#include <OpenCAL/dynamics/moment_collision_operator.hpp>
#include <OpenCAL/dynamics/physics_config.hpp>
#include <OpenCAL/dynamics/registered_models.hpp>
#include <OpenCAL/dynamics/sgs/smagorinsky_sgs.hpp>
#include <OpenCAL/dynamics/sgs/wale_sgs.hpp>
#include <OpenCAL/initialization/projector.hpp>
#include <OpenCAL/interfaces/IObserver.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/observers/block_sampling.hpp>
#include <OpenCAL/observers/sampling.hpp>
#include <OpenCAL/physics/IPhysicsModel.hpp>
#include <OpenCAL/pipeline/interaction_registry.hpp>
#include <OpenCAL/pipeline/level_transfer.hpp>
#include <OpenCAL/pipeline/model_boundary_builder.hpp>
#include <OpenCAL/pipeline/moment/moment_block_projector.hpp>
#include <OpenCAL/pipeline/moment/moment_halo_exchange.hpp>
#include <OpenCAL/pipeline/moment/moment_observation_services.hpp>
#include <OpenCAL/pipeline/observation.hpp>
#include <OpenCAL/pipeline/pdf/halo_pack_cpu.hpp>
#include <OpenCAL/pipeline/scheme_registry.hpp>
#include <OpenCAL/pipeline/simulation.hpp>
#include <OpenCAL/pipeline/state_factory.hpp>
#include <OpenCAL/pipeline/sweeps.hpp>
#include <OpenCAL/preprocessing/cut_link_plan.hpp>
#include <OpenCAL/scheme/moment_scheme.hpp>
#include <OpenCAL/scheme/pdf_scheme.hpp>

#include <paramweave/parameter.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "../convergence_builder.hpp"
#include "moment_assembler.hpp"

namespace opencal
{

    namespace
    {
        /// Report a local validation failure only after every rank has reported
        /// whether its own validation passed, so one rank cannot throw while the
        /// others continue into a collective.
        void agree_local_error(bool use_mpi, const char *context, const std::string &local_error)
        {
            if (use_mpi)
            {
                const bool all_ok = communication::global_land(local_error.empty());
                if (!all_ok)
                    ASSERT_ENSURE(false, ConfigValidationFailed, context,
                                  local_error.empty() ? "local validation failed on another rank"
                                                      : local_error);
            }
            else if (!local_error.empty())
            {
                ASSERT_ENSURE(false, ConfigValidationFailed, context, local_error);
            }
        }

        /// Run one local validation action, then agree on its outcome across ranks.
        template <class Action>
        void validate_symmetrically(bool use_mpi, const char *context, Action &&action)
        {
            std::string local_error;
            try
            {
                action();
            }
            catch (const std::exception &error)
            {
                local_error = error.what();
            }
            agree_local_error(use_mpi, context, local_error);
        }

        /// Global flat indices of the local blocks' owned inner cells carrying the
        /// requested flag, sorted so a multi-block rank sees the same order as the
        /// single global node list it replaces.
        std::vector<core::Index> collect_local_zone_nodes(
            const SimulationAssembly &assembly, const domain::GridGeometry &global_geometry,
            NodeFlag flag_type)
        {
            std::vector<core::Index> nodes;
            for (const auto &block_state : assembly.blocks)
            {
                if (!block_state.flag_field)
                    continue;
                const domain::BlockDomain block_domain = block_state.domain();
                const domain::BlockGeometry geometry(block_domain, global_geometry);
                geometry.for_each_inner_cell(
                    [&](const core::LatticeIndex &, const core::LatticeIndex &global_cell,
                        core::Index local_index)
                    {
                        if (!global_geometry.box().contains(global_cell))
                            return;
                        if (block_state.flag_field->get_flag(local_index) == flag_type)
                            nodes.push_back(global_geometry.flat_index(global_cell));
                    });
            }
            std::sort(nodes.begin(), nodes.end());
            nodes.erase(std::unique(nodes.begin(), nodes.end()), nodes.end());
            return nodes;
        }

        dynamics::CouplingKind coupling_kind_of(const CouplingSpec &spec)
        {
            return std::visit(
                [](const auto &value) -> dynamics::CouplingKind
                {
                    using T = std::decay_t<decltype(value)>;
                    if constexpr (std::is_same_v<T, PseudopotentialCoupling>)
                        return dynamics::CouplingKind::Pseudopotential;
                    else if constexpr (std::is_same_v<T, BoussinesqCoupling>)
                        return dynamics::CouplingKind::Boussinesq;
                    else
                        return dynamics::CouplingKind::PhaseField;
                },
                spec);
        }

        /// Small sweep that runs one cold-path action at a scheduled phase.
        class FunctionSweep final : public core::ISweep
        {
          public:
            explicit FunctionSweep(std::function<void()> action) : action_(std::move(action))
            {
            }

            void execute(int /*parity*/, core::Index /*step*/) override
            {
                if (action_)
                    action_();
            }

          private:
            std::function<void()> action_;
        };

        /// Zero-copy macroscopic view over one moment layer.  The moment macro
        /// buffer is component-major with unit alignment, so rho/u pointers can be
        /// handed to a PDF scalar collision directly instead of copying the field.
        template <int D, class MacroT, class PiT>
        opencal::representation::pdf::MacroView make_moment_macro_view(
            representation::moment::MomentState<D, MacroT, PiT> &state, core::Index nx,
            core::Index ny, core::Index nz, bool per_x, bool per_y, bool per_z)
        {
            ASSERT_ENSURE(state.macro.padded_nodes() == state.macro.num_nodes(), InvalidArgument,
                          "MomentMacroView",
                          "the moment macro buffer must be unit aligned for a scalar view");
            core::real_t *rho = state.macro.component(0);
            core::real_t *ux = state.macro.component(1);
            core::real_t *uy = D >= 2 ? state.macro.component(2) : ux;
            core::real_t *uz = D >= 3 ? state.macro.component(3) : uy;
            return opencal::representation::pdf::MacroView(rho, ux, uy, uz, state.macro.num_nodes(),
                                                           nx, ny, nz, per_x, per_y, per_z);
        }
    } // namespace

    namespace pipeline
    {
        template <class Lattice, class SgsModel>
        struct MomentAssembler<Lattice, SgsModel>::BuildState
        {
            using Simulation = scheme::HOMEEngine<Lattice, core::real_t, core::real_t, SgsModel>;
            using Block = typename Simulation::block_t;
            using Scheme = scheme::MomentScheme<Lattice, core::real_t, core::real_t, SgsModel>;

            core::Index nx = 0;
            core::Index ny = 0;
            core::Index nz = 0;
            core::Index nodes = 0;
            std::array<bool, 3> global_periodic{};
            core::real_t omega = 0;
            ModelDefinition definition;
            std::vector<std::vector<core::SurfaceData>> local_links;
            std::size_t local_link_count = 0;
            std::size_t global_link_count = 0;
            std::size_t global_zone_count = 0;
            GridSpec global_grid;
            std::optional<domain::GridGeometry> global_geometry;
            std::size_t n_local_blocks = 0;
            std::vector<domain::BlockDomain> domains;
            std::vector<std::vector<std::uint8_t>> local_solids;
            std::vector<std::vector<std::uint8_t>> owned_masks;
            std::unique_ptr<domain::DecompositionTopology> topology;
            boundaries::moment::BoundaryKindTraitsTable boundary_traits;
            std::vector<const std::vector<std::uint8_t> *> solid_ptrs;
            std::unique_ptr<pipeline::moment::MomentBlockProjector> projector;
            std::vector<std::unique_ptr<Block>> blocks;
            std::unique_ptr<Simulation> engine;
            Simulation *sim = nullptr;
            std::shared_ptr<Scheme> moment_scheme;
            int reconstruction_order = 3;
            bool material_per_node = false;
        };

        template <class Lattice, class SgsModel>
        MomentAssembler<Lattice, SgsModel>::MomentAssembler(
            const Config &spec_in, cfg::View root_in, const IPhysicsModel &model_in,
            const preprocessing::PreprocessingResult &prep_in, SimulationAssembly &assembly_in,
            const std::string &output_dir_in, Observation &observations_in,
            const dynamics::NormalizedPhysics &physics_in,
            const core::Vector<core::real_t, 3> &body_force_in, SgsModel sgs_in)
            : spec(spec_in), root(root_in), model(model_in), prep(prep_in), assembly(assembly_in),
              output_dir(output_dir_in), observations(observations_in), physics(physics_in),
              body_force(body_force_in), sgs(sgs_in)
        {
        }

        template <class Lattice, class SgsModel>
        void MomentAssembler<Lattice, SgsModel>::prepare_geometry(BuildState &state)
        {
            validate_configuration(state);
            collect_local_block_domains(state);
            build_local_cut_link_plans(state);
            build_topology_and_projector(state);
        }

        template <class Lattice, class SgsModel>
        void MomentAssembler<Lattice, SgsModel>::validate_configuration(BuildState &state)
        {
            constexpr int dim = Lattice::D;
            const bool use_mpi = assembly.use_mpi;

            validate_symmetrically(
                use_mpi, "Physics.Re",
                [&]()
                {
                    const domain::GridGeometry configured_geometry(
                        spec.grid.Nx, spec.grid.Ny, spec.grid.Nz, spec.grid.per_x, spec.grid.per_y,
                        dim == 3 ? spec.grid.per_z : false);
                    state.nx = configured_geometry.dims().x;
                    state.ny = configured_geometry.dims().y;
                    state.nz = configured_geometry.dims().z;
                    state.nodes = configured_geometry.num_nodes();
                    state.global_periodic = {configured_geometry.periodic(0),
                                             configured_geometry.periodic(1),
                                             configured_geometry.periodic(2)};

                    const domain::GridGeometry assembly_geometry(assembly.global_domain);
                    if (assembly.refinement_level > 0)
                    {
                        // The refined level runs on its own doubled global grid.
                        state.nx = assembly_geometry.dims().x;
                        state.ny = assembly_geometry.dims().y;
                        state.nz = assembly_geometry.dims().z;
                        state.nodes = assembly_geometry.num_nodes();
                        state.global_periodic = {assembly_geometry.periodic(0),
                                                 assembly_geometry.periodic(1),
                                                 assembly_geometry.periodic(2)};
                    }
                    else
                    {
                        ASSERT_ENSURE(assembly_geometry.dims().x == state.nx &&
                                          assembly_geometry.dims().y == state.ny &&
                                          assembly_geometry.dims().z == state.nz,
                                      ConfigValidationFailed, "SimulationAssembly",
                                      "assembly global domain extent (" +
                                          std::to_string(assembly_geometry.dims().x) + "x" +
                                          std::to_string(assembly_geometry.dims().y) + "x" +
                                          std::to_string(assembly_geometry.dims().z) +
                                          ") disagrees with the configured grid (" +
                                          std::to_string(state.nx) + "x" +
                                          std::to_string(state.ny) + "x" +
                                          std::to_string(state.nz) + ")");
                    }

                    // Physics parameters come from the model; this builder only consumes them.
                    const auto coefficients = model.transport(spec);
                    ASSERT_ENSURE(coefficients.has_value(), ConfigValidationFailed, "Physics.Re",
                                  "the model does not expose transport coefficients");
                    const double nu = static_cast<double>(coefficients->nu);
                    ASSERT_ENSURE(nu > 0.0 && coefficients->tau() < core::real_t(2),
                                  ConfigValidationFailed, "Physics.Re",
                                  "Moment relaxation rate is outside (0, 2)");
                    state.omega = coefficients->omega();
                    if (assembly.omega_override.has_value())
                        state.omega = *assembly.omega_override;

                    state.material_per_node = false;
                    if (!assembly.blocks.empty())
                    {
                        bool any_override = false;
                        bool uniform = true;
                        bool have_value = false;
                        core::real_t uniform_viscosity = 0;
                        for (const auto &block_state : assembly.blocks)
                        {
                            if (block_state.material_ids.empty())
                                continue;
                            const core::span<const std::int16_t> material_ids(
                                block_state.material_ids.data(), block_state.material_ids.size());
                            if (assembly.material_properties.has_override_for(material_ids))
                                any_override = true;
                            core::real_t block_viscosity = 0;
                            if (!assembly.material_properties.uniform_constant_for(material_ids,
                                                                                   block_viscosity))
                            {
                                uniform = false;
                            }
                            else if (!have_value)
                            {
                                uniform_viscosity = block_viscosity;
                                have_value = true;
                            }
                            else if (block_viscosity != uniform_viscosity)
                            {
                                uniform = false;
                            }
                        }
                        if (any_override && assembly.refinement_level > 0)
                        {
                            ASSERT_ENSURE(false, ConfigValidationFailed, "Domain.Refinement",
                                          "material viscosity overrides are not supported together "
                                          "with static refinement; use a uniform viscosity");
                        }
                        if (any_override && uniform && have_value)
                        {
                            state.omega = dynamics::omega_from_viscosity(uniform_viscosity);
                        }
                        else if (any_override)
                        {
                            ASSERT_ENSURE(spec.backend != BackendKind::Cuda, ConfigValidationFailed,
                                          "Materials.viscosity_model",
                                          "non-uniform or field-dependent material viscosity "
                                          "is not supported on the Cuda backend");
                            state.material_per_node = true;
                        }
                    }

                    // The fluid block must be moment storage; auxiliary scalar
                    // blocks stay PDF-backed and are read by coupling sweeps.  Models
                    // with a declared representation restriction are rejected above
                    // through the capability table, and a model written only for
                    // distribution fluids is rejected instead of silently ignored.
                    state.definition = model.definition();
                    ASSERT_ENSURE(!state.definition.blocks.empty(), ConfigValidationFailed,
                                  "ModelDefinition.blocks", "model declares no storage blocks");
                    const bool fluid_supported =
                        state.definition.blocks.front().kind == BlockKind::Fluid &&
                        state.definition.blocks.front().representation ==
                            RepresentationKind::Moment;
                    bool auxiliaries_supported = true;
                    for (std::size_t block_index = 1; block_index < state.definition.blocks.size();
                         ++block_index)
                    {
                        const BlockDefinition &block = state.definition.blocks[block_index];
                        auxiliaries_supported = auxiliaries_supported &&
                                                block.kind == BlockKind::Scalar &&
                                                block.representation == RepresentationKind::Pdf;
                    }
                    ASSERT_ENSURE(fluid_supported && auxiliaries_supported, ConfigValidationFailed,
                                  "Physics.Representation",
                                  "model '" + std::string(model.name()) +
                                      "' does not support the Moment representation");
                    if (state.definition.blocks.size() > 1)
                    {
                        ASSERT_ENSURE(spec.backend != BackendKind::Cuda, ConfigValidationFailed,
                                      "Execution.Backend",
                                      "the Moment representation with auxiliary scalar blocks "
                                      "is supported on CpuSerial/CpuOmp only; the scalar PDF "
                                      "transport is a host path");
                    }

                    // The configured global domain is finalized before any decomposition so
                    // every block and the output metadata agree on the physical extent.
                    state.global_grid = assembly.global_domain;
                    state.global_grid.Nx = assembly_geometry.dims().x;
                    state.global_grid.Ny = assembly_geometry.dims().y;
                    state.global_grid.Nz = assembly_geometry.dims().z;
                    state.global_grid.per_x = state.global_periodic[0];
                    state.global_grid.per_y = state.global_periodic[1];
                    state.global_grid.per_z = state.global_periodic[2];
                    ASSERT_ENSURE(!assembly.blocks.empty(), ConfigValidationFailed,
                                  "SimulationAssembly", "assembly has no local block");
                });
        }

        template <class Lattice, class SgsModel>
        void MomentAssembler<Lattice, SgsModel>::collect_local_block_domains(BuildState &state)
        {
            constexpr int dim = Lattice::D;
            const bool use_mpi = assembly.use_mpi;
            state.global_geometry.emplace(state.global_grid);
            const domain::GridGeometry &global_geometry = *state.global_geometry;
            state.n_local_blocks = assembly.blocks.size();
            state.domains.clear();
            state.local_solids.clear();
            state.owned_masks.clear();
            state.domains.reserve(state.n_local_blocks);
            state.local_solids.reserve(state.n_local_blocks);
            state.owned_masks.reserve(state.n_local_blocks);

            validate_symmetrically(
                use_mpi, "SimulationAssembly",
                [&]()
                {
                    for (std::size_t local_block_index = 0;
                         local_block_index < state.n_local_blocks; ++local_block_index)
                    {
                        auto &block_state = assembly.blocks[local_block_index];
                        domain::BlockDomain block_domain = block_state.domain();
                        const core::Index total = block_domain.total_nodes();
                        ASSERT_ENSURE(total > 0, ConfigValidationFailed, "SimulationAssembly",
                                      "moment block has no nodes");
                        ASSERT_ENSURE(
                            block_state.solid.size() == static_cast<std::size_t>(total),
                            ConfigValidationFailed, "PreprocessingResult.solid",
                            "block solid mask and moment block have different node counts");
                        state.local_solids.push_back(std::move(block_state.solid));
                        const std::vector<std::uint8_t> &local_solid = state.local_solids.back();

                        const domain::BlockGeometry block_geometry(block_domain, global_geometry);
                        // Owned means: inner cell, fluid.  A fluid cell on a
                        // non-periodic physical face is owned as well: the gather
                        // closes its missing neighbour with half-way bounce-back.
                        // Explicit boundary zones still overwrite the next layer
                        // in the Boundary stage.
                        std::vector<std::uint8_t> owned(static_cast<std::size_t>(total), 0);
                        block_geometry.for_each_memory_cell(
                            [&](const core::LatticeIndex &memory_cell,
                                const core::LatticeIndex &global_cell, core::Index n)
                            {
                                if (local_solid[static_cast<std::size_t>(n)] != 0)
                                    return;
                                if (!block_geometry.contains_inner_memory(memory_cell))
                                    return;
                                if (!global_geometry.box().contains(global_cell))
                                    return;
                                // A non-periodic physical face without a solid
                                // neighbour is closed by the gather's half-way
                                // bounce-back, so its fluid cells are owned too;
                                // an explicit boundary zone overwrites the next
                                // layer later in the Boundary stage.
                                owned[static_cast<std::size_t>(n)] = 1;
                            });

                        state.domains.push_back(std::move(block_domain));
                        state.owned_masks.push_back(std::move(owned));
                    }
                });
        }

        template <class Lattice, class SgsModel>
        void MomentAssembler<Lattice, SgsModel>::build_local_cut_link_plans(BuildState &state)
        {
            const bool use_mpi = assembly.use_mpi;
            state.local_links.clear();
            state.local_links.resize(state.n_local_blocks);
            state.local_link_count = 0;

            validate_symmetrically(
                use_mpi, "SimulationAssembly",
                [&]()
                {
                    for (std::size_t local_block_index = 0;
                         local_block_index < state.n_local_blocks; ++local_block_index)
                    {
                        const auto &block_state = assembly.blocks[local_block_index];
                        ASSERT_ENSURE(block_state.flag_field != nullptr, ConfigValidationFailed,
                                      "SimulationAssembly",
                                      "moment block has no flag field for cut-link construction");
                        const std::vector<std::uint8_t> &local_solid =
                            state.local_solids[local_block_index];
                        auto plan = preprocessing::build_block_cut_link_plan<Lattice>(
                            prep.zones, *block_state.flag_field,
                            core::span<const std::uint8_t>(local_solid.data(), local_solid.size()),
                            state.domains[local_block_index], state.global_grid);
                        ASSERT_ENSURE(plan.ok(), ConfigValidationFailed, "SimulationAssembly",
                                      plan.error);
                        state.local_link_count += plan.links.size();
                        state.local_links[local_block_index] = std::move(plan.links);
                    }
                });

            std::size_t local_zone_count = 0;
            for (const auto &links : state.local_links)
                for (const core::SurfaceData &link : links)
                    if (link.zone_id >= 0)
                        local_zone_count =
                            std::max(local_zone_count, static_cast<std::size_t>(link.zone_id) + 1);
            state.global_link_count = static_cast<std::size_t>(
                communication::global_sum(static_cast<core::real_t>(state.local_link_count)));
            state.global_zone_count = static_cast<std::size_t>(
                communication::global_max(static_cast<core::real_t>(local_zone_count)));
        }

        template <class Lattice, class SgsModel>
        void MomentAssembler<Lattice, SgsModel>::build_topology_and_projector(BuildState &state)
        {
            const bool use_mpi = assembly.use_mpi;
            const domain::GridGeometry &global_geometry = *state.global_geometry;
            std::vector<domain::BlockDomain> global_domains;
            std::vector<int> owner_ranks;
            if (!assembly.mpi_blocks.empty())
            {
                global_domains.reserve(assembly.mpi_blocks.size());
                owner_ranks.reserve(assembly.mpi_blocks.size());
                for (const auto &info : assembly.mpi_blocks)
                {
                    global_domains.push_back(info.block);
                    owner_ranks.push_back(info.owner_rank);
                }
            }
            else
            {
                global_domains = state.domains;
                owner_ranks.assign(state.domains.size(), 0);
            }

            std::vector<core::Index> local_storage_nodes;
            local_storage_nodes.reserve(state.domains.size());
            for (const auto &domain : state.domains)
                local_storage_nodes.push_back(domain.total_nodes());
            const int local_rank = use_mpi ? communication::MpiGuard::instance().rank() : -1;

            std::unique_ptr<domain::DecompositionTopology> topology;
            validate_symmetrically(use_mpi, "SimulationAssembly",
                                   [&]()
                                   {
                                       topology = std::make_unique<domain::DecompositionTopology>(
                                           domain::DecompositionTopology::build(
                                               std::move(global_domains), state.domains,
                                               owner_ranks, global_geometry, &local_storage_nodes,
                                               local_rank, assembly.refinement_level > 0));
                                   });
            state.topology = std::move(topology);

            state.solid_ptrs.assign(state.n_local_blocks, nullptr);
            state.boundary_traits = boundaries::moment::make_builtin_moment_boundary_traits();
        }

        template <class Lattice, class SgsModel>
        void MomentAssembler<Lattice, SgsModel>::build_blocks(BuildState &state)
        {
            using Simulation = typename BuildState::Simulation;
            using Block = typename BuildState::Block;
            constexpr int dim = Lattice::D;
            const bool use_mpi = assembly.use_mpi;
            const domain::GridGeometry &global_geometry = *state.global_geometry;

            state.blocks.clear();
            state.blocks.reserve(state.n_local_blocks);
            validate_symmetrically(
                use_mpi, "SimulationAssembly",
                [&]()
                {
                    for (std::size_t local_block_index = 0;
                         local_block_index < state.n_local_blocks; ++local_block_index)
                    {
                        auto &block_state = assembly.blocks[local_block_index];
                        auto *dist = block_state.find(state.definition.blocks.front().name);
                        ASSERT_ENSURE(dist != nullptr, ConfigValidationFailed,
                                      "ModelDefinition.blocks.name",
                                      "state factory did not create the declared block");
                        // The manifest reads the relaxation time from the
                        // assembly's resolved value: for Moment the engine omega
                        // is the only place it is resolved, so record it here
                        // instead of writing a diagnostic copy into the
                        // distribution.
                        assembly.resolved_tau = static_cast<double>(core::real_t(1) / state.omega);
                        auto &moment_state =
                            dist->template moment_state<dim, core::real_t, core::real_t>();
                        auto storage = moment_state.shared_storage();
                        ASSERT_ENSURE(
                            storage != nullptr &&
                                storage->num_nodes() ==
                                    state.domains[local_block_index].total_nodes(),
                            ConfigValidationFailed, "SimulationAssembly",
                            "moment storage does not match block " +
                                std::to_string(state.domains[local_block_index].block_id()));

                        typename Simulation::grid_t grid;
                        grid.nx = static_cast<int>(state.domains[local_block_index].nx());
                        grid.ny = static_cast<int>(state.domains[local_block_index].ny());
                        grid.nz = static_cast<int>(state.domains[local_block_index].nz());
                        grid.periodic = {block_state.per_x, block_state.per_y,
                                         dim == 3 ? block_state.per_z : false};
                        grid.transform =
                            domain::BlockGeometry(state.domains[local_block_index], global_geometry)
                                .transform();

                        auto block = std::make_unique<Block>(
                            state.domains[local_block_index], grid,
                            std::move(state.local_solids[local_block_index]),
                            std::move(state.local_links[local_block_index]), storage, state.omega,
                            sgs);
                        block->kernel->set_owned_mask(
                            std::move(state.owned_masks[local_block_index]));
                        if (state.material_per_node &&
                            !assembly.blocks[local_block_index].material_ids.empty())
                            block->kernel->set_material_properties(
                                &assembly.material_properties,
                                assembly.blocks[local_block_index].material_ids.data());
                        block->refresh_update_nodes();
                        block->wall_force.zones.resize(state.global_zone_count);
                        block->zone_wall_velocity.assign(state.global_zone_count,
                                                         std::array<core::real_t, dim>{});
                        state.solid_ptrs[local_block_index] = &block->solid;
                        state.blocks.push_back(std::move(block));
                    }
                    state.projector = std::make_unique<pipeline::moment::MomentBlockProjector>(
                        *state.topology, state.solid_ptrs, state.boundary_traits);
                });

            // Every block carries the same zone table; a rank that sees a different
            // zone count would make the packed force allreduce exchange buffers of
            // different lengths.  The check uses two collectives so every rank
            // participates even when one rank's local table is already inconsistent.
            bool local_zones_ok = true;
            for (std::size_t local_block_index = 0; local_block_index < state.blocks.size();
                 ++local_block_index)
                local_zones_ok =
                    local_zones_ok && state.blocks[local_block_index]->wall_force.num_zones() ==
                                          state.global_zone_count;

            std::unique_ptr<typename Simulation::halo_t> halo;
            if (use_mpi)
            {
                const int ranks = communication::MpiGuard::instance().size();
                const core::real_t zone_sum =
                    communication::global_sum(static_cast<core::real_t>(state.global_zone_count));
                const bool all_local_zones = communication::global_land(local_zones_ok);
                ASSERT_ENSURE(all_local_zones &&
                                  zone_sum == static_cast<core::real_t>(state.global_zone_count) *
                                                  static_cast<core::real_t>(ranks),
                              ConfigValidationFailed, "SimulationAssembly",
                              "wall-force zone tables disagree across ranks; every rank must "
                              "build the same zone count before the packed force reduction");

                std::vector<typename Simulation::block_t *> block_ptrs;
                block_ptrs.reserve(state.blocks.size());
                std::vector<communication::MpiBlockInfo> local_infos;
                local_infos.reserve(state.blocks.size());
                validate_symmetrically(
                    use_mpi, "SimulationAssembly",
                    [&]()
                    {
                        for (std::size_t local_block_index = 0;
                             local_block_index < state.blocks.size(); ++local_block_index)
                        {
                            ASSERT_ENSURE(assembly.blocks[local_block_index].distributed,
                                          ConfigValidationFailed, "SimulationAssembly",
                                          "an MPI assembly block has no decomposition metadata");
                            block_ptrs.push_back(state.blocks[local_block_index].get());
                            local_infos.push_back(assembly.blocks[local_block_index].info);
                        }
                    });

                auto moment_halo =
                    std::make_unique<pipeline::moment::MomentMpiHalo<Lattice, core::real_t,
                                                                     core::real_t, SgsModel>>();
                std::vector<std::vector<std::unique_ptr<communication::IHaloCodec>>> extra_codecs(
                    state.blocks.size());
                {
                    pipeline::pdf::FullPdfPack scalar_pack;
                    for (std::size_t local_block_index = 0; local_block_index < state.blocks.size();
                         ++local_block_index)
                    {
                        auto &distributions = assembly.blocks[local_block_index].distributions;
                        for (std::size_t distribution_index = 1;
                             distribution_index < distributions.size(); ++distribution_index)
                        {
                            auto &distribution = distributions[distribution_index];
                            if (distribution.representation != RepresentationKind::Pdf ||
                                distribution.scalar_views.empty())
                                continue;
                            extra_codecs[local_block_index].push_back(
                                scalar_pack.make_codec(distribution));
                        }
                    }
                }
                try
                {
                    moment_halo->init(std::move(block_ptrs), local_infos,
                                      communication::create_transport(local_infos),
                                      std::move(extra_codecs));
                }
                catch (const std::exception &error)
                {
                    ASSERT_ENSURE(false, ConfigValidationFailed, "Domain.Decomposition",
                                  error.what());
                }
                halo = std::move(moment_halo);
            }
            else
            {
                ASSERT_ENSURE(local_zones_ok, ConfigValidationFailed, "SimulationAssembly",
                              "a moment block does not carry the global wall-force "
                              "zone table");
            }

            state.engine = std::make_unique<Simulation>(state.global_grid, std::move(state.blocks),
                                                        std::move(halo), state.omega);
            state.sim = state.engine.get();
            // Register per-node force views with the engine so begin_step clears
            // them every step; binding only the kernel pointer leaves the field
            // accumulating across steps (Boussinesq would grow without bound).
            for (std::size_t local_block_index = 0; local_block_index < assembly.blocks.size();
                 ++local_block_index)
            {
                auto &distributions = assembly.blocks[local_block_index].distributions;
                if (distributions.empty() || !distributions.front().force_view)
                    continue;
                state.sim->set_force_field(static_cast<int>(local_block_index),
                                           *distributions.front().force_view);
            }
            switch (spec.backend)
            {
            case BackendKind::CpuSerial:
                state.sim->set_backend(BackendKind::CpuSerial);
                break;
            case BackendKind::CpuOmp:
                state.sim->set_backend(BackendKind::CpuOmp);
                break;
            case BackendKind::Cuda:
                // 设备引擎在内核参数（阶数、碰撞、外力）都设好之后再挂，见 attach_gpu。
                break;
            }
        }

        template <class Lattice, class SgsModel>
        void MomentAssembler<Lattice, SgsModel>::build_classification(BuildState &state)
        {
            (void)state;
            for (auto &blk : assembly.blocks)
            {
                ASSERT_ENSURE(blk.flag_field != nullptr, ConfigValidationFailed,
                              "SimulationAssembly",
                              "block has no flag field before classification");
                const domain::BlockDomain classify_block = blk.domain();
                auto classify_result = domain::GridClassifier::classify_points(
                    classify_block, *blk.flag_field, assembly.global_domain);
                if (!blk.distributions.empty())
                {
                    dispatch_by_lattice(blk.distributions[0].lattice_tag,
                                        [&](auto lat)
                                        {
                                            using L = typename decltype(lat)::type;
                                            domain::GridClassifier::build_inner_outer<L>(
                                                classify_result, blk.nx, blk.ny, blk.nz,
                                                domain::NodeTraversalOrder::RowMajor);
                                        });
                }
                blk.flag_field =
                    std::make_shared<domain::FlagField>(std::move(classify_result.flag_field));
                blk.index_lists =
                    std::make_shared<domain::IndexLists>(std::move(classify_result.index_lists));
            }
        }

        template <class Lattice, class SgsModel>
        void MomentAssembler<Lattice, SgsModel>::build_scalar_transport(BuildState &state)
        {
            constexpr int dim = Lattice::D;
            for (auto &blk : assembly.blocks)
            {
                if (blk.distributions.size() < 2)
                    continue;
                auto &fluid = blk.distributions[0];
                if (fluid.representation != RepresentationKind::Moment)
                    continue;
                auto storage =
                    fluid.template moment_state<dim, core::real_t, core::real_t>().shared_storage();
                const domain::ForceView *fluid_force =
                    fluid.force_view ? &*fluid.force_view : nullptr;
                for (std::size_t distribution_index = 1;
                     distribution_index < blk.distributions.size(); ++distribution_index)
                {
                    auto &d = blk.distributions[distribution_index];
                    if (d.representation != RepresentationKind::Pdf || d.scalar_views.empty())
                        continue;
                    auto alias_storage = std::make_shared<domain::FieldStorage>(blk.num_nodes(), 4);
                    auto alias = std::make_shared<opencal::representation::pdf::MacroView>(
                        *alias_storage, blk.nx, blk.ny, blk.nz, blk.per_x, blk.per_y, blk.per_z);
                    blk.scalar_fluid_macro_storage = alias_storage;
                    blk.scalar_fluid_macro = alias;
                    auto &scalar_view = d.scalar_views.begin()->second;
                    d.engine = dynamics::create_scalar_scheme(
                        d.lattice_tag, d.collision_type, d.pdf_view_any(), scalar_view,
                        d.macro_view ? &*d.macro_view : nullptr, *alias, d.omega());
                    ASSERT_ENSURE(d.engine != nullptr, ConfigValidationFailed, "SimulationAssembly",
                                  "failed to create the scalar PDF engine for block '" + d.name +
                                      "'");
                    if (auto *pdf = dynamic_cast<scheme::IPdfScheme *>(d.engine.get()))
                    {
                        pdf->configure(model.physics_config());
                        pdf->set_flag_field(blk.flag_field.get());
                        pdf->set_channels(&d.channels);
                    }

                    const core::Index node_count = blk.num_nodes();
                    const core::Vector<core::real_t, 3> body_force_copy = body_force;
                    auto *alias_raw = alias.get();
                    // 标量碰撞要读本步完整的流体速度：Moment 的壁面修正发生在
                    // Boundary 阶段，因此标量输运挂在 PostCollision，与 PDF 的
                    // OuterCollision 碰撞后接 PostCollision 壁面扫部保持同序。
                    // 速度口径与 PDF 的 MacroView 一致：当前层原始速度加半步体力
                    // 修正；直接别名到 next 层会多出半步力并超前一个时刻。
                    state.moment_scheme->add_sweep(
                        SweepPhase::PostCollision,
                        std::make_shared<FunctionSweep>(
                            [storage, alias_raw, fluid_force, body_force_copy, node_count]()
                            {
                                opencal::representation::moment::MomentView<dim> cur(
                                    storage->current(), storage->macro_params(),
                                    storage->pi_params());
                                for (core::Index i = 0; i < node_count; ++i)
                                {
                                    const core::real_t rho = cur.rho(i);
                                    core::real_t u[dim];
                                    core::real_t force[dim];
                                    for (int axis = 0; axis < dim; ++axis)
                                    {
                                        u[axis] = cur.u(i, axis);
                                        force[axis] =
                                            body_force_copy[static_cast<std::size_t>(axis)];
                                    }
                                    if (fluid_force != nullptr)
                                    {
                                        const auto fv = fluid_force->force(i);
                                        for (int axis = 0; axis < dim; ++axis)
                                            force[axis] += fv[axis];
                                    }
                                    if (rho > core::real_t(0))
                                    {
                                        const core::real_t inv2rho = core::real_t(0.5) / rho;
                                        for (int axis = 0; axis < dim; ++axis)
                                            u[axis] += force[axis] * inv2rho;
                                    }
                                    alias_raw->rho(i) = rho;
                                    alias_raw->ux(i) = u[0];
                                    if constexpr (dim >= 2)
                                        alias_raw->uy(i) = u[1];
                                    if constexpr (dim >= 3)
                                        alias_raw->uz(i) = u[2];
                                }
                            }),
                        d.name + ":fluid_macro");
                    state.moment_scheme->add_sweep(SweepPhase::PostCollision,
                                                   std::make_shared<pipeline::PdfStreamingSweep>(
                                                       *d.engine, PdfStreamPhase::RemainingEdges),
                                                   d.name + ":stream");
                    auto fluid_nodes = blk.index_lists->fluid();
                    if (!fluid_nodes.empty())
                    {
                        state.moment_scheme->add_sweep(
                            SweepPhase::PostCollision,
                            std::make_shared<pipeline::DynamicsSweep>(
                                *d.engine, core::span<const core::Index>(fluid_nodes.data(),
                                                                         fluid_nodes.size())),
                            d.name);
                    }
                }
            }
        }

        template <class Lattice, class SgsModel>
        void MomentAssembler<Lattice, SgsModel>::configure_forcing_and_collision(BuildState &state)
        {
            constexpr int dim = Lattice::D;
            constexpr bool has_sgs = !std::is_same_v<SgsModel, dynamics::relaxation::NoSgs>;

            state.reconstruction_order = static_cast<int>(
                paramweave::get_or_default<paramweave::PhysicsReconstructionorderKey>(root));
            auto *sim = state.sim;
            for (std::size_t local_block_index = 0; local_block_index < sim->num_local_blocks();
                 ++local_block_index)
                sim->block(static_cast<int>(local_block_index))
                    .kernel->set_reconstruction_order(state.reconstruction_order);

            if (physics.dynamics != "BGK")
            {
                for (std::size_t local_block_index = 0; local_block_index < sim->num_local_blocks();
                     ++local_block_index)
                {
                    auto &block_state = sim->block(static_cast<int>(local_block_index));
                    auto collision =
                        dynamics::make_moment_collision<Lattice, core::real_t, core::real_t,
                                                        SgsModel, has_sgs>(
                            physics.dynamics, state.omega, sgs,
                            core::span<const std::uint8_t>(block_state.solid.data(),
                                                           block_state.solid.size()));
                    block_state.kernel->set_collision(std::move(collision), physics.dynamics);
                }
            }

            std::array<core::real_t, dim> body_force_dim{};
            for (int d = 0; d < dim; ++d)
                body_force_dim[d] = body_force[d];
            sim->set_body_force(body_force_dim);
        }

        template <class Lattice, class SgsModel>
        void MomentAssembler<Lattice, SgsModel>::attach_gpu(BuildState &state)
        {
            auto *sim = state.sim;
            if (spec.backend == BackendKind::Cuda)
            {
                std::string gpu_error;
                bool enabled = false;
                std::string local_error;
                try
                {
                    enabled = sim->enable_gpu(gpu_error);
                    if (!enabled)
                        local_error = gpu_error;
                }
                catch (const std::exception &error)
                {
                    local_error = error.what();
                }
                if (assembly.use_mpi)
                {
                    const bool all_ok = communication::global_land(local_error.empty());
                    if (!all_ok)
                        ASSERT_ENSURE(false, ConfigValidationFailed, "Execution.Backend",
                                      local_error.empty()
                                          ? "device backend setup failed on another rank"
                                          : local_error);
                }
                else if (!local_error.empty())
                {
                    ASSERT_ENSURE(false, ConfigValidationFailed, "Execution.Backend", local_error);
                }
            }

            // The scheme owns the engine from here on; state.sim keeps pointing at the
            // engine object, so the remaining setup can still use its API.  Boundary
            // registration goes through the scheme so the sweeps share the instances.
            state.moment_scheme = std::make_shared<typename BuildState::Scheme>(
                std::move(state.engine), assembly.driver->perf_registry());
            state.moment_scheme->set_mpi_enabled(assembly.use_mpi);
            state.moment_scheme->set_stability_check_interval(
                static_cast<core::Index>(spec.stability_check_interval));

            // 断点保存直接编码宿主层；设备运行时权威层留在设备上，所以在读取宿主
            // 分布状态的观察器命中前同步一次当前层。回调只在声明需要宿主分布的
            // 观察器命中时触发，普通推进步没有额外 D2H。
            if (!assembly.auxiliary)
                assembly.driver->set_pdf_fetch_callback([sim]() { sim->sync_to_host(); });
        }

        template <class Lattice, class SgsModel>
        void MomentAssembler<Lattice, SgsModel>::validate_couplings(BuildState &state)
        {
            (void)state;
            for (const CouplingSpec &coupling : model.coupling_specs())
                dynamics::validate_coupling(RepresentationKind::Moment, coupling_kind_of(coupling),
                                            spec.backend);
        }

        template <class Lattice, class SgsModel>
        void MomentAssembler<Lattice, SgsModel>::apply_couplings(BuildState &state)
        {
            const std::vector<CouplingSpec> specs = model.coupling_specs();
            if (specs.empty())
                return;

            // Boussinesq enumerates the fluid nodes of each block; the moment
            // block's owned nodes are the same set its kernel writes.
            for (std::size_t local_block_index = 0; local_block_index < state.n_local_blocks;
                 ++local_block_index)
            {
                auto &block_state = assembly.blocks[local_block_index];
                if (block_state.index_lists)
                    continue;
                auto lists = std::make_shared<domain::IndexLists>();
                const auto &block =
                    state.moment_scheme->engine().block(static_cast<int>(local_block_index));
                for (const core::Index node : block.update_nodes)
                    lists->add_node(node, NodeFlag::FLUID);
                block_state.index_lists = std::move(lists);
            }

            apply_interactions(assembly, *state.moment_scheme, specs, spec.backend);
        }

        template <class Lattice, class SgsModel>
        void MomentAssembler<Lattice, SgsModel>::project_boundaries(BuildState &state)
        {
            constexpr int dim = Lattice::D;
            auto *sim = state.sim;
            const domain::GridGeometry &global_geometry = *state.global_geometry;

            // 每个 zone 的标量配置只解析一次；逐块的 patch 在投影前按本 rank
            // 持有的节点补全。
            std::vector<boundaries::BoundarySpec> zone_specs(prep.zones.size());
            for (std::size_t zi = 0; zi < prep.zones.size(); ++zi)
            {
                const auto &zd = prep.zones[zi];
                if (!zd.boundary_kind.empty())
                    zone_specs[zi] =
                        boundaries::make_boundary_spec_base(zd, static_cast<std::int16_t>(zi));
            }

            // 入口剖面的纵向范围必须取自全局 patch：只拿到本 rank 节点的块不能
            // 用自己的局部跨度算系数。所有 rank 按同一 zone 顺序参与一次打包归约。
            std::vector<int> profile_min(prep.zones.size(), 0);
            std::vector<int> profile_max(prep.zones.size(), 0);
            bool any_parabolic = false;
            for (const auto &zone_spec : zone_specs)
                any_parabolic = any_parabolic || zone_spec.inlet_profile == "parabolic";
            if (any_parabolic)
            {
                const core::real_t unset = -std::numeric_limits<core::real_t>::infinity();
                std::vector<core::real_t> bounds(prep.zones.size() * 2, unset);
                for (std::size_t zi = 0; zi < prep.zones.size(); ++zi)
                {
                    const auto &zd = prep.zones[zi];
                    const auto &zone_spec = zone_specs[zi];
                    if (zone_spec.inlet_profile != "parabolic")
                        continue;
                    const auto nodes =
                        collect_local_zone_nodes(assembly, global_geometry, zd.flag_type);
                    const auto profile = boundaries::inlet_profile_of(zone_spec);
                    int local_min = std::numeric_limits<int>::max();
                    int local_max = std::numeric_limits<int>::min();
                    for (const core::Index node : nodes)
                    {
                        const int coordinate = boundaries::inlet_profile_coordinate(
                            profile, node, state.nx, state.ny, state.nz, dim);
                        local_min = std::min(local_min, coordinate);
                        local_max = std::max(local_max, coordinate);
                    }
                    if (local_max != std::numeric_limits<int>::min())
                    {
                        bounds[zi * 2] = static_cast<core::real_t>(local_max);
                        bounds[zi * 2 + 1] = static_cast<core::real_t>(-local_min);
                    }
                }
                communication::global_max_array(
                    core::span<core::real_t>(bounds.data(), bounds.size()));
                for (std::size_t zi = 0; zi < prep.zones.size(); ++zi)
                {
                    if (zone_specs[zi].inlet_profile != "parabolic")
                        continue;
                    if (bounds[zi * 2] != unset)
                    {
                        profile_max[zi] = static_cast<int>(bounds[zi * 2]);
                        profile_min[zi] = static_cast<int>(-bounds[zi * 2 + 1]);
                    }
                }
            }

            std::string local_error;
            try
            {
                // Zone conditions other than walls (walls are carried by the cut links the
                // kernel walks).  The patch description and the name check are shared with
                // the distribution boundary path, so both representations agree on what a
                // zone means.
                for (std::size_t zi = 0; zi < prep.zones.size() && local_error.empty(); ++zi)
                {
                    const auto &zd = prep.zones[zi];
                    if (zd.boundary_kind.empty())
                        continue;

                    auto &boundary_spec = zone_specs[zi];
                    const BoundaryKind kind = boundary_spec.kind;

                    if (kind == BoundaryKind::BounceBack || kind == BoundaryKind::MovingWall ||
                        kind == BoundaryKind::CurvedWall)
                        continue; // handled by cut links / the wall stage

                    const auto zone_nodes =
                        collect_local_zone_nodes(assembly, global_geometry, zd.flag_type);
                    if (zone_nodes.empty())
                        continue;

                    const std::string capability_error = boundaries::boundary_capability_error(
                        RepresentationKind::Moment, kind, spec.backend);
                    if (!capability_error.empty())
                    {
                        local_error = "zone '" + zd.name + "': " + capability_error;
                        break;
                    }

                    if (boundary_spec.inlet_profile == "parabolic")
                        boundaries::attach_boundary_patch_with_profile_range(
                            boundary_spec, zone_nodes, state.nx, state.ny, state.nz, dim,
                            profile_min[zi], profile_max[zi]);
                    else
                        boundaries::attach_boundary_patch(boundary_spec, zone_nodes, state.nx,
                                                          state.ny, state.nz, dim);

                    const pipeline::moment::BoundaryProjectionRequest projection_request{
                        zd.name, zd.boundary_kind, kind, &boundary_spec};
                    const auto projection =
                        state.projector->project_boundary_spec(projection_request);
                    if (!projection.ok())
                    {
                        local_error = projection.error;
                        break;
                    }

                    for (std::size_t local_block_index = 0;
                         local_block_index < projection.specs.size(); ++local_block_index)
                    {
                        const auto &local_spec = projection.specs[local_block_index];
                        if (local_spec.patch.empty())
                            continue;

                        const pipeline::moment::BoundaryValidationRequest validation_request{
                            local_block_index, zd.name,
                            zd.boundary_kind,  kind,
                            &local_spec,       assembly.blocks[local_block_index].flag_field.get()};
                        const std::string validation_error =
                            state.projector->validation_error(validation_request);
                        if (!validation_error.empty())
                        {
                            local_error = validation_error;
                            break;
                        }

                        try
                        {
                            state.moment_scheme->add_boundary(static_cast<int>(local_block_index),
                                                              kind, local_spec);
                        }
                        catch (const std::exception &error)
                        {
                            local_error =
                                std::string("zone '") + zd.name +
                                "' cannot be applied to the Moment representation: " + error.what();
                            break;
                        }
                    }
                }
            }
            catch (const std::exception &error)
            {
                local_error = error.what();
            }
            agree_local_error(assembly.use_mpi, "Zones.boundary", local_error);
        }

        template <class Lattice, class SgsModel>
        void MomentAssembler<Lattice, SgsModel>::build_scalar_boundaries(BuildState &state)
        {
            const std::vector<ScalarBoundarySpec> specs = model.scalar_boundaries();
            if (specs.empty())
                return;
            for (auto &blk : assembly.blocks)
                pipeline::ModelBoundaryBuilder(blk, *state.moment_scheme).add_all(specs);
        }

        template <class Lattice, class SgsModel>
        void MomentAssembler<Lattice, SgsModel>::setup_observers(BuildState &state)
        {
            constexpr int dim = Lattice::D;
            auto *sim = state.sim;

            // A representation without a convergence monitor still has to stop on a
            // non-finite state.  The policy is the same contract the run loop uses for
            // every representation; a device run answers from the flag its gather
            // kernel writes, because the host layer is not mirrored every step.
            if (!assembly.auxiliary)
                assembly.driver->set_divergence_probe(
                    [sim, dim]()
                    {
                        if (sim->uses_gpu())
                            return sim->gpu_diverged();
                        for (std::size_t local_block_index = 0;
                             local_block_index < sim->num_local_blocks(); ++local_block_index)
                        {
                            auto &block = sim->block(static_cast<int>(local_block_index));
                            auto view = block.current_view();
                            for (const core::Index n : block.update_nodes)
                            {
                                if (!std::isfinite(view.rho(n)))
                                    return true;
                                for (int d = 0; d < dim; ++d)
                                    if (!std::isfinite(view.u(n, d)))
                                        return true;
                            }
                        }
                        return false;
                    });

            // Model default: uniform rest.  Explicit InitialCondition entries are
            // projected afterwards into the shared moment storage.
            sim->initialize(
                [&](int, int, int, auto view, core::Index idx)
                {
                    view.set_rho(idx, 1.0);
                    for (int d = 0; d < dim; ++d)
                        view.set_u(idx, d, 0.0);
                    for (int c = 0; c < opencal::representation::moment::MomentLayout<dim>::n_pi;
                         ++c)
                        view.set_pi(idx, c, 0.0);
                });

            initialization::apply_initial_conditions(assembly, spec, prep, state.definition);
            // Explicit initial conditions rewrite the host layers behind the device
            // engine's back, so the next collide must upload the whole block again.
            sim->mark_host_dirty();

            if (!assembly.auxiliary)
            {
                // Expose engine-native capabilities to the representation-agnostic
                // observer compiler.  The engine is owned by the scheme; this adapter
                // only borrows it and is destroyed before the scheme.
                assembly.observation_services = std::make_shared<
                    pipeline::moment::MomentObservationServices<Lattice, SgsModel>>(
                    *sim, state.nodes, dim, state.nx, state.ny, state.nz);

                // Observation is compiled by the collection: generic scheduling keys
                // are parsed once, observers self-configure from their own view.
                observations.compile(spec, root, assembly, prep, output_dir);
            }

            // Residual / stationarity monitors read the same macro capability the
            // other observers use, so both representations share one definition.
            // 每个本地块一个采样目标：节点只取该块内核实际写的内部流体节点
            // （固壁与 halo 没有物理速度），残差按块各自求和后再做集合归约。
            if (!assembly.auxiliary)
            {
                auto services = assembly.observation_services;
                std::vector<observers::SampleTarget> samples =
                    observers::make_sample_targets(assembly, *services);
                const std::size_t coarse_blocks = sim->num_local_blocks();
                const std::size_t fine_blocks =
                    assembly.fine_level != nullptr ? assembly.fine_level->blocks.size() : 0u;
                ASSERT_ENSURE(samples.size() == coarse_blocks + fine_blocks, ConfigValidationFailed,
                              "SimulationAssembly",
                              "convergence targets do not match the local block count");
                const observers::SamplingView sampling_view;
                for (std::size_t local_block_index = 0; local_block_index < coarse_blocks;
                     ++local_block_index)
                {
                    auto &target = samples[local_block_index];
                    const auto &fluid_nodes =
                        sim->block(static_cast<int>(local_block_index)).update_nodes;
                    if (!target.covered)
                    {
                        target.nodes.assign(fluid_nodes.begin(), fluid_nodes.end());
                        continue;
                    }
                    // Composite grid: covered coarse cells belong to the fine
                    // level and must not contribute to the residual.
                    target.nodes.clear();
                    for (const core::Index node : fluid_nodes)
                    {
                        const core::LatticeIndex cell = sampling_view.to_global(target, node);
                        if (!target.covered->contains(cell))
                            target.nodes.push_back(node);
                    }
                }
                if (fine_blocks > 0)
                {
                    auto *fine_services = dynamic_cast<
                        pipeline::moment::MomentObservationServices<Lattice, SgsModel> *>(
                        assembly.fine_level->observation_services.get());
                    ASSERT_ENSURE(fine_services != nullptr, ConfigValidationFailed,
                                  "SimulationAssembly",
                                  "the fine level has no moment observation services");
                    for (std::size_t fine_index = 0; fine_index < fine_blocks; ++fine_index)
                    {
                        const auto &fluid_nodes = fine_services->engine()
                                                      .block(static_cast<int>(fine_index))
                                                      .update_nodes;
                        samples[coarse_blocks + fine_index].nodes.assign(fluid_nodes.begin(),
                                                                         fluid_nodes.end());
                    }
                }
                pipeline::compile_convergence(spec, root, assembly, std::move(samples), output_dir,
                                              observations);
            }

            // 碰撞规则由同一个配置项统一写入所有本地块，日志取第 0 块报告即可，
            // 不经过只代表第 0 块的引擎整体视图。
            long long local_solid_count = 0;
            for (std::size_t local_block_index = 0; local_block_index < sim->num_local_blocks();
                 ++local_block_index)
            {
                const auto &solid = sim->block(static_cast<int>(local_block_index)).solid;
                local_solid_count +=
                    static_cast<long long>(std::count(solid.begin(), solid.end(), std::uint8_t{1}));
            }
            OPENCAL_INFO("Moment engine: ", static_cast<long long>(state.nx), "x",
                         static_cast<long long>(state.ny), "x", static_cast<long long>(state.nz),
                         " lattice=", Lattice::Q, " order=", state.reconstruction_order,
                         " collision=", sim->block(0).kernel->collision_name(),
                         " sgs=", dynamics::sgs_variant_name(physics.sgs), " omega=", state.omega,
                         " periodic=", state.global_periodic[0], state.global_periodic[1],
                         state.global_periodic[2], " local_solid=", local_solid_count,
                         " links=", static_cast<long long>(state.global_link_count),
                         " local_links=", static_cast<long long>(state.local_link_count),
                         " backend=", sim->uses_gpu() ? sim->gpu_name() : "cpu");

            for (std::size_t local_block_index = 0; local_block_index < sim->num_local_blocks();
                 ++local_block_index)
            {
                const auto &block = sim->block(static_cast<int>(local_block_index));
                const auto &source_state = assembly.blocks[local_block_index];
                const std::size_t cross_halos =
                    source_state.distributed ? source_state.info.communication_halos.size() : 0;
                const std::size_t local_halos =
                    source_state.distributed ? source_state.info.local_halos.size() : 0;
                OPENCAL_INFO("Moment block ", static_cast<long long>(block.block_domain.block_id()),
                             ": local=", static_cast<long long>(block.block_domain.nx()), "x",
                             static_cast<long long>(block.block_domain.ny()), "x",
                             static_cast<long long>(block.block_domain.nz()),
                             " halo=", block.block_domain.halo_x(), block.block_domain.halo_y(),
                             block.block_domain.halo_z(),
                             " owned=", static_cast<long long>(block.update_nodes.size()),
                             " links=", static_cast<long long>(block.links.size()),
                             " periodic=", block.grid.periodic[0], block.grid.periodic[1],
                             block.grid.periodic[2],
                             " halo_dirs: cross_rank=", static_cast<long long>(cross_halos),
                             " local=", static_cast<long long>(local_halos));
            }
        }

        template <class Lattice, class SgsModel>
        std::shared_ptr<core::IStepScheme> MomentAssembler<Lattice, SgsModel>::build()
        {
            BuildState state;
            prepare_geometry(state);
            build_blocks(state);
            build_classification(state);
            configure_forcing_and_collision(state);
            validate_couplings(state);
            attach_gpu(state);
            build_scalar_transport(state);
            apply_couplings(state);
            project_boundaries(state);
            build_scalar_boundaries(state);
            setup_observers(state);
            return state.moment_scheme;
        }
    } // namespace pipeline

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

        std::shared_ptr<core::IStepScheme> SchemeRegistry::build_moment(SchemeBuildContext &ctx)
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

    } // namespace pipeline

} // namespace opencal
