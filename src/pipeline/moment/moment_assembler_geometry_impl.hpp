#pragma once
#include <OpenCAL/communication/global_reduce.hpp>
#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/config.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/domain/block_geometry.hpp>
#include <OpenCAL/domain/grid_classifier.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/dynamics/capability_table.hpp>
#include <OpenCAL/dynamics/registered_models.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/physics/IPhysicsModel.hpp>
#include <OpenCAL/pipeline/moment/moment_halo_exchange.hpp>
#include <OpenCAL/preprocessing/cut_link_plan.hpp>
#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>
#include <OpenCAL/scheme/moment_scheme.hpp>

#include <utility>

#include "moment_assembler.hpp"
#include "moment_builder_support.hpp"

namespace opencal::pipeline
{
    template <class Lattice, class SgsModel>
    void MomentAssembler<Lattice, SgsModel>::validate_configuration(BuildState &state)
    {
        constexpr int dim = Lattice::D;
        const bool use_mpi = assembly.use_mpi;

        moment_detail::validate_symmetrically(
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
                                      std::to_string(state.nx) + "x" + std::to_string(state.ny) +
                                      "x" + std::to_string(state.nz) + ")");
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
                    state.definition.blocks.front().representation == RepresentationKind::Moment;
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

        moment_detail::validate_symmetrically(
            use_mpi, "SimulationAssembly",
            [&]()
            {
                for (std::size_t local_block_index = 0; local_block_index < state.n_local_blocks;
                     ++local_block_index)
                {
                    auto &block_state = assembly.blocks[local_block_index];
                    domain::BlockDomain block_domain = block_state.domain();
                    const core::Index total = block_domain.total_nodes();
                    ASSERT_ENSURE(total > 0, ConfigValidationFailed, "SimulationAssembly",
                                  "moment block has no nodes");
                    ASSERT_ENSURE(block_state.solid.size() == static_cast<std::size_t>(total),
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

        moment_detail::validate_symmetrically(
            use_mpi, "SimulationAssembly",
            [&]()
            {
                for (std::size_t local_block_index = 0; local_block_index < state.n_local_blocks;
                     ++local_block_index)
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
        moment_detail::validate_symmetrically(
            use_mpi, "SimulationAssembly",
            [&]()
            {
                topology = std::make_unique<domain::DecompositionTopology>(
                    domain::DecompositionTopology::build(
                        std::move(global_domains), state.domains, owner_ranks, global_geometry,
                        &local_storage_nodes, local_rank, assembly.refinement_level > 0));
            });
        state.topology = std::move(topology);

        state.solid_ptrs.assign(state.n_local_blocks, nullptr);
        state.boundary_traits = boundaries::moment::make_builtin_moment_boundary_traits();
    }

    template <class Lattice, class SgsModel>
    void MomentAssembler<Lattice, SgsModel>::build_classification(BuildState &state)
    {
        (void)state;
        for (auto &blk : assembly.blocks)
        {
            ASSERT_ENSURE(blk.flag_field != nullptr, ConfigValidationFailed, "SimulationAssembly",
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
            if (!blk.distributions.empty())
            {
                std::vector<std::pair<LatticeTag, std::shared_ptr<domain::LinkTable>>> tables;
                for (auto &d : blk.distributions)
                {
                    std::shared_ptr<domain::LinkTable> table;
                    for (const auto &existing : tables)
                        if (existing.first == d.lattice_tag)
                            table = existing.second;
                    if (!table)
                    {
                        dispatch_by_lattice(d.lattice_tag,
                                            [&](auto lat)
                                            {
                                                using L = typename decltype(lat)::type;
                                                domain::GridClassifier::build_links<L>(
                                                    classify_result, classify_block,
                                                    assembly.global_domain);
                                            });
                        table = std::make_shared<domain::LinkTable>(
                            std::move(classify_result.link_table));
                        tables.emplace_back(d.lattice_tag, table);
                    }
                    d.link_table = table;
                }
            }
            blk.flag_field =
                std::make_shared<domain::FlagField>(std::move(classify_result.flag_field));
            blk.index_lists =
                std::make_shared<domain::IndexLists>(std::move(classify_result.index_lists));
        }
    }

} // namespace opencal::pipeline
