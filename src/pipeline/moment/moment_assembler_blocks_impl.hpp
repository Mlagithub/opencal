#pragma once
#include <OpenCAL/backend/executor.hpp>
#include <OpenCAL/backend/moment_gpu.hpp>
#include <OpenCAL/communication/global_reduce.hpp>
#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/config.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/domain/block_geometry.hpp>
#include <OpenCAL/domain/grid_classifier.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/dynamics/moment_collision_operator.hpp>
#include <OpenCAL/dynamics/registered_models.hpp>
#include <OpenCAL/dynamics/sgs/smagorinsky_sgs.hpp>
#include <OpenCAL/dynamics/sgs/wale_sgs.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/physics/IPhysicsModel.hpp>
#include <OpenCAL/pipeline/moment/moment_halo_exchange.hpp>
#include <OpenCAL/pipeline/pdf/halo_pack_cpu.hpp>
#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>
#include <OpenCAL/scheme/moment_scheme.hpp>

#include "moment_assembler.hpp"
#include "moment_builder_support.hpp"

namespace opencal::pipeline
{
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
        moment_detail::validate_symmetrically(
            use_mpi, "SimulationAssembly",
            [&]()
            {
                for (std::size_t local_block_index = 0; local_block_index < state.n_local_blocks;
                     ++local_block_index)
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
                    ASSERT_ENSURE(storage != nullptr &&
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
                        std::move(state.local_links[local_block_index]), storage, state.omega, sgs);
                    block->kernel->set_owned_mask(std::move(state.owned_masks[local_block_index]));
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
                local_zones_ok &&
                state.blocks[local_block_index]->wall_force.num_zones() == state.global_zone_count;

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
            moment_detail::validate_symmetrically(
                use_mpi, "SimulationAssembly",
                [&]()
                {
                    for (std::size_t local_block_index = 0; local_block_index < state.blocks.size();
                         ++local_block_index)
                    {
                        ASSERT_ENSURE(assembly.blocks[local_block_index].distributed,
                                      ConfigValidationFailed, "SimulationAssembly",
                                      "an MPI assembly block has no decomposition metadata");
                        block_ptrs.push_back(state.blocks[local_block_index].get());
                        local_infos.push_back(assembly.blocks[local_block_index].info);
                    }
                });

            auto moment_halo = std::make_unique<
                pipeline::moment::MomentMpiHalo<Lattice, core::real_t, core::real_t, SgsModel>>();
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
                ASSERT_ENSURE(false, ConfigValidationFailed, "Domain.Decomposition", error.what());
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
                auto collision = dynamics::make_moment_collision<Lattice, core::real_t,
                                                                 core::real_t, SgsModel, has_sgs>(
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

} // namespace opencal::pipeline
