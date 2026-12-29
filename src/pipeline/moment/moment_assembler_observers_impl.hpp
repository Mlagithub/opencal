#pragma once
#include <OpenCAL/communication/global_reduce.hpp>
#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/config.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/domain/block_geometry.hpp>
#include <OpenCAL/domain/grid_classifier.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/initialization/projector.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/observers/block_sampling.hpp>
#include <OpenCAL/observers/sampling.hpp>
#include <OpenCAL/physics/IPhysicsModel.hpp>
#include <OpenCAL/pipeline/moment/moment_observation_services.hpp>
#include <OpenCAL/pipeline/observation.hpp>
#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>
#include <OpenCAL/scheme/moment_scheme.hpp>

#include <algorithm>
#include <cmath>
#include <limits>

#include "../convergence_builder.hpp"
#include "moment_assembler.hpp"
#include "moment_builder_support.hpp"

namespace opencal::pipeline
{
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
                for (int c = 0; c < opencal::representation::moment::MomentLayout<dim>::n_pi; ++c)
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
            assembly.observation_services =
                std::make_shared<pipeline::moment::MomentObservationServices<Lattice, SgsModel>>(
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
                auto *fine_services =
                    dynamic_cast<pipeline::moment::MomentObservationServices<Lattice, SgsModel> *>(
                        assembly.fine_level->observation_services.get());
                ASSERT_ENSURE(fine_services != nullptr, ConfigValidationFailed,
                              "SimulationAssembly",
                              "the fine level has no moment observation services");
                for (std::size_t fine_index = 0; fine_index < fine_blocks; ++fine_index)
                {
                    const auto &fluid_nodes =
                        fine_services->engine().block(static_cast<int>(fine_index)).update_nodes;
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

} // namespace opencal::pipeline
