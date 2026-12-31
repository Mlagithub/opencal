#pragma once
#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/config.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/domain/block_geometry.hpp>
#include <OpenCAL/domain/grid_classifier.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/dynamics/registered_models.hpp>
#include <OpenCAL/scheme/pdf_scheme_factory.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/physics/IPhysicsModel.hpp>
#include <OpenCAL/pipeline/interaction_registry.hpp>
#include <OpenCAL/pipeline/sweeps.hpp>
#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>
#include <OpenCAL/scheme/moment_scheme.hpp>
#include <OpenCAL/scheme/pdf_scheme.hpp>

#include "moment_assembler.hpp"
#include "moment_builder_support.hpp"

namespace opencal::pipeline
{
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
            const domain::ForceView *fluid_force = fluid.force_view ? &*fluid.force_view : nullptr;
            for (std::size_t distribution_index = 1; distribution_index < blk.distributions.size();
                 ++distribution_index)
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
                              "failed to create the scalar PDF engine for block '" + d.name + "'");
                if (auto *pdf = dynamic_cast<scheme::IPdfScheme *>(d.engine.get()))
                {
                    pdf->configure(model.physics_config());
                    pdf->set_flag_field(blk.flag_field.get());
                    pdf->set_link_table(d.link_table.get());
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
                    std::make_shared<moment_detail::FunctionSweep>(
                        [storage, alias_raw, fluid_force, body_force_copy, node_count]()
                        {
                            opencal::representation::moment::MomentView<dim> cur(
                                storage->current(), storage->macro_params(), storage->pi_params());
                            for (core::Index i = 0; i < node_count; ++i)
                            {
                                const core::real_t rho = cur.rho(i);
                                core::real_t u[dim];
                                core::real_t force[dim];
                                for (int axis = 0; axis < dim; ++axis)
                                {
                                    u[axis] = cur.u(i, axis);
                                    force[axis] = body_force_copy[static_cast<std::size_t>(axis)];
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
                            *d.engine,
                            core::span<const core::Index>(fluid_nodes.data(), fluid_nodes.size())),
                        d.name);
                }
            }
        }
    }

    template <class Lattice, class SgsModel>
    void MomentAssembler<Lattice, SgsModel>::validate_couplings(BuildState &state)
    {
        (void)state;
        for (const CouplingSpec &coupling : model.coupling_specs())
            dynamics::validate_coupling(RepresentationKind::Moment,
                                        moment_detail::coupling_kind_of(coupling), spec.backend);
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
    void MomentAssembler<Lattice, SgsModel>::build_scalar_boundaries(BuildState &state)
    {
        const std::vector<ScalarBoundarySpec> specs = model.scalar_boundaries();
        if (specs.empty())
            return;
        for (auto &blk : assembly.blocks)
            pipeline::ModelBoundaryBuilder(blk, *state.moment_scheme).add_all(specs);
    }

} // namespace opencal::pipeline
