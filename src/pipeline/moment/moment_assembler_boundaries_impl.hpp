#pragma once
#include <OpenCAL/boundaries/boundary_capabilities.hpp>
#include <OpenCAL/boundaries/boundary_constraint.hpp>
#include <OpenCAL/boundaries/zone_boundary.hpp>
#include <OpenCAL/communication/global_reduce.hpp>
#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/config.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/domain/block_geometry.hpp>
#include <OpenCAL/domain/grid_classifier.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/physics/IPhysicsModel.hpp>
#include <OpenCAL/pipeline/model_boundary_builder.hpp>
#include <OpenCAL/pipeline/moment/moment_block_projector.hpp>
#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>
#include <OpenCAL/scheme/moment_scheme.hpp>

#include <cmath>
#include <limits>

#include "moment_assembler.hpp"
#include "moment_builder_support.hpp"

namespace opencal::pipeline
{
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
            {
                zone_specs[zi] =
                    boundaries::make_boundary_spec_base(zd, static_cast<std::int16_t>(zi));
                // 与 PDF 侧同一份按 zone 的字段校验：在块循环与任何集合通信之前，
                // 所有 rank 对同一份配置得出同一结论。
                boundaries::validate_boundary_constraint_spec(zone_specs[zi], zd.name);
            }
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
                const auto nodes = moment_detail::collect_local_zone_nodes(
                    assembly, global_geometry, zd.flag_type);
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
            communication::global_max_array(core::span<core::real_t>(bounds.data(), bounds.size()));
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

                const auto zone_nodes = moment_detail::collect_local_zone_nodes(
                    assembly, global_geometry, zd.flag_type);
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
                    boundaries::attach_boundary_patch(boundary_spec, zone_nodes, state.nx, state.ny,
                                                      state.nz, dim);

                const pipeline::moment::BoundaryProjectionRequest projection_request{
                    zd.name, zd.boundary_kind, kind, &boundary_spec};
                const auto projection = state.projector->project_boundary_spec(projection_request);
                if (!projection.ok())
                {
                    local_error = projection.error;
                    break;
                }

                for (std::size_t local_block_index = 0; local_block_index < projection.specs.size();
                     ++local_block_index)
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
                        state.moment_scheme->add_boundary(static_cast<int>(local_block_index), kind,
                                                          local_spec);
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
        moment_detail::agree_local_error(assembly.use_mpi, "Zones.boundary", local_error);
    }

} // namespace opencal::pipeline
