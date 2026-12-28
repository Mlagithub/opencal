#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>

#include <OpenCAL/domain/block_geometry.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>

namespace opencal::preprocessing
{

    std::vector<ZoneDescriptor> PreprocessingPipeline::describe_zones() const
    {
        std::vector<ZoneDescriptor> descriptors;
        descriptors.reserve(zones_.size());
        for (const auto &zs : zones_)
        {
            descriptors.push_back({zs.name, zs.flag_type, zs.boundary_kind, zs.velocity, zs.density,
                                   zs.temperature, zs.wall_dir, zs.wall_axis, zs.material_name,
                                   zs.indicator, domain_min_, spacing_, zs.profile});
        }
        return descriptors;
    }

    BlockPreprocessingResult preprocess_block(const std::vector<ZoneDescriptor> &zones,
                                              const std::vector<int16_t> &zone_material_ids,
                                              const domain::BlockDomain &block,
                                              const GridSpec &global_grid, bool build_material_ids)
    {
        const domain::GridGeometry global_geometry(global_grid);
        const domain::BlockGeometry block_geometry(block, global_geometry);
        const core::Index total = block.total_nodes();

        domain::FlagField flag_field(total);
        std::vector<int16_t> material_ids;
        if (build_material_ids)
            material_ids.assign(static_cast<std::size_t>(total), 0);
        std::vector<std::uint8_t> solid(static_cast<std::size_t>(total), 0);

        block_geometry.for_each_memory_cell(
            [&](const core::LatticeIndex &, const core::LatticeIndex &global_cell,
                core::Index local_index)
            {
                if (!global_geometry.box().contains(global_cell))
                {
                    flag_field.set_flag(local_index, NodeFlag::SOLID_BOUNCE_BACK);
                    solid[static_cast<std::size_t>(local_index)] = 1;
                    return;
                }

                const core::Vector<core::real_t, 3> point{
                    global_grid.domain_min[0] +
                        static_cast<core::real_t>(global_cell.x) * global_grid.dx[0],
                    global_grid.domain_min[1] +
                        static_cast<core::real_t>(global_cell.y) * global_grid.dx[1],
                    global_grid.domain_min[2] +
                        static_cast<core::real_t>(global_cell.z) * global_grid.dx[2]};

                NodeFlag flag = NodeFlag::FLUID;
                int zone_index = -1;
                for (std::size_t zi = 0; zi < zones.size(); ++zi)
                {
                    const ZoneDescriptor &zone = zones[zi];
                    if (zone.indicator && zone.indicator->is_inside(point))
                    {
                        flag = zone.flag_type;
                        zone_index = static_cast<int>(zi);
                    }
                }

                flag_field.set_flag(local_index, flag);
                solid[static_cast<std::size_t>(local_index)] =
                    core::is_solid(flag) ? std::uint8_t{1} : std::uint8_t{0};
                if (build_material_ids && zone_index >= 0 &&
                    static_cast<std::size_t>(zone_index) < zone_material_ids.size())
                {
                    material_ids[static_cast<std::size_t>(local_index)] =
                        zone_material_ids[static_cast<std::size_t>(zone_index)];
                }
            });

        return {std::move(flag_field), std::move(material_ids), std::move(solid)};
    }

    namespace
    {
        /// Midpoint of one sampling interval in an inner axis range, in integer
        /// arithmetic so every rank lands on the same cell.
        core::Index sample_index(core::Index begin, core::Index end, int sample, int samples)
        {
            const core::Index length = end - begin;
            if (length <= 0)
                return begin;
            return begin + (static_cast<core::Index>(2 * sample + 1) * length) /
                               (2 * static_cast<core::Index>(samples));
        }
    } // namespace

    double estimate_fluid_fraction(const std::vector<ZoneDescriptor> &zones,
                                   const domain::BlockDomain &block, const GridSpec &global_grid,
                                   int samples_per_axis)
    {
        const domain::GridGeometry global_geometry(global_grid);
        const domain::BlockGeometry block_geometry(block, global_geometry);
        const int samples = samples_per_axis > 0 ? samples_per_axis : 1;

        const core::Index x_begin = block.inner_x_begin();
        const core::Index x_end = block.inner_x_end();
        const core::Index y_begin = block.inner_y_begin();
        const core::Index y_end = block.inner_y_end();
        const core::Index z_begin = block.inner_z_begin();
        const core::Index z_end = block.inner_z_end();

        std::size_t fluid = 0;
        std::size_t total = 0;
        for (int sz = 0; sz < samples; ++sz)
        {
            const core::Index mz = sample_index(z_begin, z_end, sz, samples);
            for (int sy = 0; sy < samples; ++sy)
            {
                const core::Index my = sample_index(y_begin, y_end, sy, samples);
                for (int sx = 0; sx < samples; ++sx)
                {
                    const core::Index mx = sample_index(x_begin, x_end, sx, samples);
                    const core::LatticeIndex global_cell =
                        block_geometry.to_global(core::LatticeIndex{
                            static_cast<int>(mx), static_cast<int>(my), static_cast<int>(mz)});
                    ++total;
                    if (!global_geometry.box().contains(global_cell))
                        continue;
                    const core::Vector<core::real_t, 3> point{
                        global_grid.domain_min[0] +
                            static_cast<core::real_t>(global_cell.x) * global_grid.dx[0],
                        global_grid.domain_min[1] +
                            static_cast<core::real_t>(global_cell.y) * global_grid.dx[1],
                        global_grid.domain_min[2] +
                            static_cast<core::real_t>(global_cell.z) * global_grid.dx[2]};

                    NodeFlag flag = NodeFlag::FLUID;
                    for (const ZoneDescriptor &zone : zones)
                    {
                        if (zone.indicator && zone.indicator->is_inside(point))
                            flag = zone.flag_type;
                    }
                    if (!core::is_solid(flag))
                        ++fluid;
                }
            }
        }
        if (total == 0)
            return 0.0;
        return static_cast<double>(fluid) / static_cast<double>(total);
    }

} // namespace opencal::preprocessing
