#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>

namespace opencal::preprocessing {

PreprocessingResult PreprocessingPipeline::execute() {
    core::Index num_nodes = Nx_ * Ny_ * Nz_;

    // Initialize: everything is FLUID
    domain::FlagField ff(num_nodes);
    std::vector<int16_t> mat_ids(num_nodes, -1);  // -1 = no material assigned
    for (core::Index i = 0; i < num_nodes; ++i) {
        ff.set_flag(i, NodeFlag::FLUID);
    }

    // Voxelize: apply each zone in order (later zones override)
    for (size_t zi = 0; zi < zones_.size(); ++zi) {
        const auto& zs = zones_[zi];
        for (core::Index z = 0; z < Nz_; ++z) {
            for (core::Index y = 0; y < Ny_; ++y) {
                for (core::Index x = 0; x < Nx_; ++x) {
                    core::Vector<core::real_t, 3> p{
                        domain_min_[0] + static_cast<core::real_t>(x) * dx_[0],
                        domain_min_[1] + static_cast<core::real_t>(y) * dx_[1],
                        domain_min_[2] + static_cast<core::real_t>(z) * dx_[2]
                    };

                    if (zs.indicator->is_inside(p)) {
                        core::Index idx = z * (Nx_ * Ny_) + y * Nx_ + x;
                        ff.set_flag(idx, zs.flag_type);
                        mat_ids[idx] = static_cast<int16_t>(zi);
                    }
                }
            }
        }
    }

    // Build IndexLists from the populated FlagField
    domain::IndexLists il;
    std::vector<std::uint8_t> solid(num_nodes, std::uint8_t{0});
    for (core::Index i = 0; i < num_nodes; ++i) {
        NodeFlag nf = ff.get_flag(i);
        il.add_node(i, nf);
        solid[i] = core::is_solid(nf) ? std::uint8_t{1} : std::uint8_t{0};
    }

    // Build ZoneDescriptor list
    std::vector<ZoneDescriptor> descriptors;
    descriptors.reserve(zones_.size());
    for (const auto& zs : zones_) {
        descriptors.push_back({
            zs.name,
            zs.flag_type,
            zs.boundary_kind,
            zs.velocity,
            zs.density,
            zs.temperature,
            zs.wall_dir,
            zs.wall_axis,
            zs.material_name,
            zs.indicator,       // preserve for CurvedWall / LinkDetector
            domain_min_,        // needed by LinkDetector
            dx_,                // needed by LinkDetector
            zs.profile
        });
    }

    return {std::move(ff), std::move(il), std::move(descriptors),
            std::move(mat_ids), std::move(solid)};
}

} // namespace opencal::preprocessing
