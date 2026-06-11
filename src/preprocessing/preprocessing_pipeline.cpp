#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>

namespace opencal::preprocessing {

PreprocessingResult PreprocessingPipeline::execute() {
    core::Index num_nodes = Nx_ * Ny_ * Nz_;

    // Initialize: everything is FLUID
    domain::FlagField ff(num_nodes);
    for (core::Index i = 0; i < num_nodes; ++i) {
        ff.set_flag(i, core::NodeFlag::FLUID);
    }

    // Voxelize: apply each zone in order (later zones override)
    for (const auto& zs : zones_) {
        for (core::Index z = 0; z < Nz_; ++z) {
            for (core::Index y = 0; y < Ny_; ++y) {
                for (core::Index x = 0; x < Nx_; ++x) {
                    core::Vector<float, 3> p{
                        domain_min_[0] + static_cast<float>(x) * dx_[0],
                        domain_min_[1] + static_cast<float>(y) * dx_[1],
                        domain_min_[2] + static_cast<float>(z) * dx_[2]
                    };

                    if (zs.indicator->is_inside(p)) {
                        core::Index idx = z * (Nx_ * Ny_) + y * Nx_ + x;
                        ff.set_flag(idx, zs.flag_type);
                    }
                }
            }
        }
    }

    // Build IndexLists from the populated FlagField
    domain::IndexLists il;
    for (core::Index i = 0; i < num_nodes; ++i) {
        core::NodeFlag nf = ff.get_flag(i);
        il.add_node(i, nf);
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
            zs.wall_axis
        });
    }

    return {std::move(ff), std::move(il), std::move(descriptors)};
}

} // namespace opencal::preprocessing
