#include <OpenCAL/core/model_registry.hpp>
#include <OpenCAL/physics/IPhysicsModel.hpp>

namespace opencal {

LatticeTag detect_lattice(cfg::View root_view) {
    // Priority 1: explicit Physics.Lattice
    auto explicit_str = core::get_val_or<std::string>(
        root_view, "Physics.Lattice", std::string{});
    if (!explicit_str.empty()) {
        if (explicit_str == "D2Q5")  return LatticeTag::D2Q5;
        if (explicit_str == "D2Q9")  return LatticeTag::D2Q9;
        if (explicit_str == "D3Q7")  return LatticeTag::D3Q7;
        if (explicit_str == "D3Q19") return LatticeTag::D3Q19;
        if (explicit_str == "D3Q27") return LatticeTag::D3Q27;
    }

    // Priority 2: infer dimensionality from Zone AABB
    auto zones_obj = root_view.subobj("Zones");
    if (zones_obj) {
        auto zones_arr = zones_obj->array_view();
        if (zones_arr && zones_arr->size() > 0) {
            float vmin_z = 1e30f, vmax_z = -1e30f;
            bool has_geometry = false;
            for (size_t i = 0; i < zones_arr->size(); ++i) {
                auto zv = zones_obj->at(i);
                if (!zv) continue;
                auto geom = zv->subobj("geometry");
                if (!geom) continue;
                auto gt = core::get_opt<std::string>(geom.value(), "type");
                if (!gt || *gt == "Plane") continue;

                has_geometry = true;
                if (*gt == "Box") {
                    auto lo = core::get_vec_or<float, 3>(geom.value(), "min");
                    auto hi = core::get_vec_or<float, 3>(geom.value(), "max");
                    vmin_z = std::min(vmin_z, lo[2]);
                    vmax_z = std::max(vmax_z, hi[2]);
                } else if (*gt == "Sphere") {
                    auto c = core::get_vec_or<float, 3>(geom.value(), "center");
                    float r = core::get_val_or<float>(geom.value(), "radius", 0.0f);
                    vmin_z = std::min(vmin_z, c[2] - r);
                    vmax_z = std::max(vmax_z, c[2] + r);
                } else if (*gt == "Cylinder") {
                    auto c = core::get_vec_or<float, 3>(geom.value(), "center");
                    float h = core::get_val_or<float>(geom.value(), "height", 0.0f);
                    vmin_z = std::min(vmin_z, c[2] - h * 0.5f);
                    vmax_z = std::max(vmax_z, c[2] + h * 0.5f);
                }
            }
            if (has_geometry && (vmax_z - vmin_z) > 1e-6f)
                return LatticeTag::D3Q19;
        }
    }

    // Priority 3: default 2D
    return LatticeTag::D2Q9;
}

std::unique_ptr<IPhysicsModel> ModelRegistry::create(
    const std::string& model_name,
    cfg::View full_config) const
{
    LatticeTag tag = detect_lattice(full_config);
    auto it_model = registry_.find(model_name);
    if (it_model == registry_.end()) {
        OPENCAL_ERROR("ModelRegistry: Model '", model_name, "' not found.");
        ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Model", "Model not found in registry");
        return nullptr;
    }
    auto it_lat = it_model->second.find(tag);
    if (it_lat == it_model->second.end()) {
        OPENCAL_ERROR("ModelRegistry: Model '", model_name, "' does not support the requested lattice type.");
        ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Lattice", "Lattice type not supported by model");
        return nullptr;
    }
    // Extract Physics sub-view for configure()
    auto phys_view = full_config.subobj("Physics");
    cfg::View phys = phys_view ? *phys_view : full_config;
    return it_lat->second(phys);
}

std::vector<std::string> ModelRegistry::model_names() const {
    std::vector<std::string> names;
    for (auto& [name, _] : registry_) names.push_back(name);
    return names;
}

} // namespace opencal
