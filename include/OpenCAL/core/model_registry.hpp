#pragma once
// ============================================================================
//  model_registry.hpp — runtime physics model factory
// ============================================================================
//
//  ModelRegistry maps (model_name, LatticeTag) → model factory.
//  Models self-register at static-init time via explicit template instantiation.
//
//  detect_lattice() infers the lattice tag from YAML configuration:
//    1. Physics.Lattice explicit field
//    2. Zone AABB dimensionality (3D → D3Q19, 2D → D2Q9)

#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/config_utils.hpp>
#include <configweave/config.h>

#include <functional>
#include <memory>
#include <string>
#include <unordered_map>

namespace opencal {

// Forward
class IPhysicsModel;

// ============================================================================
//  detect_lattice — infer LatticeTag from YAML config
// ============================================================================

inline LatticeTag detect_lattice(cfg::View root_view) {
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

// ============================================================================
//  ModelRegistry — singleton factory
// ============================================================================

class ModelRegistry {
public:
    using Creator = std::function<std::unique_ptr<IPhysicsModel>(cfg::View)>;

    static ModelRegistry& instance() {
        static ModelRegistry reg;
        return reg;
    }

    /// Register a model creator for a specific lattice tag.
    void regist(const std::string& model_name, LatticeTag tag, Creator creator) {
        registry_[model_name][tag] = std::move(creator);
    }

    /// Create a model instance.  Lattice tag is detected from the full config;
    /// the Physics sub-view is extracted and passed to the creator.
    std::unique_ptr<IPhysicsModel> create(
        const std::string& model_name,
        cfg::View full_config) const
    {
        LatticeTag tag = detect_lattice(full_config);
        auto it_model = registry_.find(model_name);
        if (it_model == registry_.end()) return nullptr;
        auto it_lat = it_model->second.find(tag);
        if (it_lat == it_model->second.end()) return nullptr;
        // Extract Physics sub-view for configure()
        auto phys_view = full_config.subobj("Physics");
        cfg::View phys = phys_view ? *phys_view : full_config;
        return it_lat->second(phys);
    }

    /// Query registered model names (for diagnostics).
    std::vector<std::string> model_names() const {
        std::vector<std::string> names;
        for (auto& [name, _] : registry_) names.push_back(name);
        return names;
    }

private:
    std::unordered_map<std::string,
        std::unordered_map<LatticeTag, Creator>> registry_;
};

} // namespace opencal
