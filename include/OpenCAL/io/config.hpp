#pragma once

#include <paramweave/parameter.h>
#include <paramweave/parameter_template.h>
#include <OpenCAL/config/lbm_keys.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/preprocessing/indicator_factory.hpp>
#include <OpenCAL/preprocessing/indicators.hpp>
#include <string>
#include <vector>
#include <memory>
#include <stdexcept>

namespace opencal::lbm::io {

// =============================================================================
// ZoneConfig — typed zone definition, no YAML dependency
// =============================================================================

class ZoneConfig {
public:
    ZoneConfig() = default;

    // --- typed C++ interface (used by example code) ---

    const std::string& name()          const { return name_; }
    const std::string& geometry_type() const { return geom_type_; }
    const std::string& boundary_kind() const { return boundary_kind_; }

    core::NodeFlag node_flag() const {
        if (boundary_kind_ == "BounceBack")          return core::NodeFlag::SOLID_BOUNCE_BACK;
        if (boundary_kind_ == "MovingWall")          return core::NodeFlag::MOVING_WALL;
        if (boundary_kind_ == "VelocityInlet")        return core::NodeFlag::INLET_VELOCITY;
        if (boundary_kind_ == "PressureInlet")        return core::NodeFlag::INLET_PRESSURE;
        if (boundary_kind_ == "ZeroGradientOutlet")   return core::NodeFlag::OUTLET;
        if (boundary_kind_ == "Symmetry")             return core::NodeFlag::SYMMETRY;
        if (boundary_kind_ == "Periodic")             return core::NodeFlag::PERIODIC;
        throw std::runtime_error("Unknown boundary kind: " + boundary_kind_);
    }

    core::Vector<float, 3> velocity() const { return velocity_; }
    float density()            const { return density_; }

    core::Vector<float, 3> box_min() const {
        if (geom_type_ != "Box") throw std::runtime_error("box_min() only for Box");
        return {geom_[0], geom_[1], geom_[2]};
    }
    core::Vector<float, 3> box_max() const {
        if (geom_type_ != "Box") throw std::runtime_error("box_max() only for Box");
        return {geom_[3], geom_[4], geom_[5]};
    }

    std::shared_ptr<preprocessing::IGeometryIndicator> create_indicator() const {
        if (geom_type_ == "Box") {
            return std::make_shared<preprocessing::BoxIndicator>(
                core::Vector<float, 3>{geom_[0], geom_[1], geom_[2]},
                core::Vector<float, 3>{geom_[3], geom_[4], geom_[5]});
        }
        if (geom_type_ == "Plane") {
            return std::make_shared<preprocessing::PlaneIndicator>(
                core::Vector<float, 3>{geom_[0], geom_[1], geom_[2]},
                core::Vector<float, 3>{geom_[3], geom_[4], geom_[5]});
        }
        if (geom_type_ == "Cylinder") {
            return std::make_shared<preprocessing::CylinderIndicator>(
                core::Vector<float, 3>{geom_[0], geom_[1], geom_[2]},
                geom_[3], static_cast<int>(geom_[4]), geom_[5]);
        }
        if (geom_type_ == "Sphere") {
            return std::make_shared<preprocessing::SphereIndicator>(
                core::Vector<float, 3>{geom_[0], geom_[1], geom_[2]}, geom_[3]);
        }
        throw std::runtime_error("Unknown geometry type: " + geom_type_);
    }

private:
    friend class LBMConfig;  // only LBMConfig builds ZoneConfigs

    std::string name_;
    std::string geom_type_;
    std::string boundary_kind_;
    std::array<float, 6> geom_{};
    core::Vector<float, 3> velocity_{0, 0, 0};
    float density_ = 1.0f;
};

// =============================================================================
// LBMConfig — all config access through typed interfaces (no raw YAML exposed)
// =============================================================================

class LBMConfig {
public:
    LBMConfig() = default;

    /// Load and parse a YAML / JSON configuration file.
    void load(const std::string& filepath) {
        try {
            param_.load(filepath);
            build_zones();
            kp::io::message("Successfully loaded LBM configuration from: ", filepath);
        } catch (const std::exception& e) {
            kp::io::error("Failed to parse configuration file: ", filepath, " | ", e.what());
            throw std::runtime_error("Configuration load failed: " + std::string(e.what()));
        }
    }

    /// Typed-key access (ParamWeave schema keys).
    template <typename KeyType>
    typename KeyType::value_type get() const { return param_.get<KeyType>(); }

    /// Typed-key access with fallback.
    template <typename KeyType>
    typename KeyType::value_type get_or(typename KeyType::value_type fallback) const {
        return param_.get_or<KeyType>(fallback);
    }

    /// Typed zone definitions.
    const std::vector<ZoneConfig>& zones() const { return zones_; }

private:
    // --- helpers: extract values from ParamWeave's cfg::View ---

    static std::string get_str(const cfg::View& v, const char* key,
                               const char* def = "") {
        auto sub = v.subobj(key);
        if (!sub.has_value()) return def;
        auto s = sub->get_string();
        return s.has_value() ? *s : def;
    }

    static double get_num(const cfg::View& v, const char* key, double def = 0.0) {
        auto sub = v.subobj(key);
        if (!sub.has_value()) return def;
        auto n = sub->get_number();
        return n.has_value() ? static_cast<double>(*n) : def;
    }

    static float at_num(const cfg::View& v, size_t i, float def = 0.0f) {
        auto elem = v.at(i);
        if (!elem.has_value()) return def;
        auto n = elem->get_number();
        return n.has_value() ? static_cast<float>(*n) : def;
    }

    void build_zones() {
        zones_.clear();
        auto zv = param_.view("Zones");
        auto arr = zv.array_view();
        if (!arr.has_value()) return;

        for (size_t i = 0; i < arr->size(); ++i) {
            auto zv_i = zv.at(i);
            if (!zv_i.has_value()) continue;
            const auto& z = *zv_i;

            ZoneConfig zc;
            zc.name_          = get_str(z, "name");
            zc.boundary_kind_ = get_str(z, "boundary");
            zc.density_       = static_cast<float>(get_num(z, "density", 1.0));

            // Geometry
            auto g = z.subobj("geometry");
            if (!g.has_value()) continue;
            zc.geom_type_ = get_str(*g, "type");

            if (zc.geom_type_ == "Box") {
                auto mn = g->subobj("min"), mx = g->subobj("max");
                if (mn.has_value() && mx.has_value()) {
                    zc.geom_ = {at_num(*mn,0), at_num(*mn,1), at_num(*mn,2),
                                at_num(*mx,0), at_num(*mx,1), at_num(*mx,2)};
                }
            } else if (zc.geom_type_ == "Plane") {
                auto o = g->subobj("origin"), n = g->subobj("normal");
                if (o.has_value() && n.has_value()) {
                    zc.geom_ = {at_num(*o,0), at_num(*o,1), at_num(*o,2),
                                at_num(*n,0), at_num(*n,1), at_num(*n,2)};
                }
            } else if (zc.geom_type_ == "Cylinder") {
                auto c = g->subobj("center");
                float r = static_cast<float>(get_num(*g, "radius"));
                std::string ax = get_str(*g, "axis", "z");
                float af = (ax == "x") ? 0.f : (ax == "y") ? 1.f : 2.f;
                float h = static_cast<float>(get_num(*g, "height", 0.0));
                zc.geom_ = {c.has_value() ? at_num(*c,0) : 0.f,
                            c.has_value() ? at_num(*c,1) : 0.f,
                            c.has_value() ? at_num(*c,2) : 0.f,
                            r, af, h};
            } else if (zc.geom_type_ == "Sphere") {
                auto c = g->subobj("center");
                float r = static_cast<float>(get_num(*g, "radius"));
                zc.geom_ = {c.has_value() ? at_num(*c,0) : 0.f,
                            c.has_value() ? at_num(*c,1) : 0.f,
                            c.has_value() ? at_num(*c,2) : 0.f,
                            r, 0.f, 0.f};
            }

            // Velocity
            auto v = z.subobj("velocity");
            if (v.has_value()) {
                zc.velocity_ = {at_num(*v, 0), at_num(*v, 1), at_num(*v, 2)};
            }

            zones_.push_back(std::move(zc));
        }
    }

    paramweave::Parameter param_;
    std::vector<ZoneConfig> zones_;
};

} // namespace opencal::lbm::io
