#pragma once
#include <OpenCAL/core/assert_policy.hpp>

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
#include <fstream>
#include <sstream>

namespace opencal::io {

// =============================================================================
// ZoneConfig -- typed zone definition, no YAML dependency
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
        if (boundary_kind_ == "CurvedWall")          return core::NodeFlag::SOLID_CURVED;
        if (boundary_kind_ == "MovingWall")          return core::NodeFlag::MOVING_WALL;
        if (boundary_kind_ == "VelocityInlet")        return core::NodeFlag::INLET_VELOCITY;
        if (boundary_kind_ == "PressureInlet")        return core::NodeFlag::INLET_PRESSURE;
        if (boundary_kind_ == "ZeroGradientOutlet")   return core::NodeFlag::OUTLET;
        if (boundary_kind_ == "ConvectiveOutlet")     return core::NodeFlag::OUTLET;
        if (boundary_kind_ == "ConvectiveOutflow")    return core::NodeFlag::OUTLET;
        if (boundary_kind_ == "Symmetry")             return core::NodeFlag::SYMMETRY;
        if (boundary_kind_ == "Periodic")             return core::NodeFlag::PERIODIC;
        ASSERT_CONFIG_VALID(false, "boundary_kind", "Unknown boundary kind: " + boundary_kind_);
    }

    core::Vector<float, 3> velocity() const { return velocity_; }
    float density()            const { return density_; }

    core::Vector<float, 3> box_min() const {
        ASSERT_REQUIRE(geom_type_ == "Box", "box_min() requires Box geometry");
        return {geom_[0], geom_[1], geom_[2]};
    }
    core::Vector<float, 3> box_max() const {
        ASSERT_REQUIRE(geom_type_ == "Box", "box_max() requires Box geometry");
        return {geom_[3], geom_[4], geom_[5]};
    }

    /// Axis-aligned bounding box encompassing this zone's geometry.
    /// Returns {min_x, min_y, min_z, max_x, max_y, max_z}.
    /// Plane indicators return infinite bounds (skipped by compute_grid).
    std::array<float, 6> bounding_box() const {
        if (geom_type_ == "Box") {
            return {geom_[0], geom_[1], geom_[2], geom_[3], geom_[4], geom_[5]};
        }
        if (geom_type_ == "Cylinder") {
            float cx = geom_[0], cy = geom_[1], cz = geom_[2];
            float r  = geom_[3];
            int   ax = static_cast<int>(geom_[4]);
            float hh = geom_[5] * 0.5f;  // half-height
            if (ax == 0)      return {cx - hh, cy - r, cz - r, cx + hh, cy + r, cz + r};
            else if (ax == 1) return {cx - r, cy - hh, cz - r, cx + r, cy + hh, cz + r};
            else              return {cx - r, cy - r, cz - hh, cx + r, cy + r, cz + hh};
        }
        if (geom_type_ == "Sphere") {
            float cx = geom_[0], cy = geom_[1], cz = geom_[2], r = geom_[3];
            return {cx - r, cy - r, cz - r, cx + r, cy + r, cz + r};
        }
        // Plane: infinite -- return sentinel
        return {0, 0, 0, 0, 0, 0};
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
        ASSERT_CONFIG_VALID(false, "geometry.type", "Unknown geometry type: " + geom_type_);
        return nullptr;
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
// LBMConfig -- all config access through typed interfaces (no raw YAML exposed)
// =============================================================================

class LBMConfig {
public:
    LBMConfig() = default;

    /// Load and parse a YAML / JSON configuration file.
    void load(const std::string& filepath);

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

    std::string dynamics() const;

    std::string sgs() const;

    std::string backend() const;

    std::string force() const;

    std::vector<std::string> observers() const;

    /**
     * @brief Compute grid dimensions from zone geometry bounds and dx.
     *
     * Iterates all zones, computes the union of their bounding boxes
     * (excluding Plane/ half-space indicators), and derives Nx/Ny/Nz.
     *
     * @param dx     Grid spacing (same for all directions).
     * @param[out] Nx,Ny,Nz  Computed grid resolution.
     * @param[out] domain_min  Physical origin of the domain.
     */
    void compute_grid(float dx,
                      core::Index& Nx, core::Index& Ny, core::Index& Nz,
                      core::Vector<float, 3>& domain_min) const;

private:
    // --- helpers: extract values from ParamWeave's cfg::View ---

    static std::string get_str(const cfg::View& v, const char* key,
                               const char* def = "");
    static double get_num(const cfg::View& v, const char* key, double def = 0.0);
    static float at_num(const cfg::View& v, size_t i, float def = 0.0f);

    void build_zones();

public:
    struct ValidationMessage { enum Level { INFO, WARNING, FATAL }; Level level; std::string message; };

    /// Validate configuration consistency.
    std::vector<ValidationMessage> validate() const;

    /// Dump full configuration schema with current values.
    std::string dump_schema() const;

private:
    paramweave::Parameter param_;
    std::vector<ZoneConfig> zones_;
};

} // namespace opencal::io
