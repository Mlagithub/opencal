#pragma once

#include <OpenCAL/preprocessing/indicators.hpp>
#include <memory>
#include <string>
#include <OpenCAL/core/assert_policy.hpp>
#include <yaml-cpp/yaml.h>

namespace opencal::preprocessing {

/**
 * @brief Create an IGeometryIndicator from a YAML geometry node.
 *
 * Supported types: Box, Plane, Cylinder, Sphere.
 *
 * Box:
 *   { type: "Box", min: [x,y,z], max: [x,y,z] }
 *
 * Plane:
 *   { type: "Plane", origin: [x,y,z], normal: [nx,ny,nz] }
 *
 * Cylinder:
 *   { type: "Cylinder", center: [x,y,z], radius: r, axis: "z", height: h }
 *   (height is optional; if omitted or <=0, cylinder is infinite)
 *
 * Sphere:
 *   { type: "Sphere", center: [x,y,z], radius: r }
 */
inline std::shared_ptr<IGeometryIndicator> create_indicator(const YAML::Node& geom) {
    auto type = geom["type"].as<std::string>();

    if (type == "Box") {
        auto mn = geom["min"]; auto mx = geom["max"];
        return std::make_shared<BoxIndicator>(
            core::Vector<float, 3>{mn[0].as<float>(), mn[1].as<float>(), mn[2].as<float>()},
            core::Vector<float, 3>{mx[0].as<float>(), mx[1].as<float>(), mx[2].as<float>()});
    }
    if (type == "Plane") {
        auto org = geom["origin"]; auto nrm = geom["normal"];
        return std::make_shared<PlaneIndicator>(
            core::Vector<float, 3>{org[0].as<float>(), org[1].as<float>(), org[2].as<float>()},
            core::Vector<float, 3>{nrm[0].as<float>(), nrm[1].as<float>(), nrm[2].as<float>()});
    }
    if (type == "Cylinder") {
        auto ctr = geom["center"];
        float r = geom["radius"].as<float>();
        std::string ax = geom["axis"] ? geom["axis"].as<std::string>() : "z";
        int axis = (ax == "x") ? 0 : (ax == "y") ? 1 : 2;
        float h = geom["height"] ? geom["height"].as<float>() : 0.0f;
        return std::make_shared<CylinderIndicator>(
            core::Vector<float, 3>{ctr[0].as<float>(), ctr[1].as<float>(), ctr[2].as<float>()},
            r, axis, h);
    }
    if (type == "Sphere") {
        auto ctr = geom["center"];
        float r = geom["radius"].as<float>();
        return std::make_shared<SphereIndicator>(
            core::Vector<float, 3>{ctr[0].as<float>(), ctr[1].as<float>(), ctr[2].as<float>()}, r);
    }

    ASSERT_CONFIG_VALID(false, "geometry.type", "Unknown geometry type: " + type);
    return nullptr;
}

} // namespace opencal::preprocessing
