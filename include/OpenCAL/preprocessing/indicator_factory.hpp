#pragma once

#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/preprocessing/indicators.hpp>

#include <yaml-cpp/yaml.h>

#include <memory>
#include <string>

namespace opencal::preprocessing
{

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
    std::shared_ptr<IGeometryIndicator> create_indicator(const YAML::Node &geom);

} // namespace opencal::preprocessing
