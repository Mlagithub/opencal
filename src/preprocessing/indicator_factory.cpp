#include <OpenCAL/preprocessing/indicator_factory.hpp>

namespace opencal::preprocessing
{

    std::shared_ptr<IGeometryIndicator> create_indicator(const YAML::Node &geom)
    {
        auto type = geom["type"].as<std::string>();

        if (type == "Box")
        {
            auto mn = geom["min"];
            auto mx = geom["max"];
            return std::make_shared<BoxIndicator>(
                core::Vector<core::real_t, 3>{mn[0].as<core::real_t>(), mn[1].as<core::real_t>(),
                                              mn[2].as<core::real_t>()},
                core::Vector<core::real_t, 3>{mx[0].as<core::real_t>(), mx[1].as<core::real_t>(),
                                              mx[2].as<core::real_t>()});
        }
        if (type == "Plane")
        {
            auto org = geom["origin"];
            auto nrm = geom["normal"];
            return std::make_shared<PlaneIndicator>(
                core::Vector<core::real_t, 3>{org[0].as<core::real_t>(), org[1].as<core::real_t>(),
                                              org[2].as<core::real_t>()},
                core::Vector<core::real_t, 3>{nrm[0].as<core::real_t>(), nrm[1].as<core::real_t>(),
                                              nrm[2].as<core::real_t>()});
        }
        if (type == "Cylinder")
        {
            auto ctr = geom["center"];
            core::real_t r = geom["radius"].as<core::real_t>();
            std::string ax = geom["axis"] ? geom["axis"].as<std::string>() : "z";
            int axis = (ax == "x") ? 0 : (ax == "y") ? 1 : 2;
            core::real_t h = geom["height"] ? geom["height"].as<core::real_t>() : 0.0f;
            return std::make_shared<CylinderIndicator>(
                core::Vector<core::real_t, 3>{ctr[0].as<core::real_t>(), ctr[1].as<core::real_t>(),
                                              ctr[2].as<core::real_t>()},
                r, axis, h);
        }
        if (type == "Sphere")
        {
            auto ctr = geom["center"];
            core::real_t r = geom["radius"].as<core::real_t>();
            return std::make_shared<SphereIndicator>(
                core::Vector<core::real_t, 3>{ctr[0].as<core::real_t>(), ctr[1].as<core::real_t>(),
                                              ctr[2].as<core::real_t>()},
                r);
        }

        ASSERT_CONFIG_VALID(false, "geometry.type", "Unknown geometry type: " + type);
        return nullptr;
    }

} // namespace opencal::preprocessing
