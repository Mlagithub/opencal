#pragma once

#include <OpenCAL/lbm/core/math/vector.hpp>
#include <OpenCAL/lbm/preprocessing/voxelizer.hpp>
#include <memory>
#include <vector>

namespace opencal::lbm::preprocessing {

class IGeometryIndicator {
public:
    virtual ~IGeometryIndicator() = default;
    virtual bool is_inside(const core::Vector<float, 3>& point) const = 0;
};

class BoxIndicator : public IGeometryIndicator {
    core::Vector<float, 3> min_bound;
    core::Vector<float, 3> max_bound;
public:
    BoxIndicator(const core::Vector<float, 3>& min_b, const core::Vector<float, 3>& max_b)
        : min_bound(min_b), max_bound(max_b) {}
        
    bool is_inside(const core::Vector<float, 3>& p) const override {
        return p[0] >= min_bound[0] && p[0] <= max_bound[0] &&
               p[1] >= min_bound[1] && p[1] <= max_bound[1] &&
               p[2] >= min_bound[2] && p[2] <= max_bound[2];
    }
};

class MeshIndicator : public IGeometryIndicator {
    std::vector<Triangle> triangles;
public:
    MeshIndicator(const std::vector<Triangle>& tris) : triangles(tris) {}
    
    bool is_inside(const core::Vector<float, 3>& p) const override {
        return Voxelizer::is_inside(p, triangles);
    }
};

class IndicatorUnion : public IGeometryIndicator {
    std::shared_ptr<IGeometryIndicator> a;
    std::shared_ptr<IGeometryIndicator> b;
public:
    IndicatorUnion(std::shared_ptr<IGeometryIndicator> a, std::shared_ptr<IGeometryIndicator> b) : a(a), b(b) {}
    bool is_inside(const core::Vector<float, 3>& p) const override {
        return a->is_inside(p) || b->is_inside(p);
    }
};

class IndicatorDifference : public IGeometryIndicator {
    std::shared_ptr<IGeometryIndicator> a;
    std::shared_ptr<IGeometryIndicator> b;
public:
    IndicatorDifference(std::shared_ptr<IGeometryIndicator> a, std::shared_ptr<IGeometryIndicator> b) : a(a), b(b) {}
    bool is_inside(const core::Vector<float, 3>& p) const override {
        return a->is_inside(p) && !b->is_inside(p);
    }
};

} // namespace opencal::lbm::preprocessing
