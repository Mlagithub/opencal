#pragma once

#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/preprocessing/voxelizer.hpp>
#include <memory>
#include <vector>
#include <cmath>
#include <algorithm>
#include <stdexcept>

namespace opencal::lbm::preprocessing {

/**
 * @brief Abstract geometry indicator: answers "is point inside this geometry?"
 *
 * All geometric primitives and CSG operations implement this interface.
 * The convention is: inside = solid region (for walls) or the region where
 * a boundary condition applies.
 */
class IGeometryIndicator {
public:
    virtual ~IGeometryIndicator() = default;
    virtual bool is_inside(const core::Vector<float, 3>& point) const = 0;
};

// =============================================================================
// Basic primitives
// =============================================================================

/**
 * @brief Axis-aligned bounding box indicator.
 *
 * A point is "inside" if it lies within [min_bound, max_bound] on all axes.
 */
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

/**
 * @brief Axis-aligned cylinder indicator (2.5D).
 *
 * The cylinder axis is aligned with one of the coordinate axes ("x", "y", or "z").
 * If height is not specified (height <= 0), the cylinder extends infinitely
 * along its axis — suitable for 2D cross-sections extruded in the third dimension.
 *
 * Convention: "inside" means distance from the axis <= radius
 *             AND within [axis_min, axis_max] along the axial direction.
 */
class CylinderIndicator : public IGeometryIndicator {
    core::Vector<float, 3> center_;
    float radius_;
    int axis_;      // 0=x, 1=y, 2=z
    float axis_min_; // lower bound along axis (inclusive)
    float axis_max_; // upper bound along axis (inclusive)
    bool finite_;   // false = infinite cylinder
public:
    /**
     * @param center  Base center point (all 3 coordinates).
     * @param radius  Cylinder radius.
     * @param axis    Axis direction: "x" (0), "y" (1), or "z" (2).
     * @param height  If > 0, the cylinder is finite with this height,
     *                centered on center[axis].  If <= 0, infinite.
     */
    CylinderIndicator(const core::Vector<float, 3>& center, float radius,
                      int axis = 2, float height = 0.0f)
        : center_(center), radius_(radius), axis_(axis), finite_(height > 0.0f)
    {
        if (axis_ < 0 || axis_ > 2) {
            throw std::invalid_argument("Cylinder axis must be 0 (x), 1 (y), or 2 (z)");
        }
        float half_h = height * 0.5f;
        axis_min_ = center_[axis_] - half_h;
        axis_max_ = center_[axis_] + half_h;
    }

    bool is_inside(const core::Vector<float, 3>& p) const override {
        // Check axial bounds first (cheap)
        if (finite_) {
            float ax = p[axis_];
            if (ax < axis_min_ || ax > axis_max_) return false;
        }

        // Radial distance squared from the axis
        int r1 = (axis_ + 1) % 3;
        int r2 = (axis_ + 2) % 3;
        float dr1 = p[r1] - center_[r1];
        float dr2 = p[r2] - center_[r2];
        return (dr1 * dr1 + dr2 * dr2) <= (radius_ * radius_);
    }
};

/**
 * @brief Sphere indicator.
 *
 * "Inside" means distance from center <= radius.
 */
class SphereIndicator : public IGeometryIndicator {
    core::Vector<float, 3> center_;
    float radius_;
public:
    SphereIndicator(const core::Vector<float, 3>& center, float radius)
        : center_(center), radius_(radius) {}

    bool is_inside(const core::Vector<float, 3>& p) const override {
        float dx = p[0] - center_[0];
        float dy = p[1] - center_[1];
        float dz = p[2] - center_[2];
        return (dx * dx + dy * dy + dz * dz) <= (radius_ * radius_);
    }
};

/**
 * @brief Half-space indicator defined by a plane.
 *
 * A point is "inside" if it lies on the side of the plane pointed to by
 * the normal vector:  dot(p - origin, normal) >= 0.
 *
 * This is the natural way to define inlet, outlet, and symmetry planes.
 * Example: a west inlet is PlaneIndicator({0,0,0}, {1,0,0}) — everything
 * with x >= 0 is "inside" the inlet zone.
 */
class PlaneIndicator : public IGeometryIndicator {
    core::Vector<float, 3> origin_;
    core::Vector<float, 3> normal_; // unit-length, pointing into the domain
public:
    PlaneIndicator(const core::Vector<float, 3>& origin,
                   const core::Vector<float, 3>& normal)
        : origin_(origin)
    {
        // Normalize the normal vector
        float len = std::sqrt(normal[0]*normal[0] + normal[1]*normal[1] + normal[2]*normal[2]);
        if (len < 1e-10f) {
            throw std::invalid_argument("PlaneIndicator: normal vector must be non-zero");
        }
        normal_ = {normal[0]/len, normal[1]/len, normal[2]/len};
    }

    bool is_inside(const core::Vector<float, 3>& p) const override {
        float d = (p[0] - origin_[0]) * normal_[0]
                + (p[1] - origin_[1]) * normal_[1]
                + (p[2] - origin_[2]) * normal_[2];
        return d >= 0.0f;
    }
};

// =============================================================================
// STL mesh indicator
// =============================================================================

/**
 * @brief Closed STL triangle mesh indicator using even-odd ray casting.
 */
class MeshIndicator : public IGeometryIndicator {
    std::vector<Triangle> triangles;
public:
    MeshIndicator(const std::vector<Triangle>& tris) : triangles(tris) {}

    bool is_inside(const core::Vector<float, 3>& p) const override {
        return Voxelizer::is_inside(p, triangles);
    }
};

// =============================================================================
// CSG (Constructive Solid Geometry) combinators
// =============================================================================

/**
 * @brief Boolean union: A ∪ B.  Inside if inside either A or B.
 */
class IndicatorUnion : public IGeometryIndicator {
    std::shared_ptr<IGeometryIndicator> a;
    std::shared_ptr<IGeometryIndicator> b;
public:
    IndicatorUnion(std::shared_ptr<IGeometryIndicator> a,
                   std::shared_ptr<IGeometryIndicator> b)
        : a(std::move(a)), b(std::move(b)) {}

    bool is_inside(const core::Vector<float, 3>& p) const override {
        return a->is_inside(p) || b->is_inside(p);
    }
};

/**
 * @brief Boolean difference: A \ B.  Inside if inside A but not B.
 */
class IndicatorDifference : public IGeometryIndicator {
    std::shared_ptr<IGeometryIndicator> a;
    std::shared_ptr<IGeometryIndicator> b;
public:
    IndicatorDifference(std::shared_ptr<IGeometryIndicator> a,
                        std::shared_ptr<IGeometryIndicator> b)
        : a(std::move(a)), b(std::move(b)) {}

    bool is_inside(const core::Vector<float, 3>& p) const override {
        return a->is_inside(p) && !b->is_inside(p);
    }
};

} // namespace opencal::lbm::preprocessing
