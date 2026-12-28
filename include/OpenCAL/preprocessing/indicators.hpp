#pragma once

#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/preprocessing/voxelizer.hpp>

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

namespace opencal::preprocessing
{

    /**
     * @brief Abstract geometry indicator: answers "is point inside this geometry?"
     *
     * All geometric primitives and CSG operations implement this interface.
     * The convention is: inside = solid region (for walls) or the region where
     * a boundary condition applies.
     */
    class IGeometryIndicator
    {
      public:
        virtual ~IGeometryIndicator() = default;
        virtual bool is_inside(const core::Vector<core::real_t, 3> &point) const = 0;
    };

    // =============================================================================
    // Basic primitives
    // =============================================================================

    /**
     * @brief Axis-aligned bounding box indicator.
     *
     * A point is "inside" if it lies within [min_bound, max_bound] on all axes.
     */
    class BoxIndicator : public IGeometryIndicator
    {
        core::Vector<core::real_t, 3> min_bound;
        core::Vector<core::real_t, 3> max_bound;

      public:
        BoxIndicator(const core::Vector<core::real_t, 3> &min_b,
                     const core::Vector<core::real_t, 3> &max_b)
            : min_bound(min_b), max_bound(max_b)
        {
        }

        bool is_inside(const core::Vector<core::real_t, 3> &p) const override
        {
            return p[0] >= min_bound[0] && p[0] <= max_bound[0] && p[1] >= min_bound[1] &&
                   p[1] <= max_bound[1] && p[2] >= min_bound[2] && p[2] <= max_bound[2];
        }
    };

    /**
     * @brief Axis-aligned cylinder indicator (2.5D).
     *
     * The cylinder axis is aligned with one of the coordinate axes ("x", "y", or "z").
     * If height is not specified (height <= 0), the cylinder extends infinitely
     * along its axis suitable for 2D cross-sections extruded in the third dimension.
     *
     * Convention: "inside" means distance from the axis <= radius
     *             AND within [axis_min, axis_max] along the axial direction.
     */
    class CylinderIndicator : public IGeometryIndicator
    {
        core::Vector<core::real_t, 3> center_;
        core::real_t radius_;
        int axis_;              // 0=x, 1=y, 2=z
        core::real_t axis_min_; // lower bound along axis (inclusive)
        core::real_t axis_max_; // upper bound along axis (inclusive)
        bool finite_;           // false = infinite cylinder
      public:
        /**
         * @param center  Base center point (all 3 coordinates).
         * @param radius  Cylinder radius.
         * @param axis    Axis direction: "x" (0), "y" (1), or "z" (2).
         * @param height  If > 0, the cylinder is finite with this height,
         *                centered on center[axis].  If <= 0, infinite.
         */
        CylinderIndicator(const core::Vector<core::real_t, 3> &center, core::real_t radius,
                          int axis = 2, core::real_t height = 0.0f)
            : center_(center), radius_(radius), axis_(axis), finite_(height > 0.0f)
        {
            ASSERT_ARG_VALID(axis_ >= 0 && axis_ <= 2, "axis",
                             "Cylinder axis must be 0 (x), 1 (y), or 2 (z)");
            core::real_t half_h = height * 0.5f;
            axis_min_ = center_[axis_] - half_h;
            axis_max_ = center_[axis_] + half_h;
        }

        bool is_inside(const core::Vector<core::real_t, 3> &p) const override
        {
            // Check axial bounds first (cheap)
            if (finite_)
            {
                core::real_t ax = p[axis_];
                if (ax < axis_min_ || ax > axis_max_)
                    return false;
            }

            // Radial distance squared from the axis
            int r1 = (axis_ + 1) % 3;
            int r2 = (axis_ + 2) % 3;
            core::real_t dr1 = p[r1] - center_[r1];
            core::real_t dr2 = p[r2] - center_[r2];
            return (dr1 * dr1 + dr2 * dr2) <= (radius_ * radius_);
        }
    };

    /**
     * @brief Sphere indicator.
     *
     * "Inside" means distance from center <= radius.
     */
    class SphereIndicator : public IGeometryIndicator
    {
        core::Vector<core::real_t, 3> center_;
        core::real_t radius_;

      public:
        SphereIndicator(const core::Vector<core::real_t, 3> &center, core::real_t radius)
            : center_(center), radius_(radius)
        {
        }

        bool is_inside(const core::Vector<core::real_t, 3> &p) const override
        {
            core::real_t dx = p[0] - center_[0];
            core::real_t dy = p[1] - center_[1];
            core::real_t dz = p[2] - center_[2];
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
     * Example: a west inlet is PlaneIndicator({0,0,0}, {1,0,0}) �?everything
     * with x >= 0 is "inside" the inlet zone.
     */
    class PlaneIndicator : public IGeometryIndicator
    {
        core::Vector<core::real_t, 3> origin_;
        core::Vector<core::real_t, 3> normal_; // unit-length, pointing into the domain
      public:
        PlaneIndicator(const core::Vector<core::real_t, 3> &origin,
                       const core::Vector<core::real_t, 3> &normal)
            : origin_(origin)
        {
            // Normalize the normal vector
            core::real_t len =
                std::sqrt(normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]);
            ASSERT_ARG_VALID(len >= 1e-10f, "normal",
                             "PlaneIndicator: normal vector must be non-zero");
            normal_ = {normal[0] / len, normal[1] / len, normal[2] / len};
        }

        bool is_inside(const core::Vector<core::real_t, 3> &p) const override
        {
            core::real_t d = (p[0] - origin_[0]) * normal_[0] + (p[1] - origin_[1]) * normal_[1] +
                             (p[2] - origin_[2]) * normal_[2];
            return d >= 0.0f;
        }
    };

    // =============================================================================
    // STL mesh indicator
    // =============================================================================

    /**
     * @brief Closed triangle mesh indicator using BVH-accelerated even-odd ray casting.
     *
     * The BVH is built once at construction so node classification and link
     * detection stay O(log M) per query instead of scanning every triangle.
     *
     * `shell_radius` adds nodes within that distance of the surface.  A lattice
     * cell spans one dx, so a wing or fin thinner than a cell contains no sample
     * point: interior marking alone would delete it from the geometry.  The shell
     * keeps such parts as a one-cell-thick wall.
     */
    class MeshIndicator : public IGeometryIndicator
    {
      public:
        explicit MeshIndicator(const std::vector<Triangle> &tris, core::real_t shell_radius = 0.0f)
            : bvh_(tris), shell_radius_(shell_radius)
        {
        }

        bool is_inside(const core::Vector<core::real_t, 3> &p) const override
        {
            if (shell_radius_ > 0.0f && bvh_.near(p, shell_radius_))
                return true;
            return Voxelizer(bvh_).is_inside(p);
        }

      private:
        BVH bvh_;
        core::real_t shell_radius_ = 0.0f;
    };

    // =============================================================================
    // CSG (Constructive Solid Geometry) combinators
    // =============================================================================

    /**
     * @brief Boolean union: A �?B.  Inside if inside either A or B.
     */
    class IndicatorUnion : public IGeometryIndicator
    {
        std::shared_ptr<IGeometryIndicator> a;
        std::shared_ptr<IGeometryIndicator> b;

      public:
        IndicatorUnion(std::shared_ptr<IGeometryIndicator> a, std::shared_ptr<IGeometryIndicator> b)
            : a(std::move(a)), b(std::move(b))
        {
        }

        bool is_inside(const core::Vector<core::real_t, 3> &p) const override
        {
            return a->is_inside(p) || b->is_inside(p);
        }
    };

    /**
     * @brief Boolean difference: A \ B.  Inside if inside A but not B.
     */
    class IndicatorDifference : public IGeometryIndicator
    {
        std::shared_ptr<IGeometryIndicator> a;
        std::shared_ptr<IGeometryIndicator> b;

      public:
        IndicatorDifference(std::shared_ptr<IGeometryIndicator> a,
                            std::shared_ptr<IGeometryIndicator> b)
            : a(std::move(a)), b(std::move(b))
        {
        }

        bool is_inside(const core::Vector<core::real_t, 3> &p) const override
        {
            return a->is_inside(p) && !b->is_inside(p);
        }
    };

} // namespace opencal::preprocessing
