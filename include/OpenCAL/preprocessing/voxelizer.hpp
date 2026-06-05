#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/preprocessing/stl_parser.hpp>
#include <OpenCAL/preprocessing/bvh.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/indexing.hpp>
#include <vector>
#include <cmath>
#include <limits>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace opencal::lbm::preprocessing {

class Voxelizer {
public:
    /// Construct with BVH reference for O(log M) triangle queries.
    explicit Voxelizer(const BVH& bvh) : bvh_(&bvh) {}

    // =========================================================================
    // Möller-Trumbore ray-triangle intersection (public, reusable)
    // =========================================================================
    static bool ray_intersects_triangle(
        const core::Vector<float, 3>& ray_origin,
        const core::Vector<float, 3>& ray_dir,
        const Triangle& tri,
        float& out_t)
    {
        constexpr float EPSILON = 1e-7f;
        core::Vector<float, 3> edge1 = tri.v2 - tri.v1;
        core::Vector<float, 3> edge2 = tri.v3 - tri.v1;
        core::Vector<float, 3> h = ray_dir.cross(edge2);
        float a = edge1.dot(h);

        if (a > -EPSILON && a < EPSILON)
            return false;

        float f = 1.0f / a;
        core::Vector<float, 3> s = ray_origin - tri.v1;
        float u = f * s.dot(h);

        if (u < 0.0f || u > 1.0f)
            return false;

        core::Vector<float, 3> q = s.cross(edge1);
        float v = f * ray_dir.dot(q);

        if (v < 0.0f || u + v > 1.0f)
            return false;

        float t = f * edge2.dot(q);
        if (t > EPSILON) {
            out_t = t;
            return true;
        }
        return false;
    }

    // =========================================================================
    // Static convenience: test against raw triangle list (O(M), no BVH).
    // Used by MeshIndicator for backward compatibility.
    // =========================================================================
    static bool is_inside(const core::Vector<float, 3>& point,
                          const std::vector<Triangle>& triangles)
    {
        core::Vector<float, 3> ray_dir{0.001f, 0.003f, 1.0f};
        float len = std::sqrt(ray_dir[0]*ray_dir[0] + ray_dir[1]*ray_dir[1] + ray_dir[2]*ray_dir[2]);
        ray_dir[0] /= len; ray_dir[1] /= len; ray_dir[2] /= len;

        int intersections = 0;
        for (const auto& tri : triangles) {
            float t;
            if (ray_intersects_triangle(point, ray_dir, tri, t)) {
                intersections++;
            }
        }
        return (intersections % 2) != 0;
    }

    // =========================================================================
    // BVH-accelerated inside test — O(log M) per query
    // =========================================================================
    bool is_inside(const core::Vector<float, 3>& point) const {
        core::Vector<float, 3> ray_dir{0.001f, 0.003f, 1.0f};
        float len = std::sqrt(ray_dir[0]*ray_dir[0] + ray_dir[1]*ray_dir[1] + ray_dir[2]*ray_dir[2]);
        ray_dir[0] /= len; ray_dir[1] /= len; ray_dir[2] /= len;

        int intersections = 0;
        core::Vector<float, 3> p = point;
        float t_max = std::numeric_limits<float>::max();
        Triangle dummy;

        while (bvh_->intersect(p, ray_dir, t_max, t_max, dummy)) {
            intersections++;
            p = p + ray_dir * (t_max + 1e-5f);
            t_max = std::numeric_limits<float>::max();
        }
        return (intersections % 2) != 0;
    }

    // =========================================================================
    // Voxelization — writes directly to FlagField with OpenMP parallelization
    // =========================================================================
    /// @param flag_field  Target FlagField to populate.
    /// @param Nx,Ny,Nz    Grid dimensions.
    /// @param domain_min  Physical origin of the domain.
    /// @param dx          Grid spacing.
    /// @param solid_flag  NodeFlag to assign to inside nodes (default: SOLID_BOUNCE_BACK).
    void voxelize(
        domain::FlagField& flag_field,
        core::Index Nx, core::Index Ny, core::Index Nz,
        const core::Vector<float, 3>& domain_min,
        const core::Vector<float, 3>& dx,
        core::NodeFlag solid_flag = core::NodeFlag::SOLID_BOUNCE_BACK)
    {
        #ifdef _OPENMP
        #pragma omp parallel for collapse(3) schedule(static)
        #endif
        for (core::Index z = 0; z < Nz; ++z) {
            for (core::Index y = 0; y < Ny; ++y) {
                for (core::Index x = 0; x < Nx; ++x) {
                    core::Vector<float, 3> p{
                        domain_min[0] + static_cast<float>(x) * dx[0],
                        domain_min[1] + static_cast<float>(y) * dx[1],
                        domain_min[2] + static_cast<float>(z) * dx[2]
                    };
                    core::Index idx = domain::coord_to_index(x, y, z, Nx, Ny);

                    if (is_inside(p)) {
                        flag_field.set_flag(idx, solid_flag);
                    }
                }
            }
        }
    }

    // =========================================================================
    // Legacy: vector<bool> fallback (backward compat, no BVH)
    // =========================================================================
    /** @deprecated Use voxelize(FlagField&, ...) with BVH-accelerated path. */
    static std::vector<bool> voxelize(
        const std::vector<Triangle>& triangles,
        core::Index Nx, core::Index Ny, core::Index Nz,
        const core::Vector<float, 3>& domain_min,
        const core::Vector<float, 3>& dx)
    {
        std::vector<bool> is_solid(Nx * Ny * Nz, false);
        for (core::Index z = 0; z < Nz; ++z) {
            for (core::Index y = 0; y < Ny; ++y) {
                for (core::Index x = 0; x < Nx; ++x) {
                    core::Vector<float, 3> p{
                        domain_min[0] + static_cast<float>(x) * dx[0],
                        domain_min[1] + static_cast<float>(y) * dx[1],
                        domain_min[2] + static_cast<float>(z) * dx[2]
                    };
                    core::Index idx = z * (Nx * Ny) + y * Nx + x;

                    if (is_inside(p, triangles)) {
                        is_solid[idx] = true;
                    }
                }
            }
        }
        return is_solid;
    }

private:
    const BVH* bvh_;
};

} // namespace opencal::lbm::preprocessing
