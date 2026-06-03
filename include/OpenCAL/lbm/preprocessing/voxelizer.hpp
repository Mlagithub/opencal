#pragma once

#include <OpenCAL/lbm/core/types.hpp>
#include <OpenCAL/lbm/core/math/vector.hpp>
#include <OpenCAL/lbm/preprocessing/stl_parser.hpp>
#include <OpenCAL/lbm/domain/index_lists.hpp>
#include <vector>
#include <cmath>

namespace opencal::lbm::preprocessing {

class Voxelizer {
public:
    static core::Vector<float, 3> cross(const core::Vector<float, 3>& a, const core::Vector<float, 3>& b) {
        return {
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]
        };
    }

    // Möller-Trumbore intersection algorithm
    static bool ray_intersects_triangle(
        const core::Vector<float, 3>& ray_origin,
        const core::Vector<float, 3>& ray_dir,
        const Triangle& tri,
        float& out_t) 
    {
        constexpr float EPSILON = 1e-7f;
        core::Vector<float, 3> edge1 = tri.v2 - tri.v1;
        core::Vector<float, 3> edge2 = tri.v3 - tri.v1;
        core::Vector<float, 3> h = cross(ray_dir, edge2);
        float a = edge1.dot(h);

        if (a > -EPSILON && a < EPSILON)
            return false;

        float f = 1.0f / a;
        core::Vector<float, 3> s = ray_origin - tri.v1;
        float u = f * s.dot(h);

        if (u < 0.0f || u > 1.0f)
            return false;

        core::Vector<float, 3> q = cross(s, edge1);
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

    static bool is_inside(const core::Vector<float, 3>& point, const std::vector<Triangle>& triangles) {
        // Ray direction +Z, slightly perturbed to avoid edge hits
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

    static std::vector<bool> voxelize(
        const std::vector<Triangle>& triangles,
        core::Index Nx, core::Index Ny, core::Index Nz,
        const core::Vector<float, 3>& domain_min,
        const core::Vector<float, 3>& dx
    ) {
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
};

} // namespace opencal::lbm::preprocessing
