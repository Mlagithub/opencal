#pragma once

#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/preprocessing/stl_parser.hpp>
#include <vector>
#include <algorithm>
#include <memory>
#include <limits>

namespace opencal::lbm::preprocessing {

/**
 * @brief Bounding Volume Hierarchy for fast triangle intersection queries.
 *
 * Builds a binary BVH tree over a set of triangles using a simple
 * spatial median split (SAH-quality but without the SAH cost).
 * Reduces ray-triangle intersection from O(M) to O(log M), which is
 * the critical optimization for industrial CAD models (10^5+ triangles).
 *
 * The tree is built once during preprocessing (cold path) and queried
 * repeatedly during voxelization and link detection.
 *
 * Memory: 2 * M - 1 nodes, each with an AABB.  For 10^6 triangles,
 * this is ~64 MB — acceptable for cold-path preprocessing.
 */
class BVH {
public:
    struct Node {
        core::Vector<float, 3> bmin, bmax;  // axis-aligned bounding box
        int left  = -1;                      // left child index (-1 = leaf)
        int right = -1;                      // right child index
        int tri_start = 0;                   // first triangle index in leaf
        int tri_count = 0;                   // number of triangles in leaf
    };

    /**
     * @brief Build a BVH from a list of triangles.
     *
     * @param triangles  Input triangles.
     * @param max_leaf   Maximum triangles per leaf node (default 4).
     */
    explicit BVH(const std::vector<Triangle>& triangles, int max_leaf = 4) {
        tris_ = triangles;
        tri_indices_.resize(tris_.size());
        for (size_t i = 0; i < tris_.size(); ++i) tri_indices_[i] = static_cast<int>(i);

        nodes_.reserve(2 * tris_.size());
        nodes_.push_back({});  // root placeholder
        build(0, 0, static_cast<int>(tris_.size()), max_leaf);
    }

    /**
     * @brief Find the closest intersection of a ray with the BVH.
     *
     * @param origin     Ray origin.
     * @param dir        Ray direction (normalized).
     * @param[out] t     Intersection parameter (distance along ray).
     * @param[out] tri   The intersected triangle (if any).
     * @return true if an intersection was found within [0, t_max].
     */
    bool intersect(const core::Vector<float, 3>& origin,
                   const core::Vector<float, 3>& dir,
                   float t_max,
                   float& out_t,
                   Triangle& out_tri) const {
        float t = t_max;
        bool hit = false;
        intersect_node(0, origin, dir, t, hit, out_tri);
        if (hit) out_t = t;
        return hit;
    }

    /// Total number of BVH nodes.
    size_t node_count() const { return nodes_.size(); }

    /// Total number of triangles.
    size_t triangle_count() const { return tris_.size(); }

private:
    void build(int node_idx, int start, int end, int max_leaf) {
        Node& node = nodes_[node_idx];

        // Compute AABB for this range
        node.bmin = {std::numeric_limits<float>::max(),
                     std::numeric_limits<float>::max(),
                     std::numeric_limits<float>::max()};
        node.bmax = {-std::numeric_limits<float>::max(),
                     -std::numeric_limits<float>::max(),
                     -std::numeric_limits<float>::max()};

        for (int i = start; i < end; ++i) {
            const auto& tri = tris_[tri_indices_[i]];
            for (int d = 0; d < 3; ++d) {
                float min_v = std::min({tri.v1[d], tri.v2[d], tri.v3[d]});
                float max_v = std::max({tri.v1[d], tri.v2[d], tri.v3[d]});
                node.bmin[d] = std::min(node.bmin[d], min_v);
                node.bmax[d] = std::max(node.bmax[d], max_v);
            }
        }

        int count = end - start;
        if (count <= max_leaf) {
            node.tri_start = start;
            node.tri_count = count;
            return;
        }

        // Split along longest axis
        int axis = 0;
        float ext_x = node.bmax[0] - node.bmin[0];
        float ext_y = node.bmax[1] - node.bmin[1];
        float ext_z = node.bmax[2] - node.bmin[2];
        if (ext_y > ext_x) axis = 1;
        if (ext_z > std::max(ext_x, ext_y)) axis = 2;

        float mid = (node.bmin[axis] + node.bmax[axis]) * 0.5f;

        auto mid_it = std::partition(tri_indices_.begin() + start,
                                     tri_indices_.begin() + end,
                                     [&](int ti) {
            const auto& t = tris_[ti];
            float centroid = (t.v1[axis] + t.v2[axis] + t.v3[axis]) / 3.0f;
            return centroid < mid;
        });

        int mid_idx = static_cast<int>(mid_it - tri_indices_.begin());
        if (mid_idx == start || mid_idx == end) {
            // Degenerate split — fall back to equal partition
            mid_idx = start + count / 2;
        }

        int left_idx  = static_cast<int>(nodes_.size());
        int right_idx = left_idx + 1;
        nodes_.push_back({});
        nodes_.push_back({});
        node.left  = left_idx;
        node.right = right_idx;

        build(left_idx,  start,    mid_idx, max_leaf);
        build(right_idx, mid_idx,  end,     max_leaf);
    }

    void intersect_node(int node_idx,
                        const core::Vector<float, 3>& origin,
                        const core::Vector<float, 3>& dir,
                        float& t, bool& hit, Triangle& out_tri) const {
        const Node& node = nodes_[node_idx];

        // Ray-AABB intersection test
        if (!aabb_hit(node, origin, dir, t)) return;

        if (node.left < 0) {
            // Leaf — test triangles
            for (int i = 0; i < node.tri_count; ++i) {
                const auto& tri = tris_[tri_indices_[node.tri_start + i]];
                float tri_t;
                if (ray_triangle(origin, dir, tri, tri_t) && tri_t < t) {
                    t = tri_t;
                    hit = true;
                    out_tri = tri;
                }
            }
        } else {
            intersect_node(node.left,  origin, dir, t, hit, out_tri);
            intersect_node(node.right, origin, dir, t, hit, out_tri);
        }
    }

    static bool aabb_hit(const Node& node,
                         const core::Vector<float, 3>& origin,
                         const core::Vector<float, 3>& dir, float t_max) {
        float tmin = 0.0f, tmax = t_max;
        for (int d = 0; d < 3; ++d) {
            float inv_d = 1.0f / dir[d];
            float t0 = (node.bmin[d] - origin[d]) * inv_d;
            float t1 = (node.bmax[d] - origin[d]) * inv_d;
            if (inv_d < 0.0f) std::swap(t0, t1);
            tmin = std::max(tmin, t0);
            tmax = std::min(tmax, t1);
            if (tmax < tmin) return false;
        }
        return true;
    }

    static bool ray_triangle(const core::Vector<float, 3>& origin,
                             const core::Vector<float, 3>& dir,
                             const Triangle& tri, float& out_t) {
        constexpr float EPS = 1e-7f;
        core::Vector<float, 3> e1 = tri.v2 - tri.v1;
        core::Vector<float, 3> e2 = tri.v3 - tri.v1;
        core::Vector<float, 3> h = {dir[1]*e2[2] - dir[2]*e2[1],
                                     dir[2]*e2[0] - dir[0]*e2[2],
                                     dir[0]*e2[1] - dir[1]*e2[0]};
        float a = e1[0]*h[0] + e1[1]*h[1] + e1[2]*h[2];
        if (a > -EPS && a < EPS) return false;

        float f = 1.0f / a;
        core::Vector<float, 3> s = {origin[0]-tri.v1[0], origin[1]-tri.v1[1], origin[2]-tri.v1[2]};
        float u = f * (s[0]*h[0] + s[1]*h[1] + s[2]*h[2]);
        if (u < 0.0f || u > 1.0f) return false;

        core::Vector<float, 3> q = {s[1]*e1[2] - s[2]*e1[1],
                                     s[2]*e1[0] - s[0]*e1[2],
                                     s[0]*e1[1] - s[1]*e1[0]};
        float v = f * (dir[0]*q[0] + dir[1]*q[1] + dir[2]*q[2]);
        if (v < 0.0f || u + v > 1.0f) return false;

        out_t = f * (e2[0]*q[0] + e2[1]*q[1] + e2[2]*q[2]);
        return out_t > EPS;
    }

    std::vector<Node> nodes_;
    std::vector<Triangle> tris_;
    std::vector<int> tri_indices_;
};

} // namespace opencal::lbm::preprocessing
