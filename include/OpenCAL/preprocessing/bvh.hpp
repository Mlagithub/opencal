#pragma once

#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/preprocessing/stl_parser.hpp>

#include <algorithm>
#include <limits>
#include <memory>
#include <vector>

namespace opencal::preprocessing
{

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
    class BVH
    {
      public:
        struct Node
        {
            core::Vector<core::real_t, 3> bmin, bmax; // axis-aligned bounding box
            int left = -1;                            // left child index (-1 = leaf)
            int right = -1;                           // right child index
            int tri_start = 0;                        // first triangle index in leaf
            int tri_count = 0;                        // number of triangles in leaf
        };

        /**
         * @brief Build a BVH from a list of triangles.
         *
         * @param triangles  Input triangles.
         * @param max_leaf   Maximum triangles per leaf node (default 4).
         */
        explicit BVH(const std::vector<Triangle> &triangles, int max_leaf = 4);

        /**
         * @brief Find the closest intersection of a ray with the BVH.
         *
         * @param origin     Ray origin.
         * @param dir        Ray direction (normalized).
         * @param[out] t     Intersection parameter (distance along ray).
         * @param[out] tri   The intersected triangle (if any).
         * @return true if an intersection was found within [0, t_max].
         */
        bool intersect(const core::Vector<core::real_t, 3> &origin,
                       const core::Vector<core::real_t, 3> &dir, core::real_t t_max,
                       core::real_t &out_t, Triangle &out_tri) const;

        /**
         * @brief True when any triangle lies within `radius` of `point`.
         *
         * Cheaper than a nearest-distance query because it stops at the first
         * triangle inside the sphere; used to keep solids thinner than one lattice
         * cell present in the geometry.
         */
        bool near(const core::Vector<core::real_t, 3> &point, core::real_t radius) const;

        /// Total number of BVH nodes.
        size_t node_count() const
        {
            return nodes_.size();
        } /// Total number of triangles.
        size_t triangle_count() const
        {
            return tris_.size();
        }

      private:
        void build(int node_idx, int start, int end, int max_leaf);

        void intersect_node(int node_idx, const core::Vector<core::real_t, 3> &origin,
                            const core::Vector<core::real_t, 3> &dir, core::real_t &t, bool &hit,
                            Triangle &out_tri) const;

        static bool aabb_hit(const Node &node, const core::Vector<core::real_t, 3> &origin,
                             const core::Vector<core::real_t, 3> &dir, core::real_t t_max);

        static bool ray_triangle(const core::Vector<core::real_t, 3> &origin,
                                 const core::Vector<core::real_t, 3> &dir, const Triangle &tri,
                                 core::real_t &out_t);

        std::vector<Node> nodes_;
        std::vector<Triangle> tris_;
        std::vector<int> tri_indices_;
    };

} // namespace opencal::preprocessing
