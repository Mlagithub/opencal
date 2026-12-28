#include <OpenCAL/preprocessing/bvh.hpp>

#include <algorithm>
#include <limits>

namespace opencal::preprocessing
{

    namespace
    {

        /// Squared distance from a point to an axis-aligned box (0 when inside).
        core::real_t point_aabb_sq_dist(const core::Vector<core::real_t, 3> &p,
                                        const core::Vector<core::real_t, 3> &bmin,
                                        const core::Vector<core::real_t, 3> &bmax)
        {
            core::real_t d2 = 0.0f;
            for (int d = 0; d < 3; ++d)
            {
                if (p[d] < bmin[d])
                {
                    const core::real_t delta = bmin[d] - p[d];
                    d2 += delta * delta;
                }
                else if (p[d] > bmax[d])
                {
                    const core::real_t delta = p[d] - bmax[d];
                    d2 += delta * delta;
                }
            }
            return d2;
        }

        /// Squared distance from a point to a triangle (closest point on its face).
        core::real_t point_triangle_sq_dist(const core::Vector<core::real_t, 3> &p,
                                            const Triangle &tri)
        {
            const auto &a = tri.v1;
            const auto &b = tri.v2;
            const auto &c = tri.v3;
            const auto ab = b - a;
            const auto ac = c - a;
            const auto ap = p - a;
            const core::real_t d1 = ab.dot(ap);
            const core::real_t d2 = ac.dot(ap);
            if (d1 <= 0.0f && d2 <= 0.0f)
                return ap.dot(ap);

            const auto bp = p - b;
            const core::real_t d3 = ab.dot(bp);
            const core::real_t d4 = ac.dot(bp);
            if (d3 >= 0.0f && d4 <= d3)
                return bp.dot(bp);

            const core::real_t vc = d1 * d4 - d3 * d2;
            if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f)
            {
                const core::real_t v = d1 / (d1 - d3);
                const auto q = a + ab * v;
                return (p - q).dot(p - q);
            }

            const auto cp = p - c;
            const core::real_t d5 = ab.dot(cp);
            const core::real_t d6 = ac.dot(cp);
            if (d6 >= 0.0f && d5 <= d6)
                return cp.dot(cp);

            const core::real_t vb = d5 * d2 - d1 * d6;
            if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f)
            {
                const core::real_t w = d2 / (d2 - d6);
                const auto q = a + ac * w;
                return (p - q).dot(p - q);
            }

            const core::real_t va = d3 * d6 - d5 * d4;
            if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f)
            {
                const core::real_t w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
                const auto q = b + (c - b) * w;
                return (p - q).dot(p - q);
            }

            const core::real_t denom = 1.0f / (va + vb + vc);
            const core::real_t v = vb * denom;
            const core::real_t w = vc * denom;
            const auto q = a + ab * v + ac * w;
            return (p - q).dot(p - q);
        }

        void near_node(const std::vector<BVH::Node> &nodes, const std::vector<Triangle> &tris,
                       const std::vector<int> &tri_indices, int idx,
                       const core::Vector<core::real_t, 3> &point, core::real_t radius_sq,
                       bool &hit)
        {
            if (hit)
                return;
            const auto &node = nodes[static_cast<size_t>(idx)];
            if (point_aabb_sq_dist(point, node.bmin, node.bmax) > radius_sq)
                return;

            if (node.left < 0)
            {
                for (int i = 0; i < node.tri_count; ++i)
                {
                    const auto &tri = tris[static_cast<size_t>(
                        tri_indices[static_cast<size_t>(node.tri_start + i)])];
                    if (point_triangle_sq_dist(point, tri) <= radius_sq)
                    {
                        hit = true;
                        return;
                    }
                }
                return;
            }

            near_node(nodes, tris, tri_indices, node.left, point, radius_sq, hit);
            near_node(nodes, tris, tri_indices, node.right, point, radius_sq, hit);
        }

    } // namespace

    bool BVH::near(const core::Vector<core::real_t, 3> &point, core::real_t radius) const
    {
        if (nodes_.empty() || radius <= 0.0f)
            return false;
        bool hit = false;
        near_node(nodes_, tris_, tri_indices_, 0, point, radius * radius, hit);
        return hit;
    }

    BVH::BVH(const std::vector<Triangle> &triangles, int max_leaf)
    {
        tris_ = triangles;
        tri_indices_.resize(tris_.size());
        for (size_t i = 0; i < tris_.size(); ++i)
            tri_indices_[i] = static_cast<int>(i);

        nodes_.reserve(2 * tris_.size());
        nodes_.push_back({}); // root placeholder
        build(0, 0, static_cast<int>(tris_.size()), max_leaf);
    }

    bool BVH::intersect(const core::Vector<core::real_t, 3> &origin,
                        const core::Vector<core::real_t, 3> &dir, core::real_t t_max,
                        core::real_t &out_t, Triangle &out_tri) const
    {
        core::real_t t = t_max;
        bool hit = false;
        intersect_node(0, origin, dir, t, hit, out_tri);
        if (hit)
            out_t = t;
        return hit;
    }

    void BVH::build(int node_idx, int start, int end, int max_leaf)
    {
        Node &node = nodes_[node_idx];

        // Compute AABB for this range
        node.bmin = {std::numeric_limits<core::real_t>::max(),
                     std::numeric_limits<core::real_t>::max(),
                     std::numeric_limits<core::real_t>::max()};
        node.bmax = {-std::numeric_limits<core::real_t>::max(),
                     -std::numeric_limits<core::real_t>::max(),
                     -std::numeric_limits<core::real_t>::max()};

        for (int i = start; i < end; ++i)
        {
            const auto &tri = tris_[tri_indices_[i]];
            for (int d = 0; d < 3; ++d)
            {
                core::real_t min_v = std::min({tri.v1[d], tri.v2[d], tri.v3[d]});
                core::real_t max_v = std::max({tri.v1[d], tri.v2[d], tri.v3[d]});
                node.bmin[d] = std::min(node.bmin[d], min_v);
                node.bmax[d] = std::max(node.bmax[d], max_v);
            }
        }

        int count = end - start;
        if (count <= max_leaf)
        {
            node.tri_start = start;
            node.tri_count = count;
            return;
        }

        // Split along longest axis
        int axis = 0;
        core::real_t ext_x = node.bmax[0] - node.bmin[0];
        core::real_t ext_y = node.bmax[1] - node.bmin[1];
        core::real_t ext_z = node.bmax[2] - node.bmin[2];
        if (ext_y > ext_x)
            axis = 1;
        if (ext_z > std::max(ext_x, ext_y))
            axis = 2;

        core::real_t mid = (node.bmin[axis] + node.bmax[axis]) * 0.5f;

        auto mid_it = std::partition(tri_indices_.begin() + start, tri_indices_.begin() + end,
                                     [&](int ti)
                                     {
                                         const auto &t = tris_[ti];
                                         core::real_t centroid =
                                             (t.v1[axis] + t.v2[axis] + t.v3[axis]) / 3.0f;
                                         return centroid < mid;
                                     });

        int mid_idx = static_cast<int>(mid_it - tri_indices_.begin());
        if (mid_idx == start || mid_idx == end)
        {
            // Degenerate split — fall back to equal partition
            mid_idx = start + count / 2;
        }

        int left_idx = static_cast<int>(nodes_.size());
        int right_idx = left_idx + 1;
        nodes_.push_back({});
        nodes_.push_back({});
        node.left = left_idx;
        node.right = right_idx;

        build(left_idx, start, mid_idx, max_leaf);
        build(right_idx, mid_idx, end, max_leaf);
    }

    void BVH::intersect_node(int node_idx, const core::Vector<core::real_t, 3> &origin,
                             const core::Vector<core::real_t, 3> &dir, core::real_t &t, bool &hit,
                             Triangle &out_tri) const
    {
        const Node &node = nodes_[node_idx];

        // Ray-AABB intersection test
        if (!aabb_hit(node, origin, dir, t))
            return;

        if (node.left < 0)
        {
            // Leaf — test triangles
            for (int i = 0; i < node.tri_count; ++i)
            {
                const auto &tri = tris_[tri_indices_[node.tri_start + i]];
                core::real_t tri_t;
                if (ray_triangle(origin, dir, tri, tri_t) && tri_t < t)
                {
                    t = tri_t;
                    hit = true;
                    out_tri = tri;
                }
            }
        }
        else
        {
            intersect_node(node.left, origin, dir, t, hit, out_tri);
            intersect_node(node.right, origin, dir, t, hit, out_tri);
        }
    }

    bool BVH::aabb_hit(const Node &node, const core::Vector<core::real_t, 3> &origin,
                       const core::Vector<core::real_t, 3> &dir, core::real_t t_max)
    {
        core::real_t tmin = 0.0f, tmax = t_max;
        for (int d = 0; d < 3; ++d)
        {
            core::real_t inv_d = 1.0f / dir[d];
            core::real_t t0 = (node.bmin[d] - origin[d]) * inv_d;
            core::real_t t1 = (node.bmax[d] - origin[d]) * inv_d;
            if (inv_d < 0.0f)
                std::swap(t0, t1);
            tmin = std::max(tmin, t0);
            tmax = std::min(tmax, t1);
            if (tmax < tmin)
                return false;
        }
        return true;
    }

    bool BVH::ray_triangle(const core::Vector<core::real_t, 3> &origin,
                           const core::Vector<core::real_t, 3> &dir, const Triangle &tri,
                           core::real_t &out_t)
    {
        constexpr core::real_t EPS = 1e-7f;
        core::Vector<core::real_t, 3> e1 = tri.v2 - tri.v1;
        core::Vector<core::real_t, 3> e2 = tri.v3 - tri.v1;
        core::Vector<core::real_t, 3> h = dir.cross(e2);
        core::real_t a = e1.dot(h);
        if (a > -EPS && a < EPS)
            return false;

        core::real_t f = 1.0f / a;
        core::Vector<core::real_t, 3> s = {origin[0] - tri.v1[0], origin[1] - tri.v1[1],
                                           origin[2] - tri.v1[2]};
        core::real_t u = f * s.dot(h);
        if (u < 0.0f || u > 1.0f)
            return false;

        core::Vector<core::real_t, 3> q = s.cross(e1);
        core::real_t v = f * dir.dot(q);
        if (v < 0.0f || u + v > 1.0f)
            return false;

        out_t = f * e2.dot(q);
        return out_t > EPS;
    }

} // namespace opencal::preprocessing
