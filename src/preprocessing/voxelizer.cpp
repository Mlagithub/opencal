#include <OpenCAL/preprocessing/voxelizer.hpp>

namespace opencal::preprocessing
{

    // =========================================================================
    // Möller-Trumbore ray-triangle intersection
    // =========================================================================
    bool Voxelizer::ray_intersects_triangle(const core::Vector<core::real_t, 3> &ray_origin,
                                            const core::Vector<core::real_t, 3> &ray_dir,
                                            const Triangle &tri, core::real_t &out_t)
    {
        constexpr core::real_t EPSILON = 1e-7f;
        core::Vector<core::real_t, 3> edge1 = tri.v2 - tri.v1;
        core::Vector<core::real_t, 3> edge2 = tri.v3 - tri.v1;
        core::Vector<core::real_t, 3> h = ray_dir.cross(edge2);
        core::real_t a = edge1.dot(h);

        if (a > -EPSILON && a < EPSILON)
            return false;

        core::real_t f = 1.0f / a;
        core::Vector<core::real_t, 3> s = ray_origin - tri.v1;
        core::real_t u = f * s.dot(h);

        if (u < 0.0f || u > 1.0f)
            return false;

        core::Vector<core::real_t, 3> q = s.cross(edge1);
        core::real_t v = f * ray_dir.dot(q);

        if (v < 0.0f || u + v > 1.0f)
            return false;

        core::real_t t = f * edge2.dot(q);
        if (t > EPSILON)
        {
            out_t = t;
            return true;
        }
        return false;
    }

    // =========================================================================
    // Static convenience: test against raw triangle list (O(M), no BVH)
    // =========================================================================
    bool Voxelizer::is_inside(const core::Vector<core::real_t, 3> &point,
                              const std::vector<Triangle> &triangles)
    {
        core::Vector<core::real_t, 3> ray_dir{0.001f, 0.003f, 1.0f};
        core::real_t len =
            std::sqrt(ray_dir[0] * ray_dir[0] + ray_dir[1] * ray_dir[1] + ray_dir[2] * ray_dir[2]);
        ray_dir[0] /= len;
        ray_dir[1] /= len;
        ray_dir[2] /= len;

        int intersections = 0;
        for (const auto &tri : triangles)
        {
            core::real_t t;
            if (ray_intersects_triangle(point, ray_dir, tri, t))
            {
                intersections++;
            }
        }
        return (intersections % 2) != 0;
    }

    // =========================================================================
    // BVH-accelerated inside test — O(log M) per query
    // =========================================================================
    bool Voxelizer::is_inside(const core::Vector<core::real_t, 3> &point) const
    {
        core::Vector<core::real_t, 3> ray_dir{0.001f, 0.003f, 1.0f};
        core::real_t len =
            std::sqrt(ray_dir[0] * ray_dir[0] + ray_dir[1] * ray_dir[1] + ray_dir[2] * ray_dir[2]);
        ray_dir[0] /= len;
        ray_dir[1] /= len;
        ray_dir[2] /= len;

        int intersections = 0;
        core::Vector<core::real_t, 3> p = point;
        core::real_t t_max = std::numeric_limits<core::real_t>::max();
        Triangle dummy;

        while (bvh_->intersect(p, ray_dir, t_max, t_max, dummy))
        {
            intersections++;
            p = p + ray_dir * (t_max + 1e-5f);
            t_max = std::numeric_limits<core::real_t>::max();
        }
        return (intersections % 2) != 0;
    }

    // =========================================================================
    // Voxelization — writes directly to FlagField with OpenMP parallelization
    // =========================================================================
    void Voxelizer::voxelize(domain::FlagField &flag_field, core::Index Nx, core::Index Ny,
                             core::Index Nz, const core::Vector<core::real_t, 3> &domain_min,
                             const core::Vector<core::real_t, 3> &dx, NodeFlag solid_flag)
    {
#ifdef _OPENMP
#if _OPENMP >= 200805
#pragma omp parallel for collapse(3) schedule(static)
#else
#pragma omp parallel for schedule(static)
#endif
#endif
        for (long long z = 0; z < static_cast<long long>(Nz); ++z)
        {
            for (long long y = 0; y < static_cast<long long>(Ny); ++y)
            {
                for (long long x = 0; x < static_cast<long long>(Nx); ++x)
                {
                    core::Vector<core::real_t, 3> p{
                        domain_min[0] + static_cast<core::real_t>(x) * dx[0],
                        domain_min[1] + static_cast<core::real_t>(y) * dx[1],
                        domain_min[2] + static_cast<core::real_t>(z) * dx[2]};
                    core::Index idx = core::lattice_flat_index(
                        core::LatticeIndex{static_cast<int>(x), static_cast<int>(y),
                                           static_cast<int>(z)},
                        static_cast<int>(Nx), static_cast<int>(Ny));

                    if (is_inside(p))
                    {
                        flag_field.set_flag(idx, solid_flag);
                    }
                }
            }
        }
    }

    // =========================================================================
    // Legacy: vector<bool> fallback (backward compat, no BVH)
    // =========================================================================
    std::vector<bool> Voxelizer::voxelize(const std::vector<Triangle> &triangles, core::Index Nx,
                                          core::Index Ny, core::Index Nz,
                                          const core::Vector<core::real_t, 3> &domain_min,
                                          const core::Vector<core::real_t, 3> &dx)
    {
        std::vector<bool> is_solid(Nx * Ny * Nz, false);
        for (long long z = 0; z < static_cast<long long>(Nz); ++z)
        {
            for (long long y = 0; y < static_cast<long long>(Ny); ++y)
            {
                for (long long x = 0; x < static_cast<long long>(Nx); ++x)
                {
                    core::Vector<core::real_t, 3> p{
                        domain_min[0] + static_cast<core::real_t>(x) * dx[0],
                        domain_min[1] + static_cast<core::real_t>(y) * dx[1],
                        domain_min[2] + static_cast<core::real_t>(z) * dx[2]};
                    core::Index idx = z * (Nx * Ny) + y * Nx + x;

                    if (is_inside(p, triangles))
                    {
                        is_solid[idx] = true;
                    }
                }
            }
        }
        return is_solid;
    }

} // namespace opencal::preprocessing
