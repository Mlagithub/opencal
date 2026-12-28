#pragma once

#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/preprocessing/bvh.hpp>
#include <OpenCAL/preprocessing/stl_parser.hpp>

#include <cmath>
#include <limits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace opencal::preprocessing
{

    class Voxelizer
    {
      public:
        /// Construct with BVH reference for O(log M) triangle queries.
        explicit Voxelizer(const BVH &bvh) : bvh_(&bvh)
        {
        }

        // =========================================================================
        // Möller-Trumbore ray-triangle intersection (public, reusable)
        // =========================================================================
        static bool ray_intersects_triangle(const core::Vector<core::real_t, 3> &ray_origin,
                                            const core::Vector<core::real_t, 3> &ray_dir,
                                            const Triangle &tri, core::real_t &out_t);

        // =========================================================================
        // Static convenience: test against raw triangle list (O(M), no BVH).
        // Used by MeshIndicator for backward compatibility.
        // =========================================================================
        static bool is_inside(const core::Vector<core::real_t, 3> &point,
                              const std::vector<Triangle> &triangles);

        // =========================================================================
        // BVH-accelerated inside test — O(log M) per query
        // =========================================================================
        bool is_inside(const core::Vector<core::real_t, 3> &point) const;

        // =========================================================================
        // Voxelization — writes directly to FlagField with OpenMP parallelization
        // =========================================================================
        /// @param flag_field  Target FlagField to populate.
        /// @param Nx,Ny,Nz    Grid dimensions.
        /// @param domain_min  Physical origin of the domain.
        /// @param dx          Grid spacing.
        /// @param solid_flag  NodeFlag to assign to inside nodes (default: SOLID_BOUNCE_BACK).
        void voxelize(domain::FlagField &flag_field, core::Index Nx, core::Index Ny, core::Index Nz,
                      const core::Vector<core::real_t, 3> &domain_min,
                      const core::Vector<core::real_t, 3> &dx,
                      NodeFlag solid_flag = NodeFlag::SOLID_BOUNCE_BACK);

        // =========================================================================
        // Legacy: vector<bool> fallback (backward compat, no BVH)
        // =========================================================================
        /** @deprecated Use voxelize(FlagField&, ...) with BVH-accelerated path. */
        static std::vector<bool> voxelize(const std::vector<Triangle> &triangles, core::Index Nx,
                                          core::Index Ny, core::Index Nz,
                                          const core::Vector<core::real_t, 3> &domain_min,
                                          const core::Vector<core::real_t, 3> &dx);

      private:
        const BVH *bvh_;
    };

} // namespace opencal::preprocessing
