#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/core/geometry_data/surface_data.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/indexing.hpp>
#include <OpenCAL/preprocessing/indicators.hpp>
#include <vector>
#include <unordered_map>
#include <cmath>

namespace opencal::preprocessing {

/// @brief CutLink is now an alias for the unified core::SurfaceData contract.
/// Kept for backward compatibility; prefer core::SurfaceData in new code.
using CutLink = core::SurfaceData;

/**
 * @brief Detects cut-links between SOLID_CURVED and FLUID nodes.
 *
 * For each SOLID_CURVED node, iterates over all lattice directions.
 * When a FLUID neighbor is found, performs binary search along the
 * link to find the wall surface, then computes q and normal.
 *
 * The indicator's is_inside() is used to determine the wall location.
 * For implicit indicators (Cylinder, Sphere), the binary search is fast
 * and accurate.  For MeshIndicator with BVH, the ray intersection
 * can be used directly (future optimization).
 *
 * Complexity: O(|SOLID_CURVED| × Q × log(1/epsilon))
 * This is a cold-path initialization cost.
 */
template <typename Lattice>
class LinkDetector {
public:
    /**
     * @param flag_field   Node classification.
     * @param indicator    Geometry indicator for is_inside() queries.
     * @param Nx, Ny, Nz   Grid dimensions.
     * @param domain_min   Physical origin.
     * @param dx           Grid spacing.
     */
    LinkDetector(const domain::FlagField& flag_field,
                 const IGeometryIndicator& indicator,
                 core::Index Nx, core::Index Ny, core::Index Nz,
                 const core::Vector<core::real_t, 3>& domain_min,
                 const core::Vector<core::real_t, 3>& dx)
        : ff_(flag_field), indicator_(indicator),
          Nx_(Nx), Ny_(Ny), Nz_(Nz), dmin_(domain_min), dx_(dx)
    {}

    /**
     * @brief Detect all cut-links.
     *
     * Iterates over all SOLID_CURVED nodes and finds directions where
     * the neighbor is FLUID.  For each cut-link, performs binary search
     * to find q and normal.
     */
    std::vector<CutLink> detect();

    /**
     * @brief Organize cut-links by wall node for fast access.
     *
     * Returns: map from wall index → vector of CutLink.
     */
    static std::unordered_map<core::Index, std::vector<CutLink>>
    by_wall(const std::vector<CutLink>& links) {
        std::unordered_map<core::Index, std::vector<CutLink>> result;
        for (const auto& l : links)
            result[l.wall_idx].push_back(l);
        return result;
    }

private:
    void compute_q(CutLink& link);

    core::real_t inside(core::real_t x, core::real_t y, core::real_t z) const;

    void index_to_phys(core::Index idx, core::Vector<core::real_t, 3>& p) const;

    const domain::FlagField& ff_;
    const IGeometryIndicator& indicator_;
    core::Index Nx_, Ny_, Nz_;
    core::Vector<core::real_t, 3> dmin_, dx_;
};

extern template class LinkDetector<core::lattice::D2Q9>;
extern template class LinkDetector<core::lattice::D3Q19>;
extern template class LinkDetector<core::lattice::D3Q27>;

} // namespace opencal::preprocessing
