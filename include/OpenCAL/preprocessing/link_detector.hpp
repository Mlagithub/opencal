#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/core/geometry_data/surface_data.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/indexing.hpp>
#include <OpenCAL/preprocessing/indicators.hpp>
#include <vector>
#include <unordered_map>
#include <cmath>

namespace opencal::lbm::preprocessing {

/**
 * @brief Per-link data for interpolated boundary conditions.
 */
struct CutLink {
    core::Index wall_idx;        // solid node index
    core::Index fluid_idx;       // adjacent fluid node index
    int direction;               // direction from wall TO fluid
    float q;                     // fractional distance (0 < q <= 1)
    core::Vector<float, 3> normal; // wall normal (pointing into fluid)
};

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
                 const core::Vector<float, 3>& domain_min,
                 const core::Vector<float, 3>& dx)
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
    std::vector<CutLink> detect() {
        std::vector<CutLink> links;

        for (core::Index idx = 0; idx < ff_.num_nodes(); ++idx) {
            if (ff_.get_flag(idx) != core::NodeFlag::SOLID_CURVED) continue;

            for (int i = 0; i < Lattice::Q; ++i) {
                // Check neighbor in direction i (from solid TOWARD fluid)
                core::Index neighbor;
                bool in_bounds = false;
                if constexpr (Lattice::D == 2) {
                    core::Index x, y;
                    domain::index_to_coord(idx, Nx_, x, y);
                    int nx = static_cast<int>(x) + Lattice::cx[i];
                    int ny = static_cast<int>(y) + Lattice::cy[i];
                    if (nx >= 0 && nx < static_cast<int>(Nx_) &&
                        ny >= 0 && ny < static_cast<int>(Ny_)) {
                        neighbor = domain::coord_to_index(
                            static_cast<core::Index>(nx),
                            static_cast<core::Index>(ny), Nx_);
                        in_bounds = true;
                    }
                } else {
                    core::Index x, y, z;
                    domain::index_to_coord(idx, Nx_, Ny_, x, y, z);
                    int nx = static_cast<int>(x) + Lattice::cx[i];
                    int ny = static_cast<int>(y) + Lattice::cy[i];
                    int nz = static_cast<int>(z) + Lattice::cz[i];
                    if (nx >= 0 && nx < static_cast<int>(Nx_) &&
                        ny >= 0 && ny < static_cast<int>(Ny_) &&
                        nz >= 0 && nz < static_cast<int>(Nz_)) {
                        neighbor = domain::coord_to_index(
                            static_cast<core::Index>(nx),
                            static_cast<core::Index>(ny),
                            static_cast<core::Index>(nz), Nx_, Ny_);
                        in_bounds = true;
                    }
                }
                if (!in_bounds) continue;
                if (ff_.get_flag(neighbor) != core::NodeFlag::FLUID) continue;

                // Cut-link found: wall at idx, fluid at neighbor, direction i
                CutLink link;
                link.wall_idx  = idx;
                link.fluid_idx = neighbor;
                link.direction = i;

                // Binary search for q and normal along the link
                compute_q(link);
                links.push_back(link);
            }
        }

        return links;
    }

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
    void compute_q(CutLink& link) {
        // Physical positions of wall and fluid centers
        core::Vector<float, 3> p_wall, p_fluid;
        index_to_phys(link.wall_idx,  p_wall);
        index_to_phys(link.fluid_idx, p_fluid);

        // Direction vector (from wall to fluid)
        core::Vector<float, 3> dir{
            p_fluid[0] - p_wall[0],
            p_fluid[1] - p_wall[1],
            (Lattice::D >= 3) ? p_fluid[2] - p_wall[2] : 0.f
        };
        float link_len = std::sqrt(dir[0]*dir[0] + dir[1]*dir[1] + dir[2]*dir[2]);
        if (link_len < 1e-10f) { link.q = 0.5f; return; }
        dir[0] /= link_len; dir[1] /= link_len;
        if constexpr (Lattice::D >= 3) dir[2] /= link_len;

        // Binary search along the link for the wall surface
        float lo = 0.f, hi = link_len;
        for (int iter = 0; iter < 32; ++iter) {
            float mid = (lo + hi) * 0.5f;
            core::Vector<float, 3> pt{
                p_wall[0] + dir[0] * mid,
                p_wall[1] + dir[1] * mid,
                (Lattice::D >= 3) ? p_wall[2] + dir[2] * mid : p_wall[2]
            };
            if (indicator_.is_inside(pt)) lo = mid;
            else                         hi = mid;
        }

        float dist = (lo + hi) * 0.5f;
        link.q = dist / link_len;

        // Normal: gradient of is_inside at surface point
        core::Vector<float, 3> surf{
            p_wall[0] + dir[0] * dist,
            p_wall[1] + dir[1] * dist,
            (Lattice::D >= 3) ? p_wall[2] + dir[2] * dist : p_wall[2]
        };
        float eps = link_len * 0.001f;
        link.normal = {
            inside(surf[0]+eps, surf[1], surf[2]) - inside(surf[0]-eps, surf[1], surf[2]),
            inside(surf[0], surf[1]+eps, surf[2]) - inside(surf[0], surf[1]-eps, surf[2]),
            (Lattice::D >= 3)
                ? inside(surf[0], surf[1], surf[2]+eps) - inside(surf[0], surf[1], surf[2]-eps)
                : 0.f
        };
        float nlen = std::sqrt(link.normal[0]*link.normal[0] +
                               link.normal[1]*link.normal[1] +
                               link.normal[2]*link.normal[2]);
        if (nlen > 1e-10f) {
            link.normal[0] /= nlen; link.normal[1] /= nlen; link.normal[2] /= nlen;
        }
    }

    float inside(float x, float y, float z) const {
        return indicator_.is_inside({x, y, z}) ? 1.f : -1.f;
    }

    void index_to_phys(core::Index idx, core::Vector<float, 3>& p) const {
        if constexpr (Lattice::D == 2) {
            core::Index x, y;
            domain::index_to_coord(idx, Nx_, x, y);
            p = {dmin_[0] + static_cast<float>(x) * dx_[0],
                 dmin_[1] + static_cast<float>(y) * dx_[1], 0.f};
        } else {
            core::Index x, y, z;
            domain::index_to_coord(idx, Nx_, Ny_, x, y, z);
            p = {dmin_[0] + static_cast<float>(x) * dx_[0],
                 dmin_[1] + static_cast<float>(y) * dx_[1],
                 dmin_[2] + static_cast<float>(z) * dx_[2]};
        }
    }

    const domain::FlagField& ff_;
    const IGeometryIndicator& indicator_;
    core::Index Nx_, Ny_, Nz_;
    core::Vector<float, 3> dmin_, dx_;
};

} // namespace opencal::lbm::preprocessing
