#include "OpenCAL/core/geometry_data/node_flags.hpp"
#include <OpenCAL/preprocessing/link_detector.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>

#include <array>
#include <stdexcept>

namespace opencal::preprocessing {

template <typename Lattice>
std::vector<CutLink> LinkDetector<Lattice>::detect() {
    std::vector<CutLink> links;

    for (core::Index idx = 0; idx < ff_.num_nodes(); ++idx) {
        if (ff_.get_flag(idx) != core::NodeFlag::SOLID_CURVED) continue;

        for (int i = 0; i < Lattice::Q; ++i) {
            // Check neighbor in direction i (from solid TOWARD fluid)
            core::Index neighbor = 0; // dummy init
            bool in_bounds = false;
            if constexpr (Lattice::D == 2) {
                core::Index x, y;
                domain::BlockDomain::index_to_coord_static(idx, Nx_, x, y);
                int nx = static_cast<int>(x) + Lattice::c[i][0];
                int ny = static_cast<int>(y) + Lattice::c[i][1];
                if (nx >= 0 && nx < static_cast<int>(Nx_) &&
                    ny >= 0 && ny < static_cast<int>(Ny_)) {
                    neighbor = domain::BlockDomain::coord_to_index_static(
                        static_cast<core::Index>(nx),
                        static_cast<core::Index>(ny), Nx_);
                    in_bounds = true;
                }
            } else {
                core::Index x, y, z;
                domain::BlockDomain::index_to_coord_static(idx, Nx_, Ny_, x, y, z);
                int nx = static_cast<int>(x) + Lattice::c[i][0];
                int ny = static_cast<int>(y) + Lattice::c[i][1];
                int nz = static_cast<int>(z) + Lattice::c[i][2];
                if (nx >= 0 && nx < static_cast<int>(Nx_) &&
                    ny >= 0 && ny < static_cast<int>(Ny_) &&
                    nz >= 0 && nz < static_cast<int>(Nz_)) {
                    neighbor = domain::BlockDomain::coord_to_index_static(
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

template <typename Lattice>
std::vector<CutLink> LinkDetector<Lattice>::detect_half_way(
    core::span<const std::uint8_t> solid,
    core::Index nx, core::Index ny, core::Index nz,
    const std::array<bool, 3>& periodic, std::int16_t zone_id)
{
    constexpr int D = Lattice::D;
    constexpr int Q = Lattice::Q;
    const std::array<core::Index, 3> extent{nx, ny, nz};
    const core::Index total = nx * ny * nz;

    if (solid.size() != total)
        throw std::invalid_argument(
            "LinkDetector::detect_half_way: solid mask must have nx*ny*nz entries");

    auto coords = [&](core::Index idx) {
        std::array<int, 3> p{0, 0, 0};
        core::Index rem = idx;
        for (int d = 0; d < D; ++d) {
            p[d] = static_cast<int>(rem % extent[d]);
            rem /= extent[d];
        }
        return p;
    };

    auto index_of = [&](const std::array<int, 3>& p) {
        core::Index idx = 0;
        core::Index stride = 1;
        for (int d = 0; d < D; ++d) {
            idx += static_cast<core::Index>(p[d]) * stride;
            stride *= extent[d];
        }
        return idx;
    };

    auto owned = [&](const std::array<int, 3>& p) {
        for (int d = 0; d < D; ++d)
            if (!periodic[d] &&
                (p[d] == 0 || p[d] == static_cast<int>(extent[d]) - 1))
                return false;
        return true;
    };

    std::vector<CutLink> links;
    for (core::Index idx = 0; idx < total; ++idx) {
        if (!solid[idx])
            continue;

        const std::array<int, 3> from = coords(idx);
        for (int i = 0; i < Q; ++i) {
            bool rest = true;
            for (int d = 0; d < D; ++d)
                rest = rest && (Lattice::c_at(i, d) == 0);
            if (rest)
                continue;

            std::array<int, 3> to = from;
            bool outside = false;
            for (int d = 0; d < D; ++d) {
                to[d] += Lattice::c_at(i, d);
                if (to[d] < 0) {
                    if (!periodic[d]) { outside = true; break; }
                    to[d] += static_cast<int>(extent[d]);
                } else if (to[d] >= static_cast<int>(extent[d])) {
                    if (!periodic[d]) { outside = true; break; }
                    to[d] -= static_cast<int>(extent[d]);
                }
            }
            if (outside)
                continue;

            const core::Index fluid = index_of(to);
            if (solid[fluid])
                continue;
            if (!owned(to))
                continue;

            CutLink link;
            link.wall_idx = idx;
            link.fluid_idx = fluid;
            link.direction = i;
            link.q = core::real_t(0.5);
            link.zone_id = zone_id;
            links.push_back(link);
        }
    }
    return links;
}

template <typename Lattice>
void LinkDetector<Lattice>::compute_q(CutLink& link) {
    // Physical positions of wall and fluid centers
    core::Vector<core::real_t, 3> p_wall, p_fluid;
    index_to_phys(link.wall_idx,  p_wall);
    index_to_phys(link.fluid_idx, p_fluid);

    // Direction vector (from wall to fluid)
    core::Vector<core::real_t, 3> dir{
        p_fluid[0] - p_wall[0],
        p_fluid[1] - p_wall[1],
        (Lattice::D >= 3) ? p_fluid[2] - p_wall[2] : 0.f
    };
    core::real_t link_len = std::sqrt(dir[0]*dir[0] + dir[1]*dir[1] + dir[2]*dir[2]);
    if (link_len < 1e-10f) { link.q = 0.5f; return; }
    dir[0] /= link_len; dir[1] /= link_len;
    if constexpr (Lattice::D >= 3) dir[2] /= link_len;

    // Binary search along the link for the wall surface
    core::real_t lo = 0.f, hi = link_len;
    for (int iter = 0; iter < 32; ++iter) {
        core::real_t mid = (lo + hi) * 0.5f;
        core::Vector<core::real_t, 3> pt{
            p_wall[0] + dir[0] * mid,
            p_wall[1] + dir[1] * mid,
            (Lattice::D >= 3) ? p_wall[2] + dir[2] * mid : p_wall[2]
        };
        if (indicator_.is_inside(pt)) lo = mid;
        else                         hi = mid;
    }

    core::real_t dist = (lo + hi) * 0.5f;
    link.q = dist / link_len;

    // Normal: gradient of is_inside at surface point
    core::Vector<core::real_t, 3> surf{
        p_wall[0] + dir[0] * dist,
        p_wall[1] + dir[1] * dist,
        (Lattice::D >= 3) ? p_wall[2] + dir[2] * dist : p_wall[2]
    };
    core::real_t eps = link_len * 0.001f;
    link.normal = {
        inside(surf[0]+eps, surf[1], surf[2]) - inside(surf[0]-eps, surf[1], surf[2]),
        inside(surf[0], surf[1]+eps, surf[2]) - inside(surf[0], surf[1]-eps, surf[2]),
        (Lattice::D >= 3)
            ? inside(surf[0], surf[1], surf[2]+eps) - inside(surf[0], surf[1], surf[2]-eps)
            : 0.f
    };
    core::real_t nlen = std::sqrt(link.normal[0]*link.normal[0] +
                           link.normal[1]*link.normal[1] +
                           link.normal[2]*link.normal[2]);
    if (nlen > 1e-10f) {
        link.normal[0] /= nlen; link.normal[1] /= nlen; link.normal[2] /= nlen;
    }
}

template <typename Lattice>
core::real_t LinkDetector<Lattice>::inside(core::real_t x, core::real_t y, core::real_t z) const {
    return indicator_.is_inside({x, y, z}) ? 1.f : -1.f;
}

template <typename Lattice>
void LinkDetector<Lattice>::index_to_phys(core::Index idx, core::Vector<core::real_t, 3>& p) const {
    if constexpr (Lattice::D == 2) {
        core::Index x, y;
        domain::BlockDomain::index_to_coord_static(idx, Nx_, x, y);
        p = {dmin_[0] + static_cast<core::real_t>(x) * dx_[0],
             dmin_[1] + static_cast<core::real_t>(y) * dx_[1], 0.f};
    } else {
        core::Index x, y, z;
        domain::BlockDomain::index_to_coord_static(idx, Nx_, Ny_, x, y, z);
        p = {dmin_[0] + static_cast<core::real_t>(x) * dx_[0],
             dmin_[1] + static_cast<core::real_t>(y) * dx_[1],
             dmin_[2] + static_cast<core::real_t>(z) * dx_[2]};
    }
}

// Explicit instantiations
template class LinkDetector<core::lattice::D2Q9>;
template class LinkDetector<core::lattice::D3Q19>;
template class LinkDetector<core::lattice::D3Q27>;

} // namespace opencal::preprocessing
