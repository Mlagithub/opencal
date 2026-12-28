#include <OpenCAL/preprocessing/link_detector.hpp>

#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>

#include <array>
#include <stdexcept>

#include "OpenCAL/core/geometry_data/node_flags.hpp"

namespace opencal::preprocessing
{

    template <typename Lattice> std::vector<CutLink> LinkDetector<Lattice>::detect()
    {
        return detect({false, false, false});
    }

    template <typename Lattice>
    std::vector<CutLink> LinkDetector<Lattice>::detect(const std::array<bool, 3> &periodic)
    {
        std::vector<CutLink> links;
        const std::array<core::Index, 3> extent{Nx_, Ny_, Nz_};

        for (core::Index idx = 0; idx < ff_.num_nodes(); ++idx)
        {
            if (ff_.get_flag(idx) != NodeFlag::SOLID_CURVED)
                continue;

            for (int i = 0; i < Lattice::Q; ++i)
            {
                // Neighbour in direction i (from solid TOWARD fluid), wrapping
                // periodic axes and rejecting non-periodic faces.
                std::array<int, 3> p{0, 0, 0};
                core::Index rem = idx;
                for (int d = 0; d < Lattice::D; ++d)
                {
                    p[d] = static_cast<int>(rem % extent[d]);
                    rem /= extent[d];
                }

                bool usable = true;
                for (int d = 0; d < Lattice::D; ++d)
                {
                    p[d] += Lattice::c_at(i, d);
                    const int e = static_cast<int>(extent[d]);
                    if (p[d] < 0 || p[d] >= e)
                    {
                        if (!periodic[d])
                        {
                            usable = false;
                            break;
                        }
                        p[d] = (p[d] + e) % e;
                    }
                    // A fluid node on a non-periodic face is written by that face's
                    // boundary condition, not by the wall correction.
                    if (!periodic[d] && (p[d] == 0 || p[d] == e - 1))
                    {
                        usable = false;
                        break;
                    }
                }
                if (!usable)
                    continue;

                core::Index neighbor = 0;
                core::Index stride = 1;
                for (int d = 0; d < Lattice::D; ++d)
                {
                    neighbor += static_cast<core::Index>(p[d]) * stride;
                    stride *= extent[d];
                }
                if (ff_.get_flag(neighbor) != NodeFlag::FLUID)
                    continue;

                // Cut-link found: wall at idx, fluid at neighbor, direction i
                CutLink link;
                link.wall_idx = idx;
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
        core::span<const std::uint8_t> solid, core::Index nx, core::Index ny, core::Index nz,
        const std::array<bool, 3> &periodic, std::int16_t zone_id)
    {
        constexpr int D = Lattice::D;
        constexpr int Q = Lattice::Q;
        const std::array<core::Index, 3> extent{nx, ny, nz};
        const core::Index total = nx * ny * nz;

        if (solid.size() != total)
            throw std::invalid_argument(
                "LinkDetector::detect_half_way: solid mask must have nx*ny*nz entries");

        auto coords = [&](core::Index idx)
        {
            std::array<int, 3> p{0, 0, 0};
            core::Index rem = idx;
            for (int d = 0; d < D; ++d)
            {
                p[d] = static_cast<int>(rem % extent[d]);
                rem /= extent[d];
            }
            return p;
        };

        auto index_of = [&](const std::array<int, 3> &p)
        {
            core::Index idx = 0;
            core::Index stride = 1;
            for (int d = 0; d < D; ++d)
            {
                idx += static_cast<core::Index>(p[d]) * stride;
                stride *= extent[d];
            }
            return idx;
        };

        auto owned = [&](const std::array<int, 3> &p)
        {
            for (int d = 0; d < D; ++d)
                if (!periodic[d] && (p[d] == 0 || p[d] == static_cast<int>(extent[d]) - 1))
                    return false;
            return true;
        };

        std::vector<CutLink> links;
        for (core::Index idx = 0; idx < total; ++idx)
        {
            if (!solid[idx])
                continue;

            const std::array<int, 3> from = coords(idx);
            for (int i = 0; i < Q; ++i)
            {
                bool rest = true;
                for (int d = 0; d < D; ++d)
                    rest = rest && (Lattice::c_at(i, d) == 0);
                if (rest)
                    continue;

                std::array<int, 3> to = from;
                bool outside = false;
                for (int d = 0; d < D; ++d)
                {
                    to[d] += Lattice::c_at(i, d);
                    if (to[d] < 0)
                    {
                        if (!periodic[d])
                        {
                            outside = true;
                            break;
                        }
                        to[d] += static_cast<int>(extent[d]);
                    }
                    else if (to[d] >= static_cast<int>(extent[d]))
                    {
                        if (!periodic[d])
                        {
                            outside = true;
                            break;
                        }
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

    template <typename Lattice> void LinkDetector<Lattice>::compute_q(CutLink &link)
    {
        const core::LatticeIndex wall_cell = core::lattice_coords_from_flat(
            link.wall_idx, static_cast<int>(Nx_), static_cast<int>(Ny_));
        const core::LatticeIndex fluid_cell = core::lattice_coords_from_flat(
            link.fluid_idx, static_cast<int>(Nx_), static_cast<int>(Ny_));
        compute_surface_parameters(link, indicator_, dmin_, spacing_, wall_cell, fluid_cell);
    }

    template <typename Lattice>
    void LinkDetector<Lattice>::compute_surface_parameters(
        CutLink &link, const IGeometryIndicator &indicator,
        const core::Vector<core::real_t, 3> &domain_min,
        const core::Vector<core::real_t, 3> &spacing, const core::LatticeIndex &wall_cell,
        const core::LatticeIndex &fluid_cell)
    {
        auto position_of = [&](const core::LatticeIndex &cell)
        {
            if constexpr (Lattice::D == 2)
            {
                return core::Vector<core::real_t, 3>{
                    domain_min[0] + static_cast<core::real_t>(cell.x) * spacing[0],
                    domain_min[1] + static_cast<core::real_t>(cell.y) * spacing[1], 0.f};
            }
            else
            {
                return core::Vector<core::real_t, 3>{
                    domain_min[0] + static_cast<core::real_t>(cell.x) * spacing[0],
                    domain_min[1] + static_cast<core::real_t>(cell.y) * spacing[1],
                    domain_min[2] + static_cast<core::real_t>(cell.z) * spacing[2]};
            }
        };
        auto inside_at = [&](core::real_t x, core::real_t y, core::real_t z) -> core::real_t
        { return indicator.is_inside({x, y, z}) ? 1.f : -1.f; };

        // Physical positions of wall and fluid centers
        const core::Vector<core::real_t, 3> p_wall = position_of(wall_cell);
        const core::Vector<core::real_t, 3> p_fluid = position_of(fluid_cell);

        // Direction vector (from wall to fluid)
        core::Vector<core::real_t, 3> dir{p_fluid[0] - p_wall[0], p_fluid[1] - p_wall[1],
                                          (Lattice::D >= 3) ? p_fluid[2] - p_wall[2] : 0.f};
        core::real_t link_len = std::sqrt(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]);
        if (link_len < 1e-10f)
        {
            link.q = 0.5f;
            return;
        }
        dir[0] /= link_len;
        dir[1] /= link_len;
        if constexpr (Lattice::D >= 3)
            dir[2] /= link_len;

        // Binary search along the link for the wall surface
        core::real_t lower = 0.f, upper = link_len;
        for (int iter = 0; iter < 32; ++iter)
        {
            core::real_t mid = (lower + upper) * 0.5f;
            core::Vector<core::real_t, 3> pt{p_wall[0] + dir[0] * mid, p_wall[1] + dir[1] * mid,
                                             (Lattice::D >= 3) ? p_wall[2] + dir[2] * mid
                                                               : p_wall[2]};
            if (indicator.is_inside(pt))
                lower = mid;
            else
                upper = mid;
        }

        core::real_t dist = (lower + upper) * 0.5f; // wall centre → surface
        // q is measured from the FLUID node: q -> 1 means the surface sits on the
        // wall node, q -> 0 means it sits on the fluid node.  That is the quantity
        // the Bouzidi interpolation and the momentum-exchange moment arm expect.
        link.q = (link_len - dist) / link_len;

        // Normal: gradient of is_inside at surface point
        core::Vector<core::real_t, 3> surf{p_wall[0] + dir[0] * dist, p_wall[1] + dir[1] * dist,
                                           (Lattice::D >= 3) ? p_wall[2] + dir[2] * dist
                                                             : p_wall[2]};
        core::real_t eps = link_len * 0.001f;
        link.normal = {
            inside_at(surf[0] + eps, surf[1], surf[2]) - inside_at(surf[0] - eps, surf[1], surf[2]),
            inside_at(surf[0], surf[1] + eps, surf[2]) - inside_at(surf[0], surf[1] - eps, surf[2]),
            (Lattice::D >= 3) ? inside_at(surf[0], surf[1], surf[2] + eps) -
                                    inside_at(surf[0], surf[1], surf[2] - eps)
                              : 0.f};
        core::real_t nlen =
            std::sqrt(link.normal[0] * link.normal[0] + link.normal[1] * link.normal[1] +
                      link.normal[2] * link.normal[2]);
        if (nlen > 1e-10f)
        {
            link.normal[0] /= nlen;
            link.normal[1] /= nlen;
            link.normal[2] /= nlen;
        }
    }

    // Explicit instantiations
    template class LinkDetector<core::lattice::D2Q9>;
    template class LinkDetector<core::lattice::D3Q19>;
    template class LinkDetector<core::lattice::D3Q27>;

} // namespace opencal::preprocessing
