#pragma once
// ============================================================================
//  cut_link_wall.hpp — cut-link bounce-back wall correction and wall force
// ============================================================================
//
//  The kernel owns the node-local maths.  This header owns the sparse wall
//  pass: apply_cut_link_wall walks every cut link once, rebuilds the bounced
//  value on the link from the post-collision state the kernel caches, and adds
//  its moment contribution to the provisional target.
//
//  Moments are linear in the distributions, so a wall contribution is added
//  directly to (rho, rho*u, Pi) and no distribution is stored.  The half-way
//  staircase condition is the q = 1/2 case of the same correction, so both
//  wall models share one path.  The momentum exchange on the same links is the
//  wall force used for drag and lift, split into a pressure part (equilibrium)
//  and a viscous part (relaxed stress plus wall motion).
//
//  WallForceSink is a plain accumulator.  The kernel keeps no force state, so
//  the totals can live on a block, a simulation, or anywhere else the caller
//  prefers, and resetting or reading them never touches the kernel.

#include <OpenCAL/core/geometry_data/surface_data.hpp>
#include <OpenCAL/core/types.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace opencal::boundaries::moment
{

    /// Wall force accumulated by one pass over the cut links.  `total` and
    /// every zone entry carry the same four quantities: force, the pressure
    /// and viscous parts of that force, and the moment about the lattice
    /// origin.  A zone with no contribution reports zero.
    template <int D>
    struct WallForceSink
    {
        struct Contribution
        {
            std::array<core::real_t, D> force{};
            std::array<core::real_t, D> pressure{};
            std::array<core::real_t, D> viscous{};
            std::array<core::real_t, 3> moment{};
        };

        Contribution total{};
        std::vector<Contribution> zones;

        void reset()
        {
            total.force.fill(core::real_t(0));
            total.pressure.fill(core::real_t(0));
            total.viscous.fill(core::real_t(0));
            total.moment.fill(core::real_t(0));
            for (auto &zone : zones)
            {
                zone.force.fill(core::real_t(0));
                zone.pressure.fill(core::real_t(0));
                zone.viscous.fill(core::real_t(0));
                zone.moment.fill(core::real_t(0));
            }
        }

        std::size_t num_zones() const { return zones.size(); }

        /// 一条记录的扁平分量数：force[D]、pressure[D]、viscous[D]、moment[3]。
        /// 设备侧归约按这个布局写回，两边的顺序由这里唯一定义。
        static constexpr std::size_t record_size()
        {
            return static_cast<std::size_t>(3 * D + 3);
        }

        /// 用一组扁平记录整体替换累加器：记录 0 是总计，记录 1 + z 是 zone z。
        /// 设备路径每步调用一次，宿主路径不经过这里。
        void assign_flat(const core::real_t *records, std::size_t n_entries)
        {
            reset();
            if (records == nullptr || n_entries == 0)
                return;
            total = decode(records);
            const std::size_t n_zones = n_entries - 1;
            if (zones.size() < n_zones)
                zones.resize(n_zones);
            for (std::size_t z = 0; z < n_zones; ++z)
                zones[z] = decode(records + (z + 1) * record_size());
        }

        std::array<core::real_t, D> zone_force(int zone) const
        {
            if (zone < 0 || static_cast<std::size_t>(zone) >= zones.size())
                return {};
            return zones[static_cast<std::size_t>(zone)].force;
        }
        std::array<core::real_t, D> zone_pressure_force(int zone) const
        {
            if (zone < 0 || static_cast<std::size_t>(zone) >= zones.size())
                return {};
            return zones[static_cast<std::size_t>(zone)].pressure;
        }
        std::array<core::real_t, D> zone_viscous_force(int zone) const
        {
            if (zone < 0 || static_cast<std::size_t>(zone) >= zones.size())
                return {};
            return zones[static_cast<std::size_t>(zone)].viscous;
        }
        std::array<core::real_t, 3> zone_moment(int zone) const
        {
            if (zone < 0 || static_cast<std::size_t>(zone) >= zones.size())
                return {};
            return zones[static_cast<std::size_t>(zone)].moment;
        }

        /// Add one link contribution to the totals, and to the zone table when
        /// the link carries a non-negative label.
        void add(int zone, const std::array<core::real_t, D> &force,
                 const std::array<core::real_t, D> &pressure,
                 const std::array<core::real_t, D> &viscous,
                 const std::array<core::real_t, 3> &moment)
        {
            add_into(total, force, pressure, viscous, moment);
            if (zone >= 0)
            {
                const std::size_t z = static_cast<std::size_t>(zone);
                if (z >= zones.size())
                    zones.resize(z + 1);
                add_into(zones[z], force, pressure, viscous, moment);
            }
        }

    private:
        static Contribution decode(const core::real_t *r)
        {
            Contribution c;
            for (int d = 0; d < D; ++d)
            {
                c.force[d] = r[d];
                c.pressure[d] = r[D + d];
                c.viscous[d] = r[2 * D + d];
            }
            for (int k = 0; k < 3; ++k)
                c.moment[k] = r[3 * D + k];
            return c;
        }

        static void add_into(Contribution &dst,
                             const std::array<core::real_t, D> &force,
                             const std::array<core::real_t, D> &pressure,
                             const std::array<core::real_t, D> &viscous,
                             const std::array<core::real_t, 3> &moment)
        {
            for (int d = 0; d < D; ++d)
            {
                dst.force[d] += force[d];
                dst.pressure[d] += pressure[d];
                dst.viscous[d] += viscous[d];
            }
            for (int k = 0; k < 3; ++k)
                dst.moment[k] += moment[k];
        }
    };

    namespace detail
    {

        template <class Kernel>
        int axis_size(const typename Kernel::Grid &grid, int d)
        {
            return d == 0 ? grid.nx : (d == 1 ? grid.ny : grid.nz);
        }

        template <class Kernel>
        core::Index grid_index(const typename Kernel::Grid &grid,
                               const int pos[Kernel::dim])
        {
            core::Index idx = 0;
            core::Index stride = 1;
            for (int d = 0; d < Kernel::dim; ++d)
            {
                idx += static_cast<core::Index>(pos[d]) * stride;
                stride *= static_cast<core::Index>(axis_size<Kernel>(grid, d));
            }
            return idx;
        }

        /// Lattice coordinates of a node, used to place the wall force for the
        /// moment sum.
        template <class Kernel>
        std::array<core::real_t, 3> node_position(
            const typename Kernel::Grid &grid, core::Index idx)
        {
            std::array<core::real_t, 3> p{0, 0, 0};
            core::Index rem = idx;
            for (int d = 0; d < Kernel::dim; ++d)
            {
                const int extent = axis_size<Kernel>(grid, d);
                p[d] = static_cast<core::real_t>(
                    rem % static_cast<core::Index>(extent));
                rem /= static_cast<core::Index>(extent);
            }
            return p;
        }

        /// Neighbour reached by stepping along direction i, wrapping periodic
        /// axes.  Returns false when a non-periodic axis would be left, which
        /// marks the node as outside this kernel's data.
        template <class Kernel>
        bool step(const Kernel &kernel, core::Index idx, int i, int sign,
                  core::Index &out)
        {
            const auto &grid = kernel.grid();
            using lattice = typename Kernel::lattice_t;

            int pos[Kernel::dim]{};
            core::Index rem = idx;
            for (int d = 0; d < Kernel::dim; ++d)
            {
                const int extent = axis_size<Kernel>(grid, d);
                pos[d] = static_cast<int>(rem % static_cast<core::Index>(extent));
                rem /= static_cast<core::Index>(extent);
            }

            for (int d = 0; d < Kernel::dim; ++d)
            {
                const int extent = axis_size<Kernel>(grid, d);
                int q = pos[d] + sign * lattice::c_at(i, d);
                if (q < 0)
                {
                    if (!grid.periodic[d])
                        return false;
                    q += extent;
                }
                else if (q >= extent)
                {
                    if (!grid.periodic[d])
                        return false;
                    q -= extent;
                }
                pos[d] = q;
            }

            out = grid_index<Kernel>(grid, pos);
            return true;
        }

        /// Add f * {1, c, c c} to the provisional moments of a target node.
        /// The state is rebuilt from the stored Pi, so the correction stays in
        /// moment space.
        template <class Kernel>
        void add_moment_delta(typename Kernel::view_t &nxt, core::Index idx,
                              core::real_t f,
                              const std::array<core::real_t, Kernel::dim> &c)
        {
            using layout = typename Kernel::layout;
            using lattice = typename Kernel::lattice_t;
            const core::real_t cs2 = lattice::cs_sq;
            const core::real_t rho0 = nxt.rho(idx);

            std::array<core::real_t, Kernel::dim> u0{};
            for (int d = 0; d < Kernel::dim; ++d)
                u0[d] = nxt.u(idx, d);

            std::array<std::array<core::real_t, Kernel::dim>, Kernel::dim> m0{};
            for (int a = 0; a < Kernel::dim; ++a)
                for (int b = 0; b < Kernel::dim; ++b)
                    m0[a][b] = nxt.pi(idx, layout::pi_index(a, b)) +
                               rho0 * (cs2 * (a == b ? core::real_t(1)
                                                     : core::real_t(0)) +
                                       u0[a] * u0[b]);

            const core::real_t rho1 = rho0 + f;
            std::array<core::real_t, Kernel::dim> u1{};
            for (int d = 0; d < Kernel::dim; ++d)
                u1[d] = (rho0 * u0[d] + f * c[d]) / rho1;

            nxt.set_rho(idx, rho1);
            for (int d = 0; d < Kernel::dim; ++d)
                nxt.set_u(idx, d, u1[d]);
            for (int a = 0; a < Kernel::dim; ++a)
                for (int b = a; b < Kernel::dim; ++b)
                    nxt.set_pi(
                        idx, a, b,
                        m0[a][b] + f * c[a] * c[b] -
                            rho1 * (cs2 * (a == b ? core::real_t(1)
                                                  : core::real_t(0)) +
                                    u1[a] * u1[b]));
        }

    } // namespace detail

    /// Rebuild the wall value on every cut link and add its moment
    /// contribution to the provisional target state.  The same walk reports
    /// the momentum exchange into `sink`.
    template <class Kernel>
    void apply_cut_link_wall(
        const Kernel &kernel, const typename Kernel::view_t &cur,
        typename Kernel::view_t &nxt, core::span<const core::SurfaceData> links,
        core::span<const std::uint8_t> solid,
        core::span<const std::array<core::real_t, Kernel::dim>>
            zone_wall_velocity,
        WallForceSink<Kernel::dim> &sink)
    {
        using lattice = typename Kernel::lattice_t;
        constexpr int dim = Kernel::dim;

        // A zone label present on any link stays addressable even when every
        // link carrying it is skipped this step.
        std::size_t zone_count = sink.zones.size();
        for (const core::SurfaceData &link : links)
            if (link.zone_id >= 0)
                zone_count = std::max(zone_count,
                                      static_cast<std::size_t>(link.zone_id) + 1);
        if (sink.zones.size() < zone_count)
            sink.zones.resize(zone_count);

        for (const core::SurfaceData &link : links)
        {
            const core::Index target = link.fluid_idx;
            if (solid[target] || !kernel.owns_node(target))
                continue;

            const int i = link.direction;
            const int op = lattice::opp_at(i);
            const core::real_t q =
                std::clamp(link.q, core::real_t(1e-6), core::real_t(1));

            core::real_t feq_opp = core::real_t(0);
            core::real_t neq_opp = core::real_t(0);
            kernel.post_parts(cur, target, op, feq_opp, neq_opp);
            const core::real_t f_opp = kernel.reconstruct_post(cur, target, op);
            core::real_t bounced = core::real_t(0);
            core::real_t bounced_eq = core::real_t(0);

            if (q < core::real_t(0.5))
            {
                // The wall sits closer to the target than to the node beyond
                // it, so the bounce uses a linear blend with the value read one
                // more step along the link, away from the wall.
                core::Index ff = 0;
                core::real_t f_opp_ff = f_opp;
                core::real_t feq_opp_ff = feq_opp;
                core::real_t neq_opp_ff = neq_opp;
                if (detail::step(kernel, target, i, +1, ff) && !solid[ff])
                {
                    kernel.post_parts(cur, ff, op, feq_opp_ff, neq_opp_ff);
                    f_opp_ff = kernel.reconstruct_post(cur, ff, op);
                }

                bounced = core::real_t(2) * q * f_opp +
                          (core::real_t(1) - core::real_t(2) * q) * f_opp_ff;
                bounced_eq = core::real_t(2) * q * feq_opp +
                             (core::real_t(1) - core::real_t(2) * q) * feq_opp_ff;
            }
            else
            {
                core::real_t feq_i = core::real_t(0);
                core::real_t neq_i = core::real_t(0);
                kernel.post_parts(cur, target, i, feq_i, neq_i);
                const core::real_t f_i = kernel.reconstruct_post(cur, target, i);
                const core::real_t inv_2q = core::real_t(1) / (core::real_t(2) * q);
                bounced = inv_2q * f_opp +
                          (core::real_t(2) * q - core::real_t(1)) * inv_2q * f_i;
                bounced_eq = inv_2q * feq_opp +
                             (core::real_t(2) * q - core::real_t(1)) * inv_2q * feq_i;
            }

            // A moving wall adds an extra momentum flux to the reflected
            // value.  The link direction points from the wall into the fluid,
            // so the incident direction is its opposite.
            if (link.zone_id >= 0 &&
                static_cast<std::size_t>(link.zone_id) <
                    zone_wall_velocity.size())
            {
                const auto &u_wall =
                    zone_wall_velocity[static_cast<std::size_t>(link.zone_id)];
                core::real_t cu = core::real_t(0);
                core::real_t u2 = core::real_t(0);
                for (int d = 0; d < dim; ++d)
                {
                    cu += static_cast<core::real_t>(lattice::c_at(op, d)) *
                          u_wall[d];
                    u2 += u_wall[d] * u_wall[d];
                }
                if (u2 > core::real_t(0))
                    bounced -= core::real_t(2) * lattice::w_at(op) *
                               cur.rho(target) * cu / lattice::cs_sq;
            }

            std::array<core::real_t, dim> c{};
            for (int d = 0; d < dim; ++d)
                c[d] = static_cast<core::real_t>(lattice::c_at(i, d));

            detail::add_moment_delta<Kernel>(nxt, target, bounced, c);

            // Momentum exchange is the incident plus the reflected flux.  At
            // q = 1/2 the two are equal, recovering the staircase 2 f result;
            // away from the midpoint they differ.  The equilibrium part is
            // reported as pressure and the rest, which carries the relaxed
            // stress and any wall motion, as viscous.
            const core::real_t flux = bounced + f_opp;
            const core::real_t flux_p = bounced_eq + feq_opp;
            const core::real_t flux_v = flux - flux_p;
            const int zone = link.zone_id;

            std::array<core::real_t, dim> force{};
            std::array<core::real_t, dim> pressure{};
            std::array<core::real_t, dim> viscous{};
            for (int d = 0; d < dim; ++d)
            {
                const core::real_t cn =
                    static_cast<core::real_t>(lattice::c_at(op, d));
                force[d] = flux * cn;
                pressure[d] = flux_p * cn;
                viscous[d] = flux_v * cn;
            }

            // Moment about the lattice origin; the caller shifts it to a
            // chosen centre when it forms the coefficients.  The wall lies q
            // steps from the fluid node along the link.
            std::array<core::real_t, 3> r =
                detail::node_position<Kernel>(kernel.grid(), target);
            for (int d = 0; d < dim; ++d)
                r[d] -= q * static_cast<core::real_t>(lattice::c_at(i, d));
            const core::real_t fx = force[0];
            const core::real_t fy = force[1];
            const core::real_t fz = dim == 3 ? force[2] : core::real_t(0);
            const std::array<core::real_t, 3> moment{
                r[1] * fz - r[2] * fy,
                r[2] * fx - r[0] * fz,
                r[0] * fy - r[1] * fx};

            sink.add(zone, force, pressure, viscous, moment);
        }
    }

} // namespace opencal::boundaries::moment
