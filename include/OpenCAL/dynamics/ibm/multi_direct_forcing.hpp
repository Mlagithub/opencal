#pragma once
// ============================================================================
//  multi_direct_forcing.hpp — Representation-agnostic IBM / FSI coupling core
// ============================================================================
//
//  Implements Multi-Direct Forcing Immersed Boundary Method (Uhlmann 2005 /
//  Luo et al. 2007) directly over Eulerian macroscopic velocity and ForceField
//  arrays (SoA), making it equally usable by both PDF and Moment solvers on
//  CPU and GPU without modifying streaming topology.

#include <OpenCAL/core/types.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace opencal::dynamics::ibm
{
    /// Roma-Yang-Peskin 3-point regularized Dirac delta kernel (compact support |r| <= 1.5).
    OPENCAL_HOST_DEVICE inline core::real_t delta_roma3(core::real_t r) noexcept
    {
        const core::real_t a = std::abs(r);
        if (a <= core::real_t(0.5))
        {
            return (core::real_t(1) + std::sqrt(core::real_t(-3) * a * a + core::real_t(1))) /
                   core::real_t(3);
        }
        if (a <= core::real_t(1.5))
        {
            return (core::real_t(5) - core::real_t(3) * a -
                    std::sqrt(core::real_t(-3) * (core::real_t(1) - a) * (core::real_t(1) - a) +
                              core::real_t(1))) /
                   core::real_t(6);
        }
        return core::real_t(0);
    }

    struct LagrangianMarker
    {
        std::array<core::real_t, 3> position{};
        std::array<core::real_t, 3> reference_offset{}; ///< Offset from rigid-body center.
        std::array<core::real_t, 3> target_velocity{};
        std::array<core::real_t, 3> force{}; ///< Accumulated hydrodynamic force on fluid.
        core::real_t volume_weight = core::real_t(1);
        /// Globally unique marker identity used by ghost-marker exchange.
        /// `LagrangianMarkerCloud::add_marker` assigns one when left at zero.
        std::uint64_t id = 0;
    };

    struct Wrench
    {
        std::array<core::real_t, 3> force{};  ///< Force exerted BY fluid ON body (-sum F_L).
        std::array<core::real_t, 3> torque{}; ///< Torque about body center.
    };

    /// Collection of Lagrangian surface markers attached to a rigid/deformable body.
    class LagrangianMarkerCloud
    {
      public:
        void add_marker(const LagrangianMarker &marker)
        {
            LagrangianMarker stored = marker;
            if (stored.id == 0)
                stored.id = next_id_++;
            markers_.push_back(stored);
        }

        std::vector<LagrangianMarker> &markers() noexcept
        {
            return markers_;
        }
        const std::vector<LagrangianMarker> &markers() const noexcept
        {
            return markers_;
        }
        std::size_t size() const noexcept
        {
            return markers_.size();
        }

        /// Update marker positions and rigid-body surface velocities U = V + omega x r.
        void update_rigid_body(const std::array<core::real_t, 3> &center,
                               const std::array<core::real_t, 3> &linear_velocity,
                               const std::array<core::real_t, 3> &angular_velocity) noexcept
        {
            for (auto &m : markers_)
            {
                const auto &r = m.reference_offset;
                m.position[0] = center[0] + r[0];
                m.position[1] = center[1] + r[1];
                m.position[2] = center[2] + r[2];
                // omega x r
                const core::real_t wx = angular_velocity[1] * r[2] - angular_velocity[2] * r[1];
                const core::real_t wy = angular_velocity[2] * r[0] - angular_velocity[0] * r[2];
                const core::real_t wz = angular_velocity[0] * r[1] - angular_velocity[1] * r[0];
                m.target_velocity[0] = linear_velocity[0] + wx;
                m.target_velocity[1] = linear_velocity[1] + wy;
                m.target_velocity[2] = linear_velocity[2] + wz;
            }
        }

        void clear_forces() noexcept
        {
            for (auto &m : markers_)
                m.force = {core::real_t(0), core::real_t(0), core::real_t(0)};
        }

        /// Integrate hydrodynamic force and torque exerted BY the fluid ON the body
        /// (equal and opposite to the accumulated Lagrangian forcing on the fluid).
        Wrench integrate_fluid_wrench(const std::array<core::real_t, 3> &center) const noexcept
        {
            Wrench w;
            for (const auto &m : markers_)
            {
                const core::real_t fx = -m.force[0];
                const core::real_t fy = -m.force[1];
                const core::real_t fz = -m.force[2];
                w.force[0] += fx;
                w.force[1] += fy;
                w.force[2] += fz;

                const core::real_t rx = m.position[0] - center[0];
                const core::real_t ry = m.position[1] - center[1];
                const core::real_t rz = m.position[2] - center[2];
                w.torque[0] += ry * fz - rz * fy;
                w.torque[1] += rz * fx - rx * fz;
                w.torque[2] += rx * fy - ry * fx;
            }
            return w;
        }

      private:
        std::vector<LagrangianMarker> markers_;
        std::uint64_t next_id_ = 1;
    };

    /// Run `iterations` passes of Multi-Direct Forcing IBM on a structured
    /// block using SoA velocity (`ux, uy, uz`) and SoA force (`fx, fy, fz`).
    /// Updates both `force` (for LBM collision) and `u` (velocity correction
    /// by `0.5 * dt * df / rho` inside each sub-iteration).
    inline void apply_multi_direct_forcing(LagrangianMarkerCloud &cloud, int dimension,
                                           core::Index nx, core::Index ny, core::Index nz,
                                           const core::real_t *rho, core::real_t *ux,
                                           core::real_t *uy, core::real_t *uz, core::real_t *fx,
                                           core::real_t *fy, core::real_t *fz,
                                           core::real_t dt = core::real_t(1), int iterations = 3)
    {
        const core::Index eff_nz = (dimension >= 3 && nz > 0) ? nz : core::Index(1);
        const int z_lo_pad = dimension >= 3 ? -2 : 0;
        const int z_hi_pad = dimension >= 3 ? 2 : 0;
        const core::real_t inv_dt = dt > core::real_t(0) ? core::real_t(1) / dt : core::real_t(1);

        cloud.clear_forces();

        for (int iter = 0; iter < iterations; ++iter)
        {
            for (auto &marker : cloud.markers())
            {
                const int cx = static_cast<int>(std::floor(marker.position[0]));
                const int cy = static_cast<int>(std::floor(marker.position[1]));
                const int cz =
                    dimension >= 3 ? static_cast<int>(std::floor(marker.position[2])) : 0;

                // 1) Interpolate Eulerian velocity to marker position.
                core::real_t u_interp[3] = {core::real_t(0), core::real_t(0), core::real_t(0)};
                core::real_t rho_interp = core::real_t(0);
                for (int dz = z_lo_pad; dz <= z_hi_pad; ++dz)
                {
                    const int z = cz + dz;
                    if (z < 0 || z >= static_cast<int>(eff_nz))
                        continue;
                    const core::real_t wz =
                        dimension >= 3
                            ? delta_roma3(static_cast<core::real_t>(z) - marker.position[2])
                            : core::real_t(1);
                    if (wz == core::real_t(0))
                        continue;
                    for (int dy = -2; dy <= 2; ++dy)
                    {
                        const int y = cy + dy;
                        if (y < 0 || y >= static_cast<int>(ny))
                            continue;
                        const core::real_t wy =
                            delta_roma3(static_cast<core::real_t>(y) - marker.position[1]);
                        if (wy == core::real_t(0))
                            continue;
                        for (int dx = -2; dx <= 2; ++dx)
                        {
                            const int x = cx + dx;
                            if (x < 0 || x >= static_cast<int>(nx))
                                continue;
                            const core::real_t wx =
                                delta_roma3(static_cast<core::real_t>(x) - marker.position[0]);
                            const core::real_t w = wx * wy * wz;
                            if (w == core::real_t(0))
                                continue;
                            const core::Index node = static_cast<core::Index>(x) +
                                                     nx * (static_cast<core::Index>(y) +
                                                           ny * static_cast<core::Index>(z));
                            u_interp[0] += w * ux[node];
                            u_interp[1] += w * uy[node];
                            if (dimension >= 3 && uz != nullptr)
                                u_interp[2] += w * uz[node];
                            rho_interp += w * (rho != nullptr ? rho[node] : core::real_t(1));
                        }
                    }
                }

                // 2) Compute incremental Lagrangian force density.  A marker whose
                // support does not overlap this grid has zero interpolation
                // weight; it must not receive a default-density force (ghost
                // markers that only touch a neighbouring rank rely on this).
                if (rho_interp <= core::real_t(0))
                    continue;
                const core::real_t rho_eff = rho_interp;
                const core::real_t df_x = rho_eff * (marker.target_velocity[0] - u_interp[0]) *
                                          inv_dt * marker.volume_weight;
                const core::real_t df_y = rho_eff * (marker.target_velocity[1] - u_interp[1]) *
                                          inv_dt * marker.volume_weight;
                const core::real_t df_z =
                    dimension >= 3 ? (rho_eff * (marker.target_velocity[2] - u_interp[2]) * inv_dt *
                                      marker.volume_weight)
                                   : core::real_t(0);

                marker.force[0] += df_x;
                marker.force[1] += df_y;
                marker.force[2] += df_z;

                // 3) Spread corrective force back to Eulerian force & velocity.
                for (int dz = z_lo_pad; dz <= z_hi_pad; ++dz)
                {
                    const int z = cz + dz;
                    if (z < 0 || z >= static_cast<int>(eff_nz))
                        continue;
                    const core::real_t wz =
                        dimension >= 3
                            ? delta_roma3(static_cast<core::real_t>(z) - marker.position[2])
                            : core::real_t(1);
                    if (wz == core::real_t(0))
                        continue;
                    for (int dy = -2; dy <= 2; ++dy)
                    {
                        const int y = cy + dy;
                        if (y < 0 || y >= static_cast<int>(ny))
                            continue;
                        const core::real_t wy =
                            delta_roma3(static_cast<core::real_t>(y) - marker.position[1]);
                        if (wy == core::real_t(0))
                            continue;
                        for (int dx = -2; dx <= 2; ++dx)
                        {
                            const int x = cx + dx;
                            if (x < 0 || x >= static_cast<int>(nx))
                                continue;
                            const core::real_t wx =
                                delta_roma3(static_cast<core::real_t>(x) - marker.position[0]);
                            const core::real_t w = wx * wy * wz;
                            if (w == core::real_t(0))
                                continue;
                            const core::Index node = static_cast<core::Index>(x) +
                                                     nx * (static_cast<core::Index>(y) +
                                                           ny * static_cast<core::Index>(z));
                            const core::real_t inv_rho =
                                (rho != nullptr && rho[node] > core::real_t(0))
                                    ? (core::real_t(1) / rho[node])
                                    : core::real_t(1);
                            const core::real_t add_x = w * df_x;
                            const core::real_t add_y = w * df_y;
                            fx[node] += add_x;
                            fy[node] += add_y;
                            ux[node] += core::real_t(0.5) * dt * add_x * inv_rho;
                            uy[node] += core::real_t(0.5) * dt * add_y * inv_rho;
                            if (dimension >= 3 && fz != nullptr && uz != nullptr)
                            {
                                const core::real_t add_z = w * df_z;
                                fz[node] += add_z;
                                uz[node] += core::real_t(0.5) * dt * add_z * inv_rho;
                            }
                        }
                    }
                }
            }
        }
    }

} // namespace opencal::dynamics::ibm
