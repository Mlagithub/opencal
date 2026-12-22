#pragma once
// ============================================================================
//  force_accumulator.hpp — per-zone wall force data with coefficients
// ============================================================================
//
//  Cold-path aggregation type shared by the moment engine and force output.
//  It lives in domain/ because it is representation-neutral data: the moment
//  engine accumulates into it and the CSV writer reads it.
//  The kernel reports one force vector per zone plus a pressure/viscous split
//  and the raw moment about the lattice origin.  This class gathers those
//  contributions for one step, optionally sums them across MPI ranks, and
//  turns the result into drag, lift and pitching-moment coefficients.
//
//  A zone partitions the wall links, so adding a zone also advances the global
//  sums.  The reference quantities (density, speed and length) are the only
//  physical inputs; the moment centre is expressed in lattice units because
//  the kernel accumulates positions on the lattice.

#include <OpenCAL/core/types.hpp>

#include <array>
#include <cstddef>
#include <functional>
#include <utility>
#include <vector>

namespace opencal::domain
{

    template <int D>
    struct ForceReference
    {
        core::real_t rho{1};
        core::real_t u{1};
        core::real_t length{1};
        std::array<core::real_t, 3> center{0, 0, 0}; // moment centre, lattice units
    };

    struct ForceCoefficients
    {
        core::real_t cd{0};
        core::real_t cl{0};
        core::real_t cm{0};
    };

    template <int D>
    class ForceAccumulator
    {
    public:
        using force_t = std::array<core::real_t, D>;
        using moment_t = std::array<core::real_t, 3>;
        /// In-place sum of `count` values across all ranks.
        using allreduce_fn = std::function<void(core::real_t *, int)>;
        /// In-place sum of one contiguous buffer across all ranks.
        using packed_reduce_fn =
            std::function<void(core::real_t *, std::size_t)>;

        explicit ForceAccumulator(ForceReference<D> ref = {}) : ref_(ref) {}

        void set_reference(const ForceReference<D> &ref) { ref_ = ref; }
        const ForceReference<D> &reference() const { return ref_; }

        void set_allreduce(allreduce_fn fn) { allreduce_ = std::move(fn); }

        /// All ranks must agree on the zone count before reduce().
        void resize_zones(std::size_t n)
        {
            zone_total_.resize(n);
            zone_pressure_.resize(n);
            zone_viscous_.resize(n);
            zone_moment_.resize(n);
        }

        void reset()
        {
            total_.fill(core::real_t(0));
            pressure_.fill(core::real_t(0));
            viscous_.fill(core::real_t(0));
            moment_.fill(core::real_t(0));
            for (auto &f : zone_total_)
                f.fill(core::real_t(0));
            for (auto &f : zone_pressure_)
                f.fill(core::real_t(0));
            for (auto &f : zone_viscous_)
                f.fill(core::real_t(0));
            for (auto &f : zone_moment_)
                f.fill(core::real_t(0));
        }

        /// Add one zone's contribution.  This also advances the global sums
        /// because zones partition the wall links.
        void add_zone(int zone, const force_t &total, const force_t &pressure,
                      const force_t &viscous, const moment_t &moment = {})
        {
            ensure_zone(zone);
            if (zone < 0)
                return;
            const std::size_t z = static_cast<std::size_t>(zone);
            add_into(zone_total_[z], total);
            add_into(zone_pressure_[z], pressure);
            add_into(zone_viscous_[z], viscous);
            add_into3(zone_moment_[z], moment);
            add_into(total_, total);
            add_into(pressure_, pressure);
            add_into(viscous_, viscous);
            add_into3(moment_, moment);
        }

        /// Add a contribution that is not split by zone.
        void add_total(const force_t &total, const force_t &pressure,
                       const force_t &viscous, const moment_t &moment = {})
        {
            add_into(total_, total);
            add_into(pressure_, pressure);
            add_into(viscous_, viscous);
            add_into3(moment_, moment);
        }

        /// Sum every accumulated value across ranks.
        void reduce()
        {
            if (!allreduce_)
                return;
            allreduce_(total_.data(), D);
            allreduce_(pressure_.data(), D);
            allreduce_(viscous_.data(), D);
            allreduce_(moment_.data(), 3);
            for (std::size_t z = 0; z < zone_total_.size(); ++z)
            {
                allreduce_(zone_total_[z].data(), D);
                allreduce_(zone_pressure_[z].data(), D);
                allreduce_(zone_viscous_[z].data(), D);
                allreduce_(zone_moment_[z].data(), 3);
            }
        }

        /// Sum every accumulated value with one collective over a packed
        /// buffer.  A per-array reduce issues one collective per vector and
        /// per zone, so a rank with no wall link would take a different number
        /// of collective calls than a rank that owns zones.  Packing keeps the
        /// call count independent of the zone count; all ranks must still hold
        /// the same zone count so the buffer layouts agree.
        ///
        /// Layout: total, pressure, viscous, moment, then for each zone the
        /// same four groups.  Each group is 3 * D + 3 values.
        void reduce_packed(const packed_reduce_fn &fn)
        {
            if (!fn)
                return;
            constexpr std::size_t group =
                static_cast<std::size_t>(3 * D + 3);
            const std::size_t total = group * (1 + zone_total_.size());
            std::vector<core::real_t> buf(total, core::real_t(0));

            for (std::size_t z = 0; z <= zone_total_.size(); ++z)
            {
                const std::size_t base = z * group;
                const force_t &zone_force =
                    z == 0 ? total_ : zone_total_[z - 1];
                const force_t &zone_pressure =
                    z == 0 ? pressure_ : zone_pressure_[z - 1];
                const force_t &zone_viscous =
                    z == 0 ? viscous_ : zone_viscous_[z - 1];
                const moment_t &zone_moment =
                    z == 0 ? moment_ : zone_moment_[z - 1];
                for (int d = 0; d < D; ++d)
                {
                    buf[base + static_cast<std::size_t>(d)] = zone_force[d];
                    buf[base + static_cast<std::size_t>(D + d)] =
                        zone_pressure[d];
                    buf[base + static_cast<std::size_t>(2 * D + d)] =
                        zone_viscous[d];
                }
                for (int k = 0; k < 3; ++k)
                    buf[base + static_cast<std::size_t>(3 * D + k)] =
                        zone_moment[k];
            }

            fn(buf.data(), buf.size());

            for (std::size_t z = 0; z <= zone_total_.size(); ++z)
            {
                const std::size_t base = z * group;
                force_t &zone_force = z == 0 ? total_ : zone_total_[z - 1];
                force_t &zone_pressure =
                    z == 0 ? pressure_ : zone_pressure_[z - 1];
                force_t &zone_viscous = z == 0 ? viscous_ : zone_viscous_[z - 1];
                moment_t &zone_moment = z == 0 ? moment_ : zone_moment_[z - 1];
                for (int d = 0; d < D; ++d)
                {
                    zone_force[d] = buf[base + static_cast<std::size_t>(d)];
                    zone_pressure[d] = buf[base + static_cast<std::size_t>(D + d)];
                    zone_viscous[d] =
                        buf[base + static_cast<std::size_t>(2 * D + d)];
                }
                for (int k = 0; k < 3; ++k)
                    zone_moment[k] =
                        buf[base + static_cast<std::size_t>(3 * D + k)];
            }
        }

        const force_t &total() const { return total_; }
        const force_t &pressure() const { return pressure_; }
        const force_t &viscous() const { return viscous_; }
        const moment_t &moment() const { return moment_; }

        std::size_t num_zones() const { return zone_total_.size(); }

        const force_t &zone_total(int zone) const
        {
            return in_range(zone) ? zone_total_[static_cast<std::size_t>(zone)]
                                  : zero_force_;
        }
        const force_t &zone_pressure(int zone) const
        {
            return in_range(zone) ? zone_pressure_[static_cast<std::size_t>(zone)]
                                  : zero_force_;
        }
        const force_t &zone_viscous(int zone) const
        {
            return in_range(zone) ? zone_viscous_[static_cast<std::size_t>(zone)]
                                  : zero_force_;
        }
        const moment_t &zone_moment(int zone) const
        {
            return in_range(zone) ? zone_moment_[static_cast<std::size_t>(zone)]
                                  : zero_moment_;
        }

        /// Dynamic pressure times the reference area: L in 2D, L^2 in 3D.
        core::real_t dynamic_area() const
        {
            const core::real_t q =
                core::real_t(0.5) * ref_.rho * ref_.u * ref_.u;
            if constexpr (D == 2)
                return q * ref_.length;
            else
                return q * ref_.length * ref_.length;
        }

        /// Moment shifted from the lattice origin to the reference centre.
        moment_t moment_about_center() const
        {
            const std::array<core::real_t, 3> f{
                total_[0],
                D > 1 ? total_[1] : core::real_t(0),
                D > 2 ? total_[2] : core::real_t(0)};
            const auto &c = ref_.center;
            const moment_t shift{
                c[1] * f[2] - c[2] * f[1],
                c[2] * f[0] - c[0] * f[2],
                c[0] * f[1] - c[1] * f[0]};
            return {moment_[0] - shift[0], moment_[1] - shift[1],
                    moment_[2] - shift[2]};
        }

        ForceCoefficients coefficients() const
        {
            ForceCoefficients out;
            const core::real_t area = dynamic_area();
            if (area != core::real_t(0))
            {
                out.cd = total_[0] / area;
                if constexpr (D > 1)
                    out.cl = total_[1] / area;
                out.cm = moment_about_center()[2] / (area * ref_.length);
            }
            return out;
        }

        /// Coefficients for one zone, using the same reference area and centre
        /// as the global ones so a reader can compare them directly.
        ForceCoefficients zone_coefficients(int zone) const
        {
            ForceCoefficients out;
            if (!in_range(zone))
                return out;

            const core::real_t area = dynamic_area();
            if (area == core::real_t(0))
                return out;

            const std::size_t z = static_cast<std::size_t>(zone);
            const force_t &f = zone_total_[z];
            out.cd = f[0] / area;
            if constexpr (D > 1)
                out.cl = f[1] / area;

            const moment_t &m = zone_moment_[z];
            const std::array<core::real_t, 3> fv{
                f[0], D > 1 ? f[1] : core::real_t(0),
                D > 2 ? f[2] : core::real_t(0)};
            const auto &c = ref_.center;
            const core::real_t shift_z = c[0] * fv[1] - c[1] * fv[0];
            out.cm = (m[2] - shift_z) / (area * ref_.length);
            return out;
        }

    private:
        static void add_into(force_t &dst, const force_t &src)
        {
            for (int d = 0; d < D; ++d)
                dst[d] += src[d];
        }
        static void add_into3(moment_t &dst, const moment_t &src)
        {
            for (int k = 0; k < 3; ++k)
                dst[k] += src[k];
        }

        bool in_range(int zone) const
        {
            return zone >= 0 &&
                   static_cast<std::size_t>(zone) < zone_total_.size();
        }

        void ensure_zone(int zone)
        {
            if (zone < 0)
                return;
            const std::size_t n = static_cast<std::size_t>(zone) + 1;
            if (zone_total_.size() < n)
                resize_zones(n);
        }

        ForceReference<D> ref_;
        allreduce_fn allreduce_;

        force_t total_{};
        force_t pressure_{};
        force_t viscous_{};
        moment_t moment_{};

        std::vector<force_t> zone_total_;
        std::vector<force_t> zone_pressure_;
        std::vector<force_t> zone_viscous_;
        std::vector<moment_t> zone_moment_;

        force_t zero_force_{};
        moment_t zero_moment_{};
    };

} // namespace opencal::domain
