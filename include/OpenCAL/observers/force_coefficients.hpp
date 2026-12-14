#pragma once

#include <OpenCAL/observers/csv_time_series.hpp>
#include <OpenCAL/observers/force_snapshot.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/constants.hpp>
#include <OpenCAL/pipeline/observation.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/communication/global_reduce.hpp>
#include <algorithm>
#include <optional>
#include <vector>
#include <string>

namespace opencal::observers {

template <typename Lattice>
class ForceCoefficients : public CsvTimeSeriesObserver {
public:
    ForceCoefficients() = default;

    /// Two-phase init: extracts the field view, boundary_indices, flow_dir,
    /// reference parameters from args.
    void configure_impl(const pipeline::ObserverFactoryArgs& args) override
    {
        configure_csv(std::string(args.output_path), args.interval,
                      {"ForceX","ForceY","ForceZ","Cd","Cl","Cs",
                       "Cd_p","Cd_v"});

        // Moment exposes the committed wall force directly; PDF samples the
        // momentum exchange on the boundary nodes instead.
        moment_ = args.services.moment();
        if (moment_ == nullptr && !args.sim.distributions.empty()) {
            auto state = args.sim.distributions[0].pdf_state<Lattice>();
            view_.emplace(state.field_view());
            flags_ = args.sim.flag_field.get();
            ASSERT_ENSURE(flags_ != nullptr, InvalidArgument, "ForceCoefficients",
                          "ForceCoefficients needs the node flag field");
            nx_ = args.sim.nx;
            ny_ = args.sim.ny;
            nz_ = args.sim.nz;
        }

        core::real_t ref_vel = static_cast<core::real_t>(
            core::get_val_or<double>(args.config, "ref_velocity", 1.0));
        // Both the accumulated wall force and this area are in lattice units, so
        // Cd = F / (0.5 rho U^2 A) is dimensionless without a dx conversion.
        // Passing a physical area silently scales every coefficient by dx^-2
        // (for a 16-cell diameter that is a factor of 256).
        core::real_t ref_area = static_cast<core::real_t>(
            core::get_val_or<double>(args.config, "ref_area", 1.0));
        q_ = 0.5 * core::RHO_0 * ref_vel * ref_vel * ref_area;

        core::real_t flow_dir_x = static_cast<core::real_t>(
            core::get_val_or<double>(args.config, "flow_dir_x", 1.0));
        core::real_t flow_dir_y = static_cast<core::real_t>(
            core::get_val_or<double>(args.config, "flow_dir_y", 0.0));
        core::real_t flow_dir_z = static_cast<core::real_t>(
            core::get_val_or<double>(args.config, "flow_dir_z", 0.0));
        if constexpr (Lattice::D >= 1) flow_dir_[0] = flow_dir_x;
        if constexpr (Lattice::D >= 2) flow_dir_[1] = flow_dir_y;
        if constexpr (Lattice::D >= 3) flow_dir_[2] = flow_dir_z;

        // Collect boundary indices from BounceBack zones.  A channel also has
        // no-slip walls, whose friction is one to two orders of magnitude above
        // the body drag, so the zone names must be able to single out the body.
        std::vector<std::string> zone_filter;
        if (auto zones = args.config.lookup("zones")) {
            if (auto array = zones->array_view()) {
                for (std::size_t k = 0; k < array->size(); ++k) {
                    if (auto item = zones->at(k))
                        zone_filter.push_back(core::get_val_or<std::string>(
                            item.value(), std::string{}));
                }
            }
        }

        boundary_indices_.clear();
        if (moment_ == nullptr) {
            for (std::size_t zi = 0; zi < args.prep.zones.size(); ++zi) {
                const auto &zd = args.prep.zones[zi];
                if (zd.boundary_kind != "BounceBack")
                    continue;
                if (!zone_filter.empty() &&
                    std::find(zone_filter.begin(), zone_filter.end(), zd.name) ==
                        zone_filter.end())
                    continue;
                for (auto idx : args.idx_lists.get_nodes(zd.flag_type)) {
                    // Every BounceBack zone shares one NodeFlag, so the zone a
                    // node belongs to can only be recovered from its zone id.
                    if (args.prep.material_ids[idx] == static_cast<int16_t>(zi))
                        boundary_indices_.push_back(idx);
                }
            }
            ASSERT_ENSURE(!boundary_indices_.empty(), InvalidArgument,
                          "ForceCoefficients",
                          "no BounceBack zone matches the requested zones");
        }
    }

    /// PDF needs its distribution view; moment needs the wall-force extension.
    bool supports(const observers::IObservationServices& services) const override {
        return services.moment() != nullptr || services.macro().has_value();
    }

protected:
    std::vector<core::real_t> compute(core::Index /*step*/, int parity) const override {
        core::Vector<core::real_t, 3> F{};
        if (moment_ != nullptr) {
            const auto force = moment_->wall_force();
            F[0] = force[0];
            F[1] = force[1];
            F[2] = force[2];
        } else {
            if (!view_)
                return {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

            auto snapshot = sample_momentum_exchange<Lattice>(
                *view_, *flags_, nx_, ny_, nz_,
                core::span<const core::Index>(boundary_indices_.data(),
                                              boundary_indices_.size()),
                parity);

            F = snapshot.total();
            F = communication::global_sum_vec(F);
        }

        core::real_t fd = F[0] * flow_dir_[0];
        if constexpr (Lattice::D >= 2)
            fd += F[1] * flow_dir_[1];
        if constexpr (Lattice::D >= 3)
            fd += F[2] * flow_dir_[2];

        // Signed lift along the in-plane direction normal to the flow, so the
        // sign carries the shedding phase (needed for Strouhal analysis).
        core::real_t fl = 0;
        if constexpr (Lattice::D >= 2)
            fl = F[0] * (-flow_dir_[1]) + F[1] * flow_dir_[0];

        core::real_t Cd = fd / q_;
        core::real_t Cl = fl / q_;
        core::real_t Cs = F[2] / q_;

        // 壁面力按「平衡态 / 非平衡态」拆开：前者是压力阻力，后者是粘性阻力
        // （近壁解析不足时台阶壁面剪切会虚高，这一列用来区分两种机制）。
        core::real_t Cdp = 0;
        core::real_t Cdv = 0;
        if (moment_ != nullptr) {
            const auto fp = moment_->wall_force_pressure();
            const auto fv = moment_->wall_force_viscous();
            core::real_t fdp = fp[0] * flow_dir_[0];
            core::real_t fdv = fv[0] * flow_dir_[0];
            if constexpr (Lattice::D >= 2) {
                fdp += fp[1] * flow_dir_[1];
                fdv += fv[1] * flow_dir_[1];
            }
            if constexpr (Lattice::D >= 3) {
                fdp += fp[2] * flow_dir_[2];
                fdv += fv[2] * flow_dir_[2];
            }
            Cdp = fdp / q_;
            Cdv = fdv / q_;
        }

        return {F[0], F[1], F[2], Cd, Cl, Cs, Cdp, Cdv};
    }

private:
    const observers::IMomentServices* moment_ = nullptr;
    std::optional<domain::AnyFieldView> view_;
    const domain::FlagField* flags_ = nullptr;
    core::Index nx_ = 0, ny_ = 0, nz_ = 1;
    std::vector<core::Index> boundary_indices_;
    core::Vector<core::real_t, Lattice::D> flow_dir_{};
    core::real_t q_ = 1.0;
};

} // namespace opencal::observers
