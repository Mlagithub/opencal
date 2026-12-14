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

/// 一次壁面力采样：总力，以及（若可用）平衡态即压力那部分。
struct WallForceSample {
    core::Vector<core::real_t, 3> total{};
    core::Vector<core::real_t, 3> pressure{};
    /// false 表示该表示没有压力/粘性分解。
    bool has_split = false;
};

/**
 * @brief 采样感兴趣壁面上的合力（已跨 rank 归约）。
 *
 * Moment 直接读引擎累计的壁面力，PDF 走动量交换。zone 过滤两边都要做：
 * 槽道算例的壁面摩擦比物体阻力大一到两个量级，不过滤就不是同一个量。
 * ForceCoefficients 与 StrouhalNumber 共用这一份采样，避免两处各自解释
 * “哪些节点算物体”。
 */
template <typename Lattice>
class WallForceSampler {
public:
    void configure(const pipeline::ObserverFactoryArgs& args) {
        moment_ = args.services.moment();
        if (moment_ == nullptr && !args.sim.distributions.empty()) {
            auto state = args.sim.distributions[0].pdf_state<Lattice>();
            view_.emplace(state.field_view());
            flags_ = args.sim.flag_field.get();
            ASSERT_ENSURE(flags_ != nullptr, InvalidArgument, "WallForceSampler",
                          "wall force sampling needs the node flag field");
            nx_ = args.sim.nx;
            ny_ = args.sim.ny;
            nz_ = args.sim.nz;
        }

        if constexpr (Lattice::D >= 1)
            flow_dir_[0] = static_cast<core::real_t>(
                core::get_val_or<double>(args.config, "flow_dir_x", 1.0));
        if constexpr (Lattice::D >= 2)
            flow_dir_[1] = static_cast<core::real_t>(
                core::get_val_or<double>(args.config, "flow_dir_y", 0.0));
        if constexpr (Lattice::D >= 3)
            flow_dir_[2] = static_cast<core::real_t>(
                core::get_val_or<double>(args.config, "flow_dir_z", 0.0));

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
                          "WallForceSampler",
                          "no BounceBack zone matches the requested zones");
        }
    }

    /// Moment 有力扩展、PDF 有分布视图时才能采样。
    bool available() const { return moment_ != nullptr || view_.has_value(); }

    WallForceSample sample(int parity) const {
        WallForceSample out;
        if (moment_ != nullptr) {
            const auto force = moment_->wall_force();
            for (int d = 0; d < 3; ++d)
                out.total[d] = force[d];

            const auto mp = moment_->wall_force_pressure();
            for (int d = 0; d < 3; ++d)
                out.pressure[d] = mp[d];
            out.has_split = true;
            return out;
        }
        if (!view_)
            return out;

        auto snapshot = sample_momentum_exchange<Lattice>(
            *view_, *flags_, nx_, ny_, nz_,
            core::span<const core::Index>(boundary_indices_.data(),
                                          boundary_indices_.size()),
            parity);
        out.total = communication::global_sum_vec(snapshot.total());

        // PDF 的分解口径与 Moment 一致：压力只取平衡态各向同性项 w·rho。
        auto pressure_snapshot = sample_momentum_exchange_pressure<Lattice>(
            *view_, *flags_, nx_, ny_, nz_,
            core::span<const core::Index>(boundary_indices_.data(),
                                          boundary_indices_.size()),
            parity);
        out.pressure = communication::global_sum_vec(pressure_snapshot.total());
        out.has_split = true;
        return out;
    }

    const core::Vector<core::real_t, Lattice::D>& flow_dir() const {
        return flow_dir_;
    }

private:
    const observers::IMomentServices* moment_ = nullptr;
    std::optional<domain::AnyFieldView> view_;
    const domain::FlagField* flags_ = nullptr;
    core::Index nx_ = 0, ny_ = 0, nz_ = 1;
    std::vector<core::Index> boundary_indices_;
    core::Vector<core::real_t, Lattice::D> flow_dir_{};
};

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

        sampler_.configure(args);

        core::real_t ref_vel = static_cast<core::real_t>(
            core::get_val_or<double>(args.config, "ref_velocity", 1.0));
        // Both the accumulated wall force and this area are in lattice units, so
        // Cd = F / (0.5 rho U^2 A) is dimensionless without a dx conversion.
        // Passing a physical area silently scales every coefficient by dx^-2
        // (for a 16-cell diameter that is a factor of 256).
        core::real_t ref_area = static_cast<core::real_t>(
            core::get_val_or<double>(args.config, "ref_area", 1.0));
        q_ = 0.5 * core::RHO_0 * ref_vel * ref_vel * ref_area;
    }

    /// PDF needs its distribution view; moment needs the wall-force extension.
    bool supports(const observers::IObservationServices& services) const override {
        return services.moment() != nullptr || services.macro().has_value();
    }

protected:
    std::vector<core::real_t> compute(core::Index /*step*/, int parity) const override {
        if (!sampler_.available())
            return {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

        const auto sample = sampler_.sample(parity);
        const auto& F = sample.total;
        const auto& flow_dir = sampler_.flow_dir();

        core::real_t fd = F[0] * flow_dir[0];
        if constexpr (Lattice::D >= 2)
            fd += F[1] * flow_dir[1];
        if constexpr (Lattice::D >= 3)
            fd += F[2] * flow_dir[2];

        // Signed lift along the in-plane direction normal to the flow, so the
        // sign carries the shedding phase (needed for Strouhal analysis).
        core::real_t fl = 0;
        if constexpr (Lattice::D >= 2)
            fl = F[0] * (-flow_dir[1]) + F[1] * flow_dir[0];

        core::real_t Cd = fd / q_;
        core::real_t Cl = fl / q_;
        core::real_t Cs = F[2] / q_;

        // 壁面力按「平衡态 / 非平衡态」拆开：前者是压力阻力，后者是粘性阻力
        // （近壁解析不足时台阶壁面剪切会虚高，这一列用来区分两种机制）。
        core::real_t Cdp = 0;
        core::real_t Cdv = 0;
        if (sample.has_split) {
            core::real_t fdp = sample.pressure[0] * flow_dir[0];
            if constexpr (Lattice::D >= 2)
                fdp += sample.pressure[1] * flow_dir[1];
            if constexpr (Lattice::D >= 3)
                fdp += sample.pressure[2] * flow_dir[2];
            Cdp = fdp / q_;
            Cdv = Cd - Cdp;
        }

        return {F[0], F[1], F[2], Cd, Cl, Cs, Cdp, Cdv};
    }

private:
    WallForceSampler<Lattice> sampler_;
    core::real_t q_ = 1.0;
};

} // namespace opencal::observers
