#pragma once

#include <OpenCAL/observers/csv_time_series.hpp>
#include <OpenCAL/observers/force_snapshot.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/constants.hpp>
#include <OpenCAL/pipeline/observer_factory_args.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/communication/global_reduce.hpp>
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
                      {"ForceX","ForceY","ForceZ","Cd","Cl","Cs"});

        if (!args.sim.distributions.empty()) {
            auto state = args.sim.distributions[0].pdf_state<Lattice>();
            view_.emplace(state.field_view());
        }

        core::real_t ref_vel = static_cast<core::real_t>(
            core::get_val_or<double>(args.config, "ref_velocity", 1.0));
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

        // Collect boundary indices from BounceBack zones
        boundary_indices_.clear();
        for (const auto &zd : args.prep.zones) {
            if (zd.boundary_kind == "BounceBack") {
                auto indices = args.idx_lists.get_nodes(zd.flag_type);
                boundary_indices_.insert(boundary_indices_.end(),
                                         indices.begin(), indices.end());
            }
        }
    }

protected:
    std::vector<core::real_t> compute(core::Index /*step*/, int parity) const override {
        if (!view_)
            return {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

        auto snapshot = sample_momentum_exchange<Lattice>(
            *view_,
            core::span<const core::Index>(boundary_indices_.data(),
                                          boundary_indices_.size()),
            parity);

        core::Vector<core::real_t, 3> F = snapshot.total();
        F = communication::global_sum_vec(F);

        core::real_t fd = F[0] * flow_dir_[0] + F[1] * flow_dir_[1];
        core::real_t cl_mag = std::sqrt(
            (F[0] - fd * flow_dir_[0]) * (F[0] - fd * flow_dir_[0]) +
            (F[1] - fd * flow_dir_[1]) * (F[1] - fd * flow_dir_[1]));

        core::real_t Cd = fd / q_;
        core::real_t Cl = cl_mag / q_;
        core::real_t Cs = F[2] / q_;

        return {F[0], F[1], F[2], Cd, Cl, Cs};
    }

private:
    std::optional<domain::AnyFieldView> view_;
    std::vector<core::Index> boundary_indices_;
    core::Vector<core::real_t, Lattice::D> flow_dir_{};
    core::real_t q_ = 1.0;
};

} // namespace opencal::observers
