#pragma once

#include <OpenCAL/observers/csv_time_series.hpp>
#include <OpenCAL/observers/force_snapshot.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/pipeline/observation.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/communication/global_reduce.hpp>
#include <algorithm>
#include <optional>
#include <vector>
#include <string>

namespace opencal::observers {

template <typename Lattice>
class MomentumExchangeForce : public CsvTimeSeriesObserver {
public:
    MomentumExchangeForce() = default;

    /// Two-phase init: extracts the field view, boundary_indices, interval,
    /// output_path from args.
    void configure_impl(const pipeline::ObserverFactoryArgs& args) override
    {
        configure_csv(std::string(args.output_path), args.interval,
                      {"ForceX", "ForceY", "ForceZ"});

        auto& blk = args.sim.block();
        if (!blk.distributions.empty()) {
            auto state = blk.distributions[0].pdf_state<Lattice>();
            view_.emplace(state.field_view());
        }

        flags_ = blk.flag_field.get();
        ASSERT_ENSURE(flags_ != nullptr, InvalidArgument, "MomentumExchangeForce",
                      "MomentumExchangeForce needs the node flag field");
        nx_ = blk.nx;
        ny_ = blk.ny;
        nz_ = blk.nz;

        // Collect boundary indices from BounceBack zones.  Zones are named
        // explicitly because a channel's own walls would otherwise dominate the
        // measured force.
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
        for (std::size_t zi = 0; zi < args.prep.zones.size(); ++zi) {
            const auto &zd = args.prep.zones[zi];
            if (zd.boundary_kind != "BounceBack")
                continue;
            if (!zone_filter.empty() &&
                std::find(zone_filter.begin(), zone_filter.end(), zd.name) ==
                    zone_filter.end())
                continue;
            for (auto idx : args.idx_lists.get_nodes(zd.flag_type)) {
                if (args.prep.material_ids[idx] == static_cast<int16_t>(zi))
                    boundary_indices_.push_back(idx);
            }
        }
        ASSERT_ENSURE(!boundary_indices_.empty(), InvalidArgument,
                      "MomentumExchangeForce",
                      "no BounceBack zone matches the requested zones");
    }

protected:
    std::vector<core::real_t> compute(core::Index /*step*/, int parity) const override {
        if (!view_)
            return {0.0, 0.0, 0.0};

        auto snapshot = sample_momentum_exchange<Lattice>(
            *view_, *flags_, nx_, ny_, nz_,
            core::span<const core::Index>(boundary_indices_.data(),
                                          boundary_indices_.size()),
            parity);

        core::Vector<core::real_t, 3> force = snapshot.total();
        force = communication::global_sum_vec(force);
        return {force[0], force[1], force[2]};
    }

private:
    std::optional<domain::AnyFieldView> view_;
    const domain::FlagField* flags_ = nullptr;
    core::Index nx_ = 0, ny_ = 0, nz_ = 1;
    std::vector<core::Index> boundary_indices_;
};

/// Backward compatibility alias.
template <typename Lattice>
using DragForce = MomentumExchangeForce<Lattice>;

} // namespace opencal::observers
