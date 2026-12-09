#pragma once

#include <OpenCAL/observers/csv_time_series.hpp>
#include <OpenCAL/observers/force_snapshot.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/pipeline/observer_factory_args.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/communication/global_reduce.hpp>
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

        if (!args.sim.distributions.empty()) {
            auto state = args.sim.distributions[0].pdf_state<Lattice>();
            view_.emplace(state.field_view());
        }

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
            return {0.0, 0.0, 0.0};

        auto snapshot = sample_momentum_exchange<Lattice>(
            *view_,
            core::span<const core::Index>(boundary_indices_.data(),
                                          boundary_indices_.size()),
            parity);

        core::Vector<core::real_t, 3> force = snapshot.total();
        force = communication::global_sum_vec(force);
        return {force[0], force[1], force[2]};
    }

private:
    std::optional<domain::AnyFieldView> view_;
    std::vector<core::Index> boundary_indices_;
};

/// Backward compatibility alias.
template <typename Lattice>
using DragForce = MomentumExchangeForce<Lattice>;

} // namespace opencal::observers
