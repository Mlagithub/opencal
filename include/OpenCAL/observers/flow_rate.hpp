#pragma once

#include <OpenCAL/observers/csv_time_series.hpp>
#include <OpenCAL/domain/macro_field_view.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/pipeline/observer_factory_args.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/core/registry.hpp>
#include <optional>

namespace opencal::observers {

/// Computes volumetric / mass flow rate on a designated plane.
class FlowRateObserver : public CsvTimeSeriesObserver {
public:
    FlowRateObserver() = default;

    void configure_impl(const pipeline::ObserverFactoryArgs& args) override
    {
        configure_csv(std::string(args.output_path), args.interval, {"mass_flow", "vol_flow"});
        if (!args.sim.distributions.empty())
            macro_ = args.sim.distributions[0].macro_field();
        face_area_ = 1.0;
        normal_ = core::Vector<core::real_t, 3>{1, 0, 0};
    }

protected:
    std::vector<core::real_t> compute(core::Index /*step*/, int /*parity*/) const override;

private:
    std::optional<domain::MacroFieldView> macro_;
    std::vector<core::Index> face_nodes_;
    core::Vector<core::real_t, 3> normal_{1, 0, 0};
    core::real_t face_area_ = 1.0;
};

} // namespace opencal::observers
// ── Self-registration (default constructor + configure()) ──────────
OPENCAL_REGISTER_OBSERVER(opencal::core::IObserver, opencal::observers::FlowRateObserver,
                              "FlowRate", flow_rate);
