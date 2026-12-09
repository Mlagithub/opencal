#pragma once

#include <OpenCAL/observers/csv_time_series.hpp>
#include <OpenCAL/domain/macro_field_view.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/pipeline/observer_factory_args.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/core/registry.hpp>
#include <optional>
#include <vector>
#include <string>

namespace opencal::observers {

class MassFlowRate : public CsvTimeSeriesObserver {
public:
    MassFlowRate() = default;

    void configure_impl(const pipeline::ObserverFactoryArgs& args) override
    {
        configure_csv(std::string(args.output_path), args.interval, {"MassFlowRate"});
        if (!args.sim.distributions.empty())
            macro_ = args.sim.distributions[0].macro_field();
        if (args.sim.flag_field)
            flag_field_ = args.sim.flag_field.get();
        normal_dir_ = static_cast<int>(
            core::get_val_or<int64_t>(args.config, "normal_dir", int64_t(0)));
        // plane_nodes_ populated externally from zone data
    }

protected:
    std::vector<core::real_t> compute(core::Index /*step*/, int /*parity*/) const override;

private:
    std::optional<domain::MacroFieldView> macro_;
    const domain::FlagField* flag_field_ = nullptr;
    std::vector<core::Index> plane_nodes_;
    int normal_dir_ = 0;
};

} // namespace opencal::observers
// ── Self-registration (default constructor + configure()) ──────────
OPENCAL_REGISTER_OBSERVER(opencal::core::IObserver, opencal::observers::MassFlowRate,
                              "MassFlowRate", mass_flow_rate);
