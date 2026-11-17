#pragma once

#include <OpenCAL/observers/csv_time_series.hpp>
#include <OpenCAL/domain/field_view.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/pipeline/observer_factory_registry.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/core/component_factory.hpp>
#include <vector>
#include <string>

namespace opencal::observers {

class MassFlowRate : public CsvTimeSeriesObserver {
public:
    MassFlowRate() = default;

    /// Legacy constructor — kept for backward compatibility.
    MassFlowRate(const domain::MacroView& macro,
                 const domain::FlagField& flag_field,
                 std::vector<core::Index> plane_nodes,
                 int normal_dir,
                 core::Index interval,
                 const std::string& filepath)
        : CsvTimeSeriesObserver(filepath, interval, {"MassFlowRate"}),
          macro_(&macro), flag_field_(&flag_field),
          plane_nodes_(std::move(plane_nodes)), normal_dir_(normal_dir)
    {}

    void configure(const pipeline::ObserverFactoryArgs& args) override
    {
        configure_csv(std::string(args.output_path), args.interval, {"MassFlowRate"});
        if (!args.sim.distributions.empty() && args.sim.distributions[0].macro_view)
            macro_ = &*args.sim.distributions[0].macro_view;
        if (args.sim.flag_field)
            flag_field_ = args.sim.flag_field.get();
        normal_dir_ = static_cast<int>(
            core::get_val_or<int64_t>(args.config, "normal_dir", int64_t(0)));
        // plane_nodes_ populated externally from zone data
    }

protected:
    std::vector<core::real_t> compute(core::Index /*step*/, int /*parity*/) const override;

private:
    const domain::MacroView* macro_ = nullptr;
    const domain::FlagField* flag_field_ = nullptr;
    std::vector<core::Index> plane_nodes_;
    int normal_dir_ = 0;
};

} // namespace opencal::observers
// ── Self-registration (default constructor + configure()) ──────────
OPENCAL_REGISTER_OBSERVER(opencal::core::IObserver, opencal::observers::MassFlowRate,
                              "MassFlowRate", mass_flow_rate);
