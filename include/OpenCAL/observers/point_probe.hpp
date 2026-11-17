#pragma once

#include <OpenCAL/observers/csv_time_series.hpp>
#include <OpenCAL/domain/field_view.hpp>
#include <OpenCAL/pipeline/observer_factory_registry.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/core/component_factory.hpp>
#include <string>
#include <vector>

namespace opencal::observers {

/**
 * @brief Probes macroscopic values at a specific grid index and writes to CSV.
 *
 * Uses two-phase initialization:
 *   1. Default-constructed via ComponentFactory<IObserver>
 *   2. configure(args) extracts macro, probe_idx, interval, output_path
 */
class PointProbe : public CsvTimeSeriesObserver {
public:
    PointProbe() = default;

    /// Legacy constructor — kept for backward compatibility.
    PointProbe(const domain::MacroView& macro, core::Index probe_idx,
               core::Index interval, const std::string& filepath)
        : CsvTimeSeriesObserver(filepath, interval,
                                {"Density", "VelocityX", "VelocityY", "VelocityZ"},
                                false),
          macro_(&macro), probe_idx_(probe_idx)
    {}

    void configure(const pipeline::ObserverFactoryArgs& args) override
    {
        configure_csv(
            std::string(args.output_path),
            args.interval,
            {"Density", "VelocityX", "VelocityY", "VelocityZ"},
            /*is_global_reduced=*/false);

        if (!args.sim.distributions.empty() && args.sim.distributions[0].macro_view)
            macro_ = &*args.sim.distributions[0].macro_view;

        probe_idx_ = static_cast<core::Index>(
            core::get_val_or<int64_t>(args.config, "probe_idx", int64_t(0)));
    }

protected:
    std::vector<core::real_t> compute(core::Index /*step*/, int /*parity*/) const override;

private:
    const domain::MacroView* macro_ = nullptr;
    core::Index probe_idx_ = 0;
};

} // namespace opencal::observers

// ── Self-registration (default constructor + configure()) ──────────
OPENCAL_REGISTER_OBSERVER(opencal::core::IObserver, opencal::observers::PointProbe,
                              "PointProbe", point_probe);
