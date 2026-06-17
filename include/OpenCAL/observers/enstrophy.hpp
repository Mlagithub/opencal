#pragma once

#include <OpenCAL/observers/csv_time_series.hpp>
#include <OpenCAL/domain/field_view.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/pipeline/observer_factory_registry.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/core/component_factory.hpp>
#include <vector>
#include <string>
#include <cmath>

namespace opencal::observers {

/**
 * @brief Monitors total enstrophy E = 1/2 * integral(|omega|^2) dV.
 *
 * For 2D: omega = dv/dx - du/dy. Computed via central differences.
 *
 * Output CSV: Step, Enstrophy
 */
class Enstrophy : public CsvTimeSeriesObserver {
public:
    Enstrophy() = default;

    /// Legacy constructor — kept for backward compatibility.
    Enstrophy(const domain::MacroView& macro,
              core::Index interval, const std::string& filepath)
        : CsvTimeSeriesObserver(filepath, interval, {"Enstrophy"}),
          macro_(&macro)
    {}

    void configure(const pipeline::ObserverFactoryArgs& args) override
    {
        configure_csv(std::string(args.output_path), args.interval, {"Enstrophy"});
        if (!args.sim.distributions.empty() && args.sim.distributions[0].macro_view)
            macro_ = &*args.sim.distributions[0].macro_view;
    }

protected:
    std::vector<core::real_t> compute(core::Index /*step*/, int /*parity*/) const override;

private:
    const domain::MacroView* macro_ = nullptr;
};

} // namespace opencal::observers
// ── Self-registration (default constructor + configure()) ──────────
OPENCAL_REGISTER_OBSERVER(opencal::core::IObserver, opencal::observers::Enstrophy,
                              "Enstrophy", enstrophy);
