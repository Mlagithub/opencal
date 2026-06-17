#pragma once

#include <OpenCAL/observers/csv_time_series.hpp>
#include <OpenCAL/domain/field_view.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/constants.hpp>
#include <OpenCAL/pipeline/observer_factory_registry.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/core/component_factory.hpp>
#include <vector>
#include <string>

namespace opencal::observers {

/**
 * @brief Monitors total kinetic energy E_k = 1/2 * integral(rho * |u|^2) dV.
 *
 * Output CSV columns: Step, KineticEnergy
 */
class KineticEnergy : public CsvTimeSeriesObserver {
public:
    KineticEnergy() = default;

    /// Legacy constructor — kept for backward compatibility.
    KineticEnergy(const domain::MacroView& macro,
                  core::Index interval,
                  const std::string& filepath)
        : CsvTimeSeriesObserver(filepath, interval, {"KineticEnergy"}),
          macro_(&macro)
    {}

    void configure(const pipeline::ObserverFactoryArgs& args) override
    {
        configure_csv(std::string(args.output_path), args.interval, {"KineticEnergy"});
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
OPENCAL_REGISTER_OBSERVER(opencal::core::IObserver, opencal::observers::KineticEnergy,
                              "KineticEnergy", kinetic_energy);
