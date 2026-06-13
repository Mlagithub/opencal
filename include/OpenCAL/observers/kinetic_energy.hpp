#pragma once

#include <OpenCAL/observers/csv_time_series.hpp>
#include <OpenCAL/domain/field_view.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/constants.hpp>
#include <vector>
#include <string>
#include <OpenCAL/core/interfaces/ObserverConfig.hpp>
#include <OpenCAL/core/component_factory.hpp>

namespace opencal::observers {

/**
 * @brief Monitors total kinetic energy E_k = 1/2 * integral(rho * |u|^2) dV.
 *
 * Output CSV columns: Step, KineticEnergy
 */
class KineticEnergy : public CsvTimeSeriesObserver {
public:
    KineticEnergy(const domain::MacroView& macro,
                  core::Index interval,
                  const std::string& filepath)
        : CsvTimeSeriesObserver(filepath, interval, {"KineticEnergy"}),
          macro_(macro)
    {}

    explicit KineticEnergy(const core::MacroObserverConfig& cfg)
        : CsvTimeSeriesObserver(cfg.output_path, cfg.interval, {"KineticEnergy"}),
          macro_(*cfg.macro)
    {}

    /// Factory constructor (matches IObserver ComponentFactory signature)
    explicit KineticEnergy(const core::ObserverConfig& base)
        : KineticEnergy(static_cast<const core::MacroObserverConfig&>(base)) {}

protected:
    std::vector<core::real_t> compute(core::Index /*step*/, int /*parity*/) const override;

private:
    const domain::MacroView& macro_;
};

} // namespace opencal::observers
// -- Self-registration -------------------------------------------------
OPENCAL_REGISTER_PLAIN(opencal::core::IObserver, opencal::observers::KineticEnergy,
                     (const opencal::core::ObserverConfig&), "KineticEnergy", kinetic_energy);
