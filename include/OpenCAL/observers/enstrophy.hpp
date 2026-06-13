#pragma once

#include <OpenCAL/observers/csv_time_series.hpp>
#include <OpenCAL/domain/field_view.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <vector>
#include <string>
#include <cmath>
#include <OpenCAL/core/interfaces/ObserverConfig.hpp>
#include <OpenCAL/core/component_factory.hpp>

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
    Enstrophy(const domain::MacroView& macro,
              core::Index interval, const std::string& filepath)
        : CsvTimeSeriesObserver(filepath, interval, {"Enstrophy"}),
          macro_(macro)
    {}

    explicit Enstrophy(const core::EnstrophyConfig& cfg)
        : CsvTimeSeriesObserver(cfg.output_path, cfg.interval, {"Enstrophy"}),
          macro_(*cfg.macro)
    {}

    /// Factory constructor (matches IObserver ComponentFactory signature)
    explicit Enstrophy(const core::ObserverConfig& base)
        : Enstrophy(static_cast<const core::EnstrophyConfig&>(base)) {}

protected:
    std::vector<core::real_t> compute(core::Index /*step*/, int /*parity*/) const override;

private:
    const domain::MacroView& macro_;
};

} // namespace opencal::observers
// -- Self-registration -------------------------------------------------
OPENCAL_REGISTER_PLAIN(opencal::core::IObserver, opencal::observers::Enstrophy,
                     (const opencal::core::ObserverConfig&), "Enstrophy", enstrophy);
