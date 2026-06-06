#pragma once

#include <OpenCAL/observers/observer_base.hpp>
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

    // self-registration
    inline static const bool _registered = [] {
        return core::ComponentFactory<core::IObserver, const core::ObserverConfig&>::instance()
            .regist("Enstrophy", [](const core::ObserverConfig& base) {
                auto& cfg = static_cast<const core::EnstrophyConfig&>(base);
                return std::make_unique<Enstrophy>(cfg);
            });
    }();

protected:
    std::vector<core::real_t> compute(core::Index /*step*/, int /*parity*/) const override;

private:
    const domain::MacroView& macro_;
};

} // namespace opencal::observers
