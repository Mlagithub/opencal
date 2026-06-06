#pragma once

#include <OpenCAL/observers/observer_base.hpp>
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

    // self-registration
    inline static const bool _registered = [] {
        return core::ComponentFactory<core::IObserver, const core::ObserverConfig&>::instance()
            .regist("KineticEnergy", [](const core::ObserverConfig& base) {
                auto& cfg = static_cast<const core::MacroObserverConfig&>(base);
                return std::make_unique<KineticEnergy>(cfg);
            });
    }();

protected:
    std::vector<core::real_t> compute(core::Index /*step*/, int /*parity*/) const override;

private:
    const domain::MacroView& macro_;
};

} // namespace opencal::observers
