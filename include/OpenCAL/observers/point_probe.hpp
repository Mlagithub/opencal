#pragma once

#include <OpenCAL/observers/observer_base.hpp>
#include <OpenCAL/domain/field_view.hpp>
#include <string>
#include <vector>
#include <OpenCAL/core/interfaces/ObserverConfig.hpp>
#include <OpenCAL/core/component_factory.hpp>

namespace opencal::observers {

/**
 * @brief Probes macroscopic values at a specific grid index and writes to CSV.
 *
 * Inherits CSV header, interval gating, and row formatting from
 * CsvTimeSeriesObserver.  The subclass only implements compute().
 */
class PointProbe : public CsvTimeSeriesObserver {
public:
    /**
     * @param macro      Macroscopic field (read-only).
     * @param probe_idx  Flat index of the probe location.
     * @param interval   Sample every N steps.
     * @param filepath   Output CSV path.
     */
    PointProbe(const domain::MacroView& macro, core::Index probe_idx,
               core::Index interval, const std::string& filepath)
        : CsvTimeSeriesObserver(filepath, interval,
                                {"Density", "VelocityX", "VelocityY", "VelocityZ"}),
          macro_(macro), probe_idx_(probe_idx)
    {}

    explicit PointProbe(const core::PointProbeConfig& cfg)
        : CsvTimeSeriesObserver(cfg.output_path, cfg.interval,
                                {"Density", "VelocityX", "VelocityY", "VelocityZ"}),
          macro_(*cfg.macro), probe_idx_(cfg.probe_idx)
    {}

    // 自注册
    inline static const bool _registered = [] {
        return core::ComponentFactory<core::IObserver, const core::ObserverConfig&>::instance()
            .regist("PointProbe", [](const core::ObserverConfig& base) {
                auto& cfg = static_cast<const core::PointProbeConfig&>(base);
                return std::make_unique<PointProbe>(cfg);
            });
    }();

protected:
    std::vector<core::real_t> compute(core::Index /*step*/, int /*parity*/) const override {
        return {
            macro_.rho(probe_idx_),
            macro_.ux(probe_idx_),
            macro_.uy(probe_idx_),
            macro_.uz(probe_idx_)
        };
    }

private:
    const domain::MacroView& macro_;
    core::Index probe_idx_;
};

} // namespace opencal::observers
