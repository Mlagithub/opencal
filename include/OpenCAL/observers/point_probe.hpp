#pragma once

#include <OpenCAL/observers/csv_time_series.hpp>
#include <OpenCAL/domain/field_view.hpp>
#include <string>
#include <vector>
#include <OpenCAL/core/interfaces/ObserverConfig.hpp>
#include <OpenCAL/core/component_factory.hpp>

namespace opencal::observers {

/**
 * @brief Probes macroscopic values at a specific grid index and writes to CSV.
 */
class PointProbe : public CsvTimeSeriesObserver {
public:
    PointProbe(const domain::MacroView& macro, core::Index probe_idx,
               core::Index interval, const std::string& filepath)
        : CsvTimeSeriesObserver(filepath, interval,
                                {"Density", "VelocityX", "VelocityY", "VelocityZ"},
                                false),
          macro_(macro), probe_idx_(probe_idx)
    {}

    explicit PointProbe(const core::PointProbeConfig& cfg)
        : CsvTimeSeriesObserver(cfg.output_path, cfg.interval,
                                {"Density", "VelocityX", "VelocityY", "VelocityZ"},
                                false),
          macro_(*cfg.macro), probe_idx_(cfg.probe_idx)
    {}

    /// Factory constructor (matches IObserver ComponentFactory signature)
    explicit PointProbe(const core::ObserverConfig& base)
        : PointProbe(static_cast<const core::PointProbeConfig&>(base)) {}

protected:
    std::vector<core::real_t> compute(core::Index /*step*/, int /*parity*/) const override;

private:
    const domain::MacroView& macro_;
    core::Index probe_idx_;
};

} // namespace opencal::observers

// ── Self-registration ────────────────────────────────────────────────
OPENCAL_REGISTER_PLAIN(opencal::core::IObserver, opencal::observers::PointProbe,
                     (const opencal::core::ObserverConfig&), "PointProbe", point_probe);

