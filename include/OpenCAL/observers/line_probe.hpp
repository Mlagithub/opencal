#pragma once

#include <OpenCAL/observers/csv_time_series.hpp>
#include <OpenCAL/domain/field_view.hpp>
#include <vector>
#include <string>
#include <sstream>
#include <OpenCAL/core/interfaces/ObserverConfig.hpp>
#include <OpenCAL/core/component_factory.hpp>

namespace opencal::observers {

/**
 * @brief Samples macroscopic values along a line of grid points.
 *
 * Writes a CSV with columns: Step, Idx0_rho, Idx0_ux, Idx0_uy, Idx1_rho, ...
 */
class LineProbe : public CsvTimeSeriesObserver {
public:
    LineProbe(const domain::MacroView& macro,
              std::vector<core::Index> line_nodes,
              core::Index interval,
              const std::string& filepath)
        : CsvTimeSeriesObserver(filepath, interval, build_columns(line_nodes.size()), false),
          macro_(macro), line_nodes_(std::move(line_nodes))
    {}

    explicit LineProbe(const core::NodeListObserverConfig& cfg)
        : CsvTimeSeriesObserver(cfg.output_path, cfg.interval, build_columns(cfg.node_list.size()), false),
          macro_(*cfg.macro), line_nodes_(cfg.node_list)
    {}

    /// Factory constructor (matches IObserver ComponentFactory signature)
    explicit LineProbe(const core::ObserverConfig& base)
        : LineProbe(static_cast<const core::NodeListObserverConfig&>(base)) {}

protected:
    std::vector<core::real_t> compute(core::Index /*step*/, int /*parity*/) const override;

private:
    static std::vector<std::string> build_columns(size_t n);

    const domain::MacroView& macro_;
    std::vector<core::Index> line_nodes_;
};

} // namespace opencal::observers
// -- Self-registration -------------------------------------------------
OPENCAL_REGISTER_PLAIN(opencal::core::IObserver, opencal::observers::LineProbe,
                     (const opencal::core::ObserverConfig&), "LineProbe", line_probe);
