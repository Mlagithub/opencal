#pragma once

#include <OpenCAL/observers/csv_time_series.hpp>
#include <OpenCAL/domain/field_view.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <span>
#include <OpenCAL/core/interfaces/ObserverConfig.hpp>
#include <OpenCAL/core/component_factory.hpp>

namespace opencal::observers {

/// Computes volumetric / mass flow rate on a designated plane.
class FlowRateObserver : public CsvTimeSeriesObserver {
public:
    FlowRateObserver(const std::string& filepath, core::Index interval,
                     const domain::MacroView& macro,
                     std::span<const core::Index> face_nodes,
                     core::Vector<core::real_t, 3> normal,
                     core::real_t face_area)
        : CsvTimeSeriesObserver(filepath, interval, {"mass_flow", "vol_flow"})
        , macro_(macro), face_nodes_(face_nodes.begin(), face_nodes.end())
        , normal_(normal), face_area_(face_area) {}

    explicit FlowRateObserver(const core::FlowRateConfig& cfg)
        : CsvTimeSeriesObserver(cfg.output_path, cfg.interval, {"mass_flow", "vol_flow"})
        , macro_(*cfg.macro), face_nodes_(cfg.node_list)
        , normal_(cfg.normal), face_area_(cfg.face_area) {}

    /// Factory constructor (matches IObserver ComponentFactory signature)
    explicit FlowRateObserver(const core::ObserverConfig& base)
        : FlowRateObserver(static_cast<const core::FlowRateConfig&>(base)) {}

protected:
    std::vector<core::real_t> compute(core::Index /*step*/, int /*parity*/) const override;

private:
    const domain::MacroView& macro_;
    std::vector<core::Index> face_nodes_;
    core::Vector<core::real_t, 3> normal_;
    core::real_t face_area_;
};

} // namespace opencal::observers
// -- Self-registration -------------------------------------------------
OPENCAL_REGISTER_PLAIN(opencal::core::IObserver, opencal::observers::FlowRateObserver,
                     (const opencal::core::ObserverConfig&), "FlowRate", flow_rate);
