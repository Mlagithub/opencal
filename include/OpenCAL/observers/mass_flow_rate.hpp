#pragma once

#include <OpenCAL/observers/csv_time_series.hpp>
#include <OpenCAL/domain/field_view.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <vector>
#include <string>
#include <OpenCAL/core/interfaces/ObserverConfig.hpp>
#include <OpenCAL/core/component_factory.hpp>

namespace opencal::observers {

/**
 * @brief Monitors mass flow rate m_dot = integral(rho * u dot n) dA across a specified plane.
 *
 * Output CSV: Step, MassFlowRate
 */
class MassFlowRate : public CsvTimeSeriesObserver {
public:
    MassFlowRate(const domain::MacroView& macro,
                 const domain::FlagField& flag_field,
                 std::vector<core::Index> plane_nodes,
                 int normal_dir,
                 core::Index interval,
                 const std::string& filepath)
        : CsvTimeSeriesObserver(filepath, interval, {"MassFlowRate"}),
          macro_(macro), flag_field_(flag_field),
          plane_nodes_(std::move(plane_nodes)), normal_dir_(normal_dir)
    {}

    explicit MassFlowRate(const core::MassFlowRateConfig& cfg)
        : CsvTimeSeriesObserver(cfg.output_path, cfg.interval, {"MassFlowRate"}),
          macro_(*cfg.macro), flag_field_(*cfg.flag_field),
          plane_nodes_(cfg.node_list), normal_dir_(cfg.normal_dir)
    {}

    /// Factory constructor (matches IObserver ComponentFactory signature)
    explicit MassFlowRate(const core::ObserverConfig& base)
        : MassFlowRate(static_cast<const core::MassFlowRateConfig&>(base)) {}

protected:
    std::vector<core::real_t> compute(core::Index /*step*/, int /*parity*/) const override;

private:
    const domain::MacroView& macro_;
    const domain::FlagField& flag_field_;
    std::vector<core::Index> plane_nodes_;
    int normal_dir_;
};

} // namespace opencal::observers
// -- Self-registration -------------------------------------------------
OPENCAL_REGISTER_PLAIN(opencal::core::IObserver, opencal::observers::MassFlowRate,
                     (const opencal::core::ObserverConfig&), "MassFlowRate", mass_flow_rate);
