#pragma once

#include <OpenCAL/observers/csv_time_series.hpp>
#include <OpenCAL/domain/macro_field_view.hpp>
#include <OpenCAL/pipeline/observation.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/core/config_utils.hpp>
#include <OpenCAL/core/registry.hpp>
#include <optional>
#include <string>
#include <vector>

namespace opencal::observers {

/**
 * @brief Probes macroscopic values at a single grid node and writes to CSV.
 *
 * The node is addressed either by lattice coordinates (`x`, `y`, `z`) or by the
 * raw `probe_idx`.  Both forms are validated at configuration time: probing a
 * node that does not exist cannot be detected during the run without producing
 * a meaningless series.
 */
class PointProbe : public CsvTimeSeriesObserver {
public:
    PointProbe() = default;

    void configure_impl(const pipeline::ObserverFactoryArgs& args) override;

    core::Index probe_index() const { return probe_idx_; }

protected:
    std::vector<core::real_t> compute(core::Index /*step*/, int /*parity*/) const override;

private:
    /// 力矩表示的宏观场每次采样现算，所以要就地刷新。
    mutable std::optional<domain::MacroFieldView> macro_;
    /// 采样时用它取当前步的宏观场；力矩表示没有常驻宏观场。
    const IObservationServices* services_ = nullptr;
    core::Index probe_idx_ = 0;
};

} // namespace opencal::observers

// ── Self-registration (default constructor + configure()) ──────────
OPENCAL_REGISTER_OBSERVER(opencal::core::IObserver, opencal::observers::PointProbe,
                              "PointProbe", point_probe);
