#pragma once

#include <OpenCAL/observers/csv_time_series.hpp>
#include <OpenCAL/observers/probe_geometry.hpp>
#include <OpenCAL/domain/macro_field_view.hpp>
#include <OpenCAL/pipeline/observation.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/core/config_utils.hpp>
#include <OpenCAL/core/registry.hpp>
#include <optional>
#include <vector>
#include <string>

namespace opencal::observers {

/**
 * @brief Samples macroscopic values along a grid-aligned segment.
 *
 * One CSV row per node and sample step, columns:
 * Step, X, Y, Z, rho, ux, uy, uz — the layout downstream profile extraction
 * reads.
 */
class LineProbe : public CsvTimeSeriesObserver {
public:
    LineProbe() = default;

    void configure_impl(const pipeline::ObserverFactoryArgs& args) override;

    core::Index num_line_nodes() const { return line_nodes_.size(); }

protected:
    /// Flat (rho, ux, uy) triples in line order.
    std::vector<core::real_t> compute(core::Index /*step*/, int /*parity*/) const override;

    void write_rows(core::Index step, int parity) const override;

private:
    std::optional<domain::MacroFieldView> macro_;
    /// 采样时用它取当前步的宏观场。力矩表示没有常驻宏观场，只有 services
    /// 能在每次调用时现算一份；装配层的 macro_field() 只对 PDF 有效。
    const IObservationServices* services_ = nullptr;
    std::vector<core::Index> line_nodes_;
};

} // namespace opencal::observers
// ── Self-registration (default constructor + configure()) ──────────
OPENCAL_REGISTER_OBSERVER(opencal::core::IObserver, opencal::observers::LineProbe,
                              "LineProbe", line_probe);
