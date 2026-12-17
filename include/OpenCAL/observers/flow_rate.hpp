#pragma once

#include <OpenCAL/observers/block_sampling.hpp>
#include <OpenCAL/observers/csv_time_series.hpp>
#include <OpenCAL/observers/probe_geometry.hpp>
#include <OpenCAL/domain/macro_field_view.hpp>
#include <OpenCAL/pipeline/observation.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/core/config_utils.hpp>
#include <OpenCAL/core/registry.hpp>
#include <optional>

namespace opencal::observers {

/// Computes volumetric / mass flow rate through a grid-aligned plane.
///
/// The plane is perpendicular to `axis` at global index `pos`.  `face_area` is
/// the lattice area of one node face, so both flow rates stay in lattice units.
/// 平面跨块时每块各算一段，最后只做一次全局求和。
class FlowRateObserver : public CsvTimeSeriesObserver {
public:
    FlowRateObserver() = default;

    void configure_impl(const pipeline::ObserverFactoryArgs& args) override;

protected:
    std::vector<core::real_t> compute(core::Index /*step*/, int /*parity*/) const override;

private:
    std::vector<SampleTarget> targets_;
    /// 采样时用它取当前步的宏观场；力矩表示没有常驻宏观场，只有 services
    /// 能在每次调用时现算一份。
    const IObservationServices* services_ = nullptr;
    core::Vector<core::real_t, 3> normal_{1, 0, 0};
    core::real_t face_area_ = 1.0;
    /// 上一次「块缺视图」告警的步号：同一步内多个块只提示一次。
    mutable std::optional<core::Index> warned_step_ = std::nullopt;
};

} // namespace opencal::observers
// ── Self-registration (default constructor + configure()) ──────────
OPENCAL_REGISTER_OBSERVER(opencal::core::IObserver, opencal::observers::FlowRateObserver,
                              "FlowRate", flow_rate);
