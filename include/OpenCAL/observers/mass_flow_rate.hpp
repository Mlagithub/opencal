#pragma once

#include <OpenCAL/observers/block_sampling.hpp>
#include <OpenCAL/observers/csv_time_series.hpp>
#include <OpenCAL/observers/probe_geometry.hpp>
#include <OpenCAL/domain/macro_field_view.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/core/config_utils.hpp>
#include <OpenCAL/pipeline/observation.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/core/registry.hpp>
#include <optional>
#include <vector>
#include <string>

namespace opencal::observers {

/// Mass flow through a grid-aligned plane, counting fluid nodes only.
///
/// `normal_dir` names the velocity component that crosses the plane and is
/// also the plane axis; `plane_pos` selects the global index along that axis.
/// 平面跨块时每块统计自己那部分流体节点，最后只做一次全局求和。
class MassFlowRate : public CsvTimeSeriesObserver {
public:
    MassFlowRate() = default;

    void configure_impl(const pipeline::ObserverFactoryArgs& args) override;

protected:
    std::vector<core::real_t> compute(core::Index /*step*/, int /*parity*/) const override;

private:
    std::vector<SampleTarget> targets_;
    /// 采样时用它取当前步的宏观场；力矩表示没有常驻宏观场。
    const IObservationServices* services_ = nullptr;
    int normal_dir_ = 0;
};

} // namespace opencal::observers
// ── Self-registration (default constructor + configure()) ──────────
OPENCAL_REGISTER_OBSERVER(opencal::core::IObserver, opencal::observers::MassFlowRate,
                              "MassFlowRate", mass_flow_rate);
