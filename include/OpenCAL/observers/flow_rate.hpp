#pragma once

#include <OpenCAL/assembly/observer_factory_args.hpp>
#include <OpenCAL/assembly/simulation_assembly.hpp>
#include <OpenCAL/core/config.hpp>
#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/domain/macro_field_view.hpp>
#include <OpenCAL/observers/block_sampling.hpp>
#include <OpenCAL/observers/csv_time_series.hpp>
#include <OpenCAL/observers/probe_geometry.hpp>

#include <optional>

namespace opencal::observers
{

    /// Computes volumetric / mass flow rate through a grid-aligned plane.
    ///
    /// The plane is perpendicular to `axis` at global index `pos`.  `face_area` is
    /// the lattice area of one node face, so both flow rates stay in lattice units.
    /// 平面跨块时每块各算一段，最后只做一次全局求和。
    class FlowRateObserver : public CsvTimeSeriesObserver
    {
      public:
        FlowRateObserver() = default;

        void configure_impl(const pipeline::ObserverFactoryArgs &args) override;

        /// 程序化配置：直接给定采样目标、平面法向与面面积，跳过装配阶段。
        void configure_direct(std::vector<SampleTarget> targets,
                              core::Vector<core::real_t, 3> normal = {1, 0, 0},
                              core::real_t face_area = 1.0);

      protected:
        std::vector<core::real_t> compute(core::Index /*step*/, int /*parity*/) const override;

      private:
        std::vector<SampleTarget> targets_;
        core::Vector<core::real_t, 3> normal_{1, 0, 0};
        core::real_t face_area_ = 1.0;
        /// 上一次「块缺视图」告警的步号：同一步内多个块只提示一次。
        mutable std::optional<core::Index> warned_step_ = std::nullopt;
    };

} // namespace opencal::observers
// ── Self-registration (default constructor + configure()) ──────────
OPENCAL_REGISTER_OBSERVER(opencal::core::IObserver, opencal::observers::FlowRateObserver,
                          "FlowRate", flow_rate);
