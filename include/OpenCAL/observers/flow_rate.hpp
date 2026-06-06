#pragma once

#include <OpenCAL/observers/observer_base.hpp>
#include <OpenCAL/domain/field_view.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <span>
#include <OpenCAL/core/interfaces/ObserverConfig.hpp>
#include <OpenCAL/core/component_factory.hpp>

namespace opencal::observers {

/// Computes volumetric / mass flow rate on a designated plane.
/// Sums rho * (u dot n) * dA over face nodes at inlet / outlet planes.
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

    // 自注册
    inline static const bool _registered = [] {
        return core::ComponentFactory<core::IObserver, const core::ObserverConfig&>::instance()
            .regist("FlowRate", [](const core::ObserverConfig& base) {
                auto& cfg = static_cast<const core::FlowRateConfig&>(base);
                return std::make_unique<FlowRateObserver>(cfg);
            });
    }();

protected:
    std::vector<core::real_t> compute(core::Index /*step*/, int /*parity*/) const override {
        core::real_t mass_flow = 0.0, vol_flow = 0.0;
        for (auto idx : face_nodes_) {
            core::real_t rho = macro_.rho(idx);
            core::Vector<core::real_t, 3> u = macro_.template velocity<3>(idx);
            core::real_t un = u[0]*normal_[0] + u[1]*normal_[1] + u[2]*normal_[2];
            mass_flow += rho * un * face_area_;
            vol_flow += un * face_area_;
        }
        return {mass_flow, vol_flow};
    }

private:
    const domain::MacroView& macro_;
    std::vector<core::Index> face_nodes_;
    core::Vector<core::real_t, 3> normal_;
    core::real_t face_area_;
};

} // namespace opencal::observers
