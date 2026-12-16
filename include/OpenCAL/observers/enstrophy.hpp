#pragma once

#include <OpenCAL/observers/csv_time_series.hpp>
#include <OpenCAL/domain/macro_field_view.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/pipeline/observation.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/core/registry.hpp>
#include <optional>
#include <vector>
#include <string>
#include <cmath>

namespace opencal::observers {

/// Enstrophy 0.5 * sum |omega|^2 over interior nodes, in lattice units.
///
/// A single-layer field is treated as two-dimensional: its z derivatives are
/// zero, so only the out-of-plane vorticity contributes.
core::real_t enstrophy_of(const domain::MacroFieldView& macro);

/**
 * @brief Monitors total enstrophy E = 1/2 * integral(|omega|^2) dV.
 *
 * Output CSV: Step, Enstrophy
 */
class Enstrophy : public CsvTimeSeriesObserver {
public:
    Enstrophy() = default;

    void configure_impl(const pipeline::ObserverFactoryArgs& args) override
    {
        configure_csv(std::string(args.output_path), args.interval, {"Enstrophy"});
        services_ = &args.services;
        const auto& blk = args.sim.block();
        if (!blk.distributions.empty())
            macro_ = blk.distributions[0].macro_field();
        // 力矩表示下装配层没有宏观场，宏观能力由 services 提供。
        if (!macro_.has_value())
            macro_ = args.services.macro(0);
    }

protected:
    std::vector<core::real_t> compute(core::Index /*step*/, int /*parity*/) const override;

private:
    /// 力矩表示的宏观场每次采样现算，所以要就地刷新。
    mutable std::optional<domain::MacroFieldView> macro_;
    /// 采样时用它取当前步的宏观场；力矩表示没有常驻宏观场。
    const IObservationServices* services_ = nullptr;
};

} // namespace opencal::observers
// ── Self-registration (default constructor + configure()) ──────────
OPENCAL_REGISTER_OBSERVER(opencal::core::IObserver, opencal::observers::Enstrophy,
                              "Enstrophy", enstrophy);
