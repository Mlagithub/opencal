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
        if (!args.sim.distributions.empty())
            macro_ = args.sim.distributions[0].macro_field();
    }

protected:
    std::vector<core::real_t> compute(core::Index /*step*/, int /*parity*/) const override;

private:
    std::optional<domain::MacroFieldView> macro_;
};

} // namespace opencal::observers
// ── Self-registration (default constructor + configure()) ──────────
OPENCAL_REGISTER_OBSERVER(opencal::core::IObserver, opencal::observers::Enstrophy,
                              "Enstrophy", enstrophy);
