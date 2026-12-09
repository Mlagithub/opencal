#pragma once

#include <OpenCAL/observers/csv_time_series.hpp>
#include <OpenCAL/domain/macro_field_view.hpp>
#include <OpenCAL/pipeline/observer_factory_args.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/core/registry.hpp>
#include <optional>
#include <vector>
#include <string>
#include <sstream>

namespace opencal::observers {

/**
 * @brief Samples macroscopic values along a line of grid points.
 *
 * Writes a CSV with columns: Step, Idx0_rho, Idx0_ux, Idx0_uy, Idx1_rho, ...
 */
class LineProbe : public CsvTimeSeriesObserver {
public:
    LineProbe() = default;

    void configure_impl(const pipeline::ObserverFactoryArgs& args) override
    {
        // line_nodes_ must be populated externally before configure() is called
        configure_csv(std::string(args.output_path), args.interval,
                      build_columns(line_nodes_.size()), false);
        if (!args.sim.distributions.empty())
            macro_ = args.sim.distributions[0].macro_field();
    }

protected:
    std::vector<core::real_t> compute(core::Index /*step*/, int /*parity*/) const override;

private:
    static std::vector<std::string> build_columns(size_t n);

    std::optional<domain::MacroFieldView> macro_;
    std::vector<core::Index> line_nodes_;
};

} // namespace opencal::observers
// ── Self-registration (default constructor + configure()) ──────────
OPENCAL_REGISTER_OBSERVER(opencal::core::IObserver, opencal::observers::LineProbe,
                              "LineProbe", line_probe);
