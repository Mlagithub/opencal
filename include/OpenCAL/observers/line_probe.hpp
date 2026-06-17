#pragma once

#include <OpenCAL/observers/csv_time_series.hpp>
#include <OpenCAL/domain/field_view.hpp>
#include <OpenCAL/pipeline/observer_factory_registry.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/core/component_factory.hpp>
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

    /// Legacy constructor — kept for backward compatibility.
    LineProbe(const domain::MacroView& macro,
              std::vector<core::Index> line_nodes,
              core::Index interval,
              const std::string& filepath)
        : CsvTimeSeriesObserver(filepath, interval, build_columns(line_nodes.size()), false),
          macro_(&macro), line_nodes_(std::move(line_nodes))
    {}

    void configure(const pipeline::ObserverFactoryArgs& args) override
    {
        // line_nodes_ must be populated externally before configure() is called
        configure_csv(std::string(args.output_path), args.interval,
                      build_columns(line_nodes_.size()), false);
        if (!args.sim.distributions.empty() && args.sim.distributions[0].macro_view)
            macro_ = &*args.sim.distributions[0].macro_view;
    }

protected:
    std::vector<core::real_t> compute(core::Index /*step*/, int /*parity*/) const override;

private:
    static std::vector<std::string> build_columns(size_t n);

    const domain::MacroView* macro_ = nullptr;
    std::vector<core::Index> line_nodes_;
};

} // namespace opencal::observers
// ── Self-registration (default constructor + configure()) ──────────
OPENCAL_REGISTER_OBSERVER(opencal::core::IObserver, opencal::observers::LineProbe,
                              "LineProbe", line_probe);
