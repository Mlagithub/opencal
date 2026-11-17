#pragma once

#include <OpenCAL/observers/csv_time_series.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/pipeline/observer_factory_registry.hpp>
#include <OpenCAL/core/component_factory.hpp>
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>

namespace opencal::observers {

/**
 * @brief Estimates the Strouhal number from lift coefficient time series.
 *
 * Uses zero-crossing detection on the Cl signal over a sliding window.
 */
class StrouhalNumber : public CsvTimeSeriesObserver {
public:
    StrouhalNumber() = default;

    /// Legacy constructor — kept for backward compatibility.
    StrouhalNumber(core::real_t ref_length, core::real_t ref_velocity,
                   core::Index interval, const std::string& filepath,
                   core::Index window_size = 500)
        : CsvTimeSeriesObserver(filepath, interval, {"StrouhalNumber"}),
          ref_len_(ref_length), ref_vel_(ref_velocity),
          window_size_(window_size)
    {}

    void configure(const pipeline::ObserverFactoryArgs& args) override
    {
        configure_csv(std::string(args.output_path), args.interval, {"StrouhalNumber"});
        ref_len_ = static_cast<core::real_t>(
            core::get_val_or<double>(args.config, "ref_length", 1.0));
        ref_vel_ = static_cast<core::real_t>(
            core::get_val_or<double>(args.config, "ref_vel", 1.0));
        window_size_ = static_cast<core::Index>(
            core::get_val_or<int64_t>(args.config, "window_size", int64_t(500)));
    }

    /// Feed a Cl value.
    void push_cl(core::real_t cl);

protected:
    std::vector<core::real_t> compute(core::Index /*step*/, int /*parity*/) const override;

private:
    core::real_t ref_len_ = 1.0;
    core::real_t ref_vel_ = 1.0;
    core::Index window_size_ = 500;
    mutable std::vector<core::real_t> cl_history_;
};

} // namespace opencal::observers
// ── Self-registration (default constructor + configure()) ──────────
OPENCAL_REGISTER_OBSERVER(opencal::core::IObserver, opencal::observers::StrouhalNumber,
                              "StrouhalNumber", strouhal_number);
