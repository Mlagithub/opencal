#pragma once

#include <OpenCAL/observers/observer_base.hpp>
#include <OpenCAL/core/types.hpp>
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>
#include <OpenCAL/core/interfaces/ObserverConfig.hpp>
#include <OpenCAL/core/component_factory.hpp>

namespace opencal::observers {

/**
 * @brief Estimates the Strouhal number from lift coefficient time series.
 *
 * Uses zero-crossing detection on the Cl signal over a sliding window.
 */
class StrouhalNumber : public CsvTimeSeriesObserver {
public:
    StrouhalNumber(core::real_t ref_length, core::real_t ref_velocity,
                   core::Index interval, const std::string& filepath,
                   core::Index window_size = 500)
        : CsvTimeSeriesObserver(filepath, interval, {"StrouhalNumber"}),
          ref_len_(ref_length), ref_vel_(ref_velocity),
          window_size_(window_size)
    {}

    explicit StrouhalNumber(const core::StrouhalNumberConfig& cfg)
        : CsvTimeSeriesObserver(cfg.output_path, cfg.interval, {"StrouhalNumber"}),
          ref_len_(cfg.ref_length), ref_vel_(cfg.ref_vel),
          window_size_(cfg.window_size)
    {}

    // self-registration
    inline static const bool _registered = [] {
        return core::ComponentFactory<core::IObserver, const core::ObserverConfig&>::instance()
            .regist("StrouhalNumber", [](const core::ObserverConfig& base) {
                auto& cfg = static_cast<const core::StrouhalNumberConfig&>(base);
                return std::make_unique<StrouhalNumber>(cfg);
            });
    }();

    /// Feed a Cl value.
    void push_cl(core::real_t cl);

protected:
    std::vector<core::real_t> compute(core::Index /*step*/, int /*parity*/) const override;

private:
    core::real_t ref_len_, ref_vel_;
    core::Index window_size_;
    mutable std::vector<core::real_t> cl_history_;
};

} // namespace opencal::observers
