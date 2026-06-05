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
 * Uses a simple zero-crossing detection on the Cl signal over a sliding
 * window.  For each pair of consecutive Cl values with opposite signs,
 * the zero-crossing time is interpolated.  The average period T is then
 * St = D / (U_ref * T) where D is the characteristic length.
 *
 * The sliding window is W = window_size steps.  As data accumulates,
 * only the most recent W points are used.
 *
 * This is an online (streaming) estimator — no batch FFT needed.
 * Accuracy improves as more oscillation cycles are observed.
 */
class StrouhalNumber : public CsvTimeSeriesObserver {
public:
    /**
     * @param ref_length   Characteristic length D (cylinder diameter, in lu).
     * @param ref_velocity Reference velocity U_ref (inlet velocity, in lu).
     * @param interval     Evaluate St every N steps.
     * @param filepath     Output CSV.
     * @param window_size  Number of Cl data points in the sliding window.
     */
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

    // 自注册
    inline static const bool _registered = [] {
        return core::ComponentFactory<core::IObserver, const core::ObserverConfig&>::instance()
            .regist("StrouhalNumber", [](const core::ObserverConfig& base) {
                auto& cfg = static_cast<const core::StrouhalNumberConfig&>(base);
                return std::make_unique<StrouhalNumber>(cfg);
            });
    }();

    /// Feed a Cl value.  Called from a Cd/Cl observer or manually.
    void push_cl(core::real_t cl) {
        cl_history_.push_back(cl);
        if (cl_history_.size() > window_size_)
            cl_history_.erase(cl_history_.begin());
    }

protected:
    std::vector<core::real_t> compute(core::Index /*step*/, int /*parity*/) const override {
        if (cl_history_.size() < 4) return {0.0};

        // Find zero crossings
        std::vector<core::real_t> cross_times;
        for (size_t i = 1; i < cl_history_.size(); ++i) {
            core::real_t a = cl_history_[i - 1];
            core::real_t b = cl_history_[i];
            if (a * b < 0.0) {
                // Linear interpolation of zero-crossing time
                core::real_t frac = std::abs(a) / (std::abs(a) + std::abs(b));
                cross_times.push_back(static_cast<core::real_t>(i - 1) + frac);
            }
        }

        if (cross_times.size() < 2) return {0.0};

        // Average period T = 2 * mean(delta_t) (half-cycles → full cycles)
        core::real_t sum_dt = 0.0;
        for (size_t i = 1; i < cross_times.size(); ++i)
            sum_dt += cross_times[i] - cross_times[i - 1];
        core::real_t mean_half_period = sum_dt / static_cast<core::real_t>(cross_times.size() - 1);
        core::real_t period = 2.0 * mean_half_period;

        core::real_t St = (period > 0.0) ? ref_len_ / (ref_vel_ * period) : 0.0;
        return {St};
    }

private:
    core::real_t ref_len_, ref_vel_;
    core::Index window_size_;
    mutable std::vector<core::real_t> cl_history_;
};

} // namespace opencal::observers
