#include <OpenCAL/observers/strouhal_number.hpp>

namespace opencal::observers {

void StrouhalNumber::push_cl(core::real_t cl) {
    cl_history_.push_back(cl);
    if (cl_history_.size() > window_size_)
        cl_history_.erase(cl_history_.begin());
}

std::vector<core::real_t> StrouhalNumber::compute(core::Index /*step*/, int /*parity*/) const {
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

    // Average period T = 2 * mean(delta_t) (half-cycles -> full cycles)
    core::real_t sum_dt = 0.0;
    for (size_t i = 1; i < cross_times.size(); ++i)
        sum_dt += cross_times[i] - cross_times[i - 1];
    core::real_t mean_half_period = sum_dt / static_cast<core::real_t>(cross_times.size() - 1);
    core::real_t period = 2.0 * mean_half_period;

    core::real_t St = (period > 0.0) ? ref_len_ / (ref_vel_ * period) : 0.0;
    return {St};
}

} // namespace opencal::observers
