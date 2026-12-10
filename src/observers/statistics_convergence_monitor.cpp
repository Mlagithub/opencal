#include <OpenCAL/observers/statistics_convergence_monitor.hpp>

#include <OpenCAL/communication/global_reduce.hpp>
#include <OpenCAL/io/logger.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>

namespace opencal::observers {

void StatisticsConvergenceMonitor::process(core::Index step, int /*parity*/) const {
    // Mirrors should_execute: interval samples, plus early samples until the
    // sliding window is full.
    const bool window_full =
        window_.size() >= static_cast<std::size_t>(window_size_);
    if ((interval_ == 0 || step % interval_ != 0) && window_full)
        return;

    const auto view = source_ ? source_() : std::nullopt;
    if (!view)
        return;

    // 1. Local kinetic-energy sum and node count.  Each rank contributes its
    //    own subdomain; an empty list means "all nodes in the view".
    core::real_t local_sum = 0.0;
    const std::size_t count = fluid_nodes_.empty()
                                  ? static_cast<std::size_t>(view->num_nodes())
                                  : fluid_nodes_.size();
    for (std::size_t i = 0; i < count; ++i) {
        const core::Index idx = fluid_nodes_.empty()
                                    ? static_cast<core::Index>(i)
                                    : fluid_nodes_[i];
        const core::real_t ux = view->ux(idx);
        const core::real_t uy = view->uy(idx);
        const core::real_t uz = view->uz(idx);
        local_sum += 0.5 * (ux * ux + uy * uy + uz * uz);
    }

    // 2. Global reduction: aggregate raw energy sum and fluid count.
    const core::real_t g_sum = communication::global_sum(local_sum);
    const core::real_t g_count = communication::global_sum(
        static_cast<core::real_t>(count));
    const core::real_t E = g_sum / std::max(g_count, core::real_t{1});

    // 3. Sliding window
    window_.push_back(E);
    if (window_.size() > static_cast<std::size_t>(window_size_))
        window_.pop_front();

    if (window_.size() < 2) {
        OPENCAL_INFO("StatsConverge step=", static_cast<long long>(step),
                     "  E=", static_cast<double>(E),
                     "  (collecting samples ", window_.size(), "/", window_size_, ")");
        return;
    }

    // 4. Mean and relative standard deviation
    core::real_t sum = 0.0;
    for (core::real_t v : window_)
        sum += v;
    const core::real_t mean =
        sum / static_cast<core::real_t>(static_cast<core::Index>(window_.size()));

    core::real_t var_sum = 0.0;
    for (core::real_t v : window_) {
        const core::real_t d = v - mean;
        var_sum += d * d;
    }
    const core::real_t stddev = std::sqrt(
        var_sum / static_cast<core::real_t>(static_cast<core::Index>(window_.size())));
    const core::real_t rel_std = (mean > 1e-30) ? (stddev / mean) : 1.0;

    mean_energy_ = mean;
    rel_std_ = rel_std;

    OPENCAL_INFO("StatsConverge step=", static_cast<long long>(step),
                 "  E=", static_cast<double>(E),
                 "  mean=", static_cast<double>(mean),
                 "  σ/E=", static_cast<double>(rel_std),
                 "  threshold=", static_cast<double>(tolerance_));

    if (csv_file_.is_open()) {
        csv_file_ << step << "," << static_cast<double>(E) << ","
                  << static_cast<double>(mean) << ","
                  << static_cast<double>(rel_std) << "\n";
        csv_file_.flush();
    }

    // No verdict during the initial transient: samples collected there only
    // fill the window, they cannot declare stationarity.
    if (step > warmup_steps_)
        converged_ = (rel_std < tolerance_);
    else
        converged_ = false;
}

} // namespace opencal::observers
