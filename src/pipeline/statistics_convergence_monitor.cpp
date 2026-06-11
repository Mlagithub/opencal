#include <OpenCAL/pipeline/statistics_convergence_monitor.hpp>
#include <OpenCAL/io/logger.hpp>

namespace opencal::pipeline {

core::real_t StatisticsConvergenceMonitor::compute_energy() const {
    core::real_t sum = 0.0;
    for (core::Index idx : fluid_nodes_) {
        core::real_t ux = macro_.ux(idx);
        core::real_t uy = macro_.uy(idx);
        core::real_t uz = macro_.is_3d() ? macro_.uz(idx) : 0.0;
        sum += 0.5 * (ux*ux + uy*uy + uz*uz);
    }
    return sum / static_cast<core::real_t>(
        std::max<core::Index>(1, static_cast<core::Index>(fluid_nodes_.size())));
}

void StatisticsConvergenceMonitor::process(core::Index step, int /*parity*/) const {
    if (step % interval_ != 0) return;

    // 1. Compute current spatially-averaged kinetic energy
    core::real_t E = compute_energy();

    // 2. Push into sliding window
    window_.push_back(E);
    if (window_.size() > static_cast<size_t>(window_size_))
        window_.pop_front();

    // Not enough samples yet
    if (window_.size() < 2) {
        OPENCAL_INFO("StatsConverge step=", static_cast<long long>(step),
                     "  E=", static_cast<double>(E),
                     "  (collecting samples ", window_.size(), "/", window_size_, ")");
        return;
    }

    // 3. Compute mean and standard deviation
    core::real_t sum = 0.0;
    for (auto v : window_) sum += v;
    core::real_t mean = sum / static_cast<core::real_t>(static_cast<core::Index>(window_.size()));

    core::real_t var_sum = 0.0;
    for (auto v : window_) {
        core::real_t d = v - mean;
        var_sum += d * d;
    }
    core::real_t stddev = std::sqrt(var_sum / static_cast<core::real_t>(static_cast<core::Index>(window_.size())));
    core::real_t rel_std = (mean > 1e-30) ? (stddev / mean) : 1.0;

    mean_energy_ = mean;
    rel_std_ = rel_std;

    OPENCAL_INFO("StatsConverge step=", static_cast<long long>(step),
                 "  E=", static_cast<double>(E),
                 "  mean=", static_cast<double>(mean),
                 "  σ/E=", static_cast<double>(rel_std),
                 "  threshold=", static_cast<double>(tolerance_));

    if (csv_file_.is_open()) {
        csv_file_ << step << "," << static_cast<double>(E)
                  << "," << static_cast<double>(mean)
                  << "," << static_cast<double>(rel_std) << "\n";
        csv_file_.flush();
    }

    // 4. Check convergence
    converged_ = (rel_std < tolerance_);
}

} // namespace opencal::pipeline
