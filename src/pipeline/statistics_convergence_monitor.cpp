#include <OpenCAL/pipeline/statistics_convergence_monitor.hpp>
#include <OpenCAL/communication/global_reduce.hpp>
#include <OpenCAL/io/logger.hpp>

namespace opencal::pipeline {

core::real_t StatisticsConvergenceMonitor::compute_energy() const {
    core::real_t sum = 0.0;
    core::real_t max_u = 0.0;
    core::Index max_idx = 0;

    for (core::Index idx : fluid_nodes_) {
        core::real_t ux = macro_.ux(idx);
        core::real_t uy = macro_.uy(idx);
        core::real_t uz = macro_.is_3d() ? macro_.uz(idx) : 0.0;
        sum += 0.5 * (ux*ux + uy*uy + uz*uz);

        core::real_t u_mag = std::sqrt(ux*ux + uy*uy + uz*uz);
        if (u_mag > max_u) {
            max_u = u_mag;
            max_idx = idx;
        }
    }

    // Sample macro values from fluid nodes + max velocity location
    core::Index N_fluid = static_cast<core::Index>(fluid_nodes_.size());
    if (!fluid_nodes_.empty()) {
        core::Index i0 = fluid_nodes_[0];
        core::Index im = fluid_nodes_[std::min<std::size_t>(fluid_nodes_.size() / 2, fluid_nodes_.size() - 1)];
        OPENCAL_TRACE("StatsConv: N_fluid=", static_cast<long long>(N_fluid),
                     " total_nodes=", static_cast<long long>(macro_.num_nodes()));
        OPENCAL_TRACE("StatsConv: sample[0 idx=", static_cast<long long>(i0),
                     "] rho=", static_cast<double>(macro_.rho(i0)),
                     " ux=", static_cast<double>(macro_.ux(i0)),
                     " uy=", static_cast<double>(macro_.uy(i0)),
                     " uz=", static_cast<double>(macro_.uz(i0)), ")");
        OPENCAL_TRACE("StatsConv: sample[mid idx=", static_cast<long long>(im),
                     "] rho=", static_cast<double>(macro_.rho(im)),
                     " ux=", static_cast<double>(macro_.ux(im)),
                     " uy=", static_cast<double>(macro_.uy(im)),
                     " uz=", static_cast<double>(macro_.uz(im)), ")");
        OPENCAL_TRACE("StatsConv: max|u| idx=", static_cast<long long>(max_idx),
                     " |u|=", static_cast<double>(max_u));
    }

    return sum / static_cast<core::real_t>(
        std::max<core::Index>(1, N_fluid));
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

    // 4. Check convergence — all ranks must agree (MPI allreduce)
    //    to prevent a single rank exiting early and deadlocking the
    //    remaining ranks waiting for its MPI messages.
    bool local_converged = (rel_std < tolerance_);
    // Unconverged rank contributes 1.0; converged rank contributes 0.0.
    // global_max returns > 0.0 iff any rank is still running.
    bool any_unconverged =
        (communication::global_max(local_converged ? 0.0 : 1.0) > 0.0);
    converged_ = !any_unconverged;
}

} // namespace opencal::pipeline
