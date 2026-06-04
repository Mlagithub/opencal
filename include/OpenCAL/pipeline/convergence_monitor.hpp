#pragma once

#include <OpenCAL/core/interfaces/IObserver.hpp>
#include <OpenCAL/domain/field.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <cmath>
#include <vector>

namespace opencal::lbm::pipeline {

/**
 * @brief Periodic Observer that checks steady-state convergence of the
 *        macroscopic velocity field.
 *
 * Computes max |u^n - u^{n-1}| over all fluid nodes at the given interval.
 * Stability checks (NaN, negative density, Mach number) have been extracted
 * into the collision kernel (dynamics/relaxation/relaxation_kernel.hpp)
 * where rho and u are already in CPU registers — zero extra memory reads.
 *
 * Storage: maintains a full reference velocity field (prev_u_).
 * For 10^8 nodes this consumes ~2.4 GB.  The memory-efficient residue
 * accumulation alternative is documented in framework_design.md §6.5.
 */
template <typename Lattice>
class ConvergenceMonitor : public core::IObserver {
public:
    /**
     * @param macro       Macroscopic field.
     * @param interval    Check convergence every N steps.
     * @param tolerance   Max velocity difference threshold.
     */
    explicit ConvergenceMonitor(domain::MacroField& macro,
                                core::Index interval = 100,
                                core::real_t tolerance = 1e-6)
        : macro_(macro), interval_(interval), tolerance_(tolerance),
          converged_(false)
    {
        prev_u_.resize(macro_.num_nodes());
    }

    void process(core::Index step, int /*parity*/) const override {
        if (step % interval_ != 0) return;

        core::real_t max_diff = 0.0;

        for (core::Index i = 0; i < macro_.num_nodes(); ++i) {
            core::Vector<core::real_t, Lattice::D> current_u =
                macro_.template velocity<Lattice::D>(i);

            core::Vector<core::real_t, Lattice::D> diff_vec =
                current_u - prev_u_[i];
            core::real_t diff = diff_vec.norm();

            if (diff > max_diff) {
                max_diff = diff;
            }

            // Save for next comparison
            prev_u_[i] = current_u;
        }

        converged_ = (max_diff < tolerance_);
        last_max_diff_ = max_diff;
    }

    /// Whether the last check found the field converged.
    bool has_converged() const { return converged_; }

    /// The maximum velocity difference found in the last check.
    core::real_t last_max_diff() const { return last_max_diff_; }

    /// Interval at which convergence is checked.
    core::Index interval() const { return interval_; }

private:
    domain::MacroField& macro_;
    core::Index interval_;
    core::real_t tolerance_;
    mutable bool converged_;
    mutable core::real_t last_max_diff_ = 0.0;
    mutable std::vector<core::Vector<core::real_t, Lattice::D>> prev_u_;
};

} // namespace opencal::lbm::pipeline
