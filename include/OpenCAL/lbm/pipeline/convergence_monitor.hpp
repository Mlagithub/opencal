#pragma once

#include <OpenCAL/lbm/domain/field.hpp>
#include <OpenCAL/lbm/core/types.hpp>
#include <OpenCAL/lbm/core/math/vector.hpp>
#include <cmath>
#include <vector>

namespace opencal::lbm::pipeline {

/**
 * @brief Monitors the steady-state convergence of the macroscopic velocity field for generic dimensions.
 */
template <typename Lattice>
class ConvergenceMonitor {
public:
    explicit ConvergenceMonitor(domain::MacroField& macro) : macro_(macro) {
        prev_u_.resize(macro_.num_nodes());
    }

    /**
     * @brief Check convergence against a tolerance and verify simulation stability.
     * @param tolerance The threshold below which the simulation is considered converged.
     * @param is_stable Out parameter indicating whether the simulation remains stable.
     * @return true if max velocity difference is below tolerance.
     */
    bool check(core::real_t tolerance, bool& is_stable) {
        core::real_t max_diff = 0.0;
        is_stable = true;
        
        for (core::Index i = 0; i < macro_.num_nodes(); ++i) {
            core::real_t rho = macro_.rho(i);
            core::Vector<core::real_t, Lattice::D> current_u = macro_.template velocity<Lattice::D>(i);
            
            // Safety check: verify no negative density or NaN values (Constraint D block-level guard)
            if (rho <= 0.0 || std::isnan(rho) || std::isnan(current_u.norm_sq())) {
                is_stable = false;
                return false;
            }

            core::Vector<core::real_t, Lattice::D> diff_vec = current_u - prev_u_[i];
            core::real_t diff = diff_vec.norm();
            
            if (diff > max_diff) {
                max_diff = diff;
            }

            // Save state for next step
            prev_u_[i] = current_u;
        }

        return max_diff < tolerance;
    }

private:
    domain::MacroField& macro_;
    std::vector<core::Vector<core::real_t, Lattice::D>> prev_u_;
};

} // namespace opencal::lbm::pipeline
