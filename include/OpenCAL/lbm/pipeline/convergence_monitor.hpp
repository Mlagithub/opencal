#pragma once

#include <OpenCAL/lbm/domain/field.hpp>
#include <OpenCAL/lbm/core/types.hpp>
#include <cmath>
#include <vector>

namespace opencal::lbm::pipeline {

/**
 * @brief Monitors the steady-state convergence of the macroscopic velocity field.
 */
class ConvergenceMonitor {
public:
    explicit ConvergenceMonitor(domain::MacroField& macro) : macro_(macro) {
        prev_ux_.resize(macro_.num_nodes(), 0.0);
        prev_uy_.resize(macro_.num_nodes(), 0.0);
    }

    /**
     * @brief Check convergence against a tolerance.
     * @return true if max velocity difference is below tolerance.
     */
    bool check(core::real_t tolerance) {
        core::real_t max_diff = 0.0;
        
        for (core::Index i = 0; i < macro_.num_nodes(); ++i) {
            core::real_t dux = macro_.ux(i) - prev_ux_[i];
            core::real_t duy = macro_.uy(i) - prev_uy_[i];
            core::real_t diff = std::sqrt(dux*dux + duy*duy);
            
            if (diff > max_diff) {
                max_diff = diff;
            }

            // Save state for next step
            prev_ux_[i] = macro_.ux(i);
            prev_uy_[i] = macro_.uy(i);
        }

        return max_diff < tolerance;
    }

private:
    domain::MacroField& macro_;
    std::vector<core::real_t> prev_ux_;
    std::vector<core::real_t> prev_uy_;
};

} // namespace opencal::lbm::pipeline
