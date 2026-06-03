#pragma once

#include <OpenCAL/lbm/observers/interface.hpp>
#include <OpenCAL/lbm/domain/field.hpp>
#include <fstream>
#include <string>

namespace opencal::lbm::observers {

/**
 * @brief Probes macroscopic values at a specific grid index and writes to a file.
 */
class PointProbe : public IObserver {
public:
    PointProbe(const domain::MacroField& macro, core::Index probe_idx, 
               core::Index interval, const std::string& filepath)
        : macro_(macro), probe_idx_(probe_idx), interval_(interval), out_(filepath) {
        if (out_.is_open()) {
            out_ << "Step,Density,VelocityX,VelocityY,VelocityZ\n";
        }
    }

    ~PointProbe() {
        if (out_.is_open()) {
            out_.close();
        }
    }

    void process(core::Index step) override {
        if (step % interval_ != 0) return;
        if (!out_.is_open()) return;

        out_ << step << ","
             << macro_.rho(probe_idx_) << ","
             << macro_.ux(probe_idx_) << ","
             << macro_.uy(probe_idx_) << ","
             << macro_.uz(probe_idx_) << "\n";
    }

private:
    const domain::MacroField& macro_;
    core::Index probe_idx_;
    core::Index interval_;
    std::ofstream out_;
};

} // namespace opencal::lbm::observers
