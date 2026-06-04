#pragma once

#include <OpenCAL/observers/observer_base.hpp>
#include <OpenCAL/domain/field.hpp>
#include <string>
#include <vector>

namespace opencal::lbm::observers {

/**
 * @brief Probes macroscopic values at a specific grid index and writes to CSV.
 *
 * Inherits CSV header, interval gating, and row formatting from
 * CsvTimeSeriesObserver.  The subclass only implements compute().
 */
class PointProbe : public CsvTimeSeriesObserver {
public:
    /**
     * @param macro      Macroscopic field (read-only).
     * @param probe_idx  Flat index of the probe location.
     * @param interval   Sample every N steps.
     * @param filepath   Output CSV path.
     */
    PointProbe(const domain::MacroField& macro, core::Index probe_idx,
               core::Index interval, const std::string& filepath)
        : CsvTimeSeriesObserver(filepath, interval,
                                {"Density", "VelocityX", "VelocityY", "VelocityZ"}),
          macro_(macro), probe_idx_(probe_idx)
    {}

protected:
    std::vector<core::real_t> compute(core::Index /*step*/, int /*parity*/) const override {
        return {
            macro_.rho(probe_idx_),
            macro_.ux(probe_idx_),
            macro_.uy(probe_idx_),
            macro_.uz(probe_idx_)
        };
    }

private:
    const domain::MacroField& macro_;
    core::Index probe_idx_;
};

} // namespace opencal::lbm::observers
