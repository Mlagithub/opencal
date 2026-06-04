#pragma once

#include <OpenCAL/observers/observer_base.hpp>
#include <OpenCAL/domain/field.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/constants.hpp>
#include <vector>
#include <string>

namespace opencal::lbm::observers {

/**
 * @brief Monitors total kinetic energy E_k = ½ ∫ ρ|u|² dV.
 *
 * Kinetic energy is a critical health diagnostic for LBM simulations:
 *   - Gradual decay / steady-state plateau → normal operation
 *   - Sudden exponential growth → divergence precursor
 *   - Non-physical oscillations → boundary condition mismatch
 *
 * The computation iterates over ALL nodes (not just fluid) to detect
 * spurious kinetic energy in boundary/solid nodes.  Sampling every
 * 100 steps adds negligible overhead (< 0.1% of total runtime).
 *
 * Output CSV columns: Step, KineticEnergy
 */
class KineticEnergy : public CsvTimeSeriesObserver {
public:
    /**
     * @param macro     Macroscopic field (read-only).
     * @param interval  Sample every N steps.
     * @param filepath  Output CSV path.
     */
    KineticEnergy(const domain::MacroField& macro,
                  core::Index interval,
                  const std::string& filepath)
        : CsvTimeSeriesObserver(filepath, interval, {"KineticEnergy"}),
          macro_(macro)
    {}

protected:
    std::vector<core::real_t> compute(core::Index /*step*/, int /*parity*/) const override {
        core::real_t ek = 0.0;

        for (core::Index i = 0; i < macro_.num_nodes(); ++i) {
            core::real_t rho = macro_.rho(i);
            core::real_t ux = macro_.ux(i);
            core::real_t uy = macro_.uy(i);
            core::real_t uz = macro_.uz(i);

            ek += 0.5 * rho * (ux * ux + uy * uy + uz * uz);
        }

        return {ek};
    }

private:
    const domain::MacroField& macro_;
};

} // namespace opencal::lbm::observers
