#pragma once

#include <OpenCAL/observers/csv_time_series.hpp>
#include <OpenCAL/domain/field_view.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/pipeline/observer_factory_registry.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/core/component_factory.hpp>
#include <vector>
#include <string>
#include <fstream>
#include <cmath>

namespace opencal::observers {

/**
 * @brief Time-averaged field observer for RANS statistics.
 *
 * Accumulates first and second moments of velocity and density over
 * a user-specified averaging window, producing the following statistics:
 *
 *   - Mean velocity:           u_bar_alpha = <u_alpha>
 *   - Mean density:            rho_bar   = <rho>
 *   - Reynolds stresses:       R_{alpha beta} = <u'_alpha u'_beta>
 *   - Turbulent kinetic energy: k = (1/2) R_{alpha alpha}
 *   - Mean pressure:           p_bar = cs^2 rho_bar
 *
 * The observer runs online (no post-processing needed).
 */
class TimeAveragedField : public CsvTimeSeriesObserver {
public:
    TimeAveragedField() = default;

    /// Legacy constructor — kept for backward compatibility.
    TimeAveragedField(const domain::MacroView& macro,
                      core::Index interval,
                      core::Index start_step,
                      const std::string& filepath,
                      const std::string& prefix = "");

    ~TimeAveragedField() override { finalize(); }

    /// Two-phase init: extracts macro, start_step, interval, output_path from args.
    void configure(const pipeline::ObserverFactoryArgs& args) override;

    void finalize() const;

    /// Number of samples taken so far.
    core::Index sample_count() const { return sample_count_; }

protected:
    std::vector<core::real_t> compute(core::Index step, int /*parity*/) const override;

private:
    void allocate_accumulators();
    void write_mean_velocity() const;
    void write_reynolds_stress() const;
    void write_mean_density() const;

    const domain::MacroView* macro_ = nullptr;
    core::Index num_nodes_ = 0;
    core::Index start_step_ = 0;
    std::string prefix_;

    // Running means
    mutable std::vector<core::real_t> mean_ux_, mean_uy_, mean_uz_, mean_rho_;

    // Reynolds stress accumulators (M2)
    mutable std::vector<core::real_t> Ruu_, Rvv_, Rww_, Ruv_, Ruw_, Rvw_;

    mutable core::Index sample_count_ = 0;
};

} // namespace opencal::observers
// ── Self-registration (default constructor + configure()) ──────────
OPENCAL_REGISTER_OBSERVER(opencal::core::IObserver, opencal::observers::TimeAveragedField,
                              "TimeAveragedField", time_averaged_field);
