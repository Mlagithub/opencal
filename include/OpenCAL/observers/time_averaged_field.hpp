#pragma once

#include <OpenCAL/observers/observer_base.hpp>
#include <OpenCAL/domain/field_view.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>
#include <vector>
#include <string>
#include <fstream>
#include <cmath>
#include <OpenCAL/core/interfaces/ObserverConfig.hpp>
#include <OpenCAL/core/component_factory.hpp>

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
 *
 * Output files (written on destruction or manual finalize()):
 *   - prefix_mean_velocity.csv
 *   - prefix_reynolds_stress.csv
 *   - prefix_mean_density.csv
 */
class TimeAveragedField : public CsvTimeSeriesObserver {
public:
    TimeAveragedField(const domain::MacroView& macro,
                      core::Index interval,
                      core::Index start_step,
                      const std::string& filepath,
                      const std::string& prefix = "");

    explicit TimeAveragedField(const core::TimeAveragedFieldConfig& cfg);

    // self-registration
    inline static const bool _registered = [] {
        return core::ComponentFactory<core::IObserver, const core::ObserverConfig&>::instance()
            .regist("TimeAveragedField", [](const core::ObserverConfig& base) {
                auto& cfg = static_cast<const core::TimeAveragedFieldConfig&>(base);
                return std::make_unique<TimeAveragedField>(cfg);
            });
    }();

    ~TimeAveragedField() override {
        finalize();
    }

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

    const domain::MacroView& macro_;
    core::Index num_nodes_;
    core::Index start_step_;
    std::string prefix_;

    // Running means
    mutable std::vector<core::real_t> mean_ux_, mean_uy_, mean_uz_, mean_rho_;

    // Reynolds stress accumulators (M2)
    mutable std::vector<core::real_t> Ruu_, Rvv_, Rww_, Ruv_, Ruw_, Rvw_;

    mutable core::Index sample_count_ = 0;
};

} // namespace opencal::observers
