#pragma once

#include <OpenCAL/observers/csv_time_series.hpp>
#include <OpenCAL/domain/macro_field_view.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/pipeline/observation.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/core/registry.hpp>
#include <optional>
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

    ~TimeAveragedField() override { finalize(); }

    /// Two-phase init: extracts macro, start_step, interval, output_path from args.
    void configure_impl(const pipeline::ObserverFactoryArgs& args) override;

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

    /// 力矩表示的宏观场每次采样现算，所以要就地刷新。
    mutable std::optional<domain::MacroFieldView> macro_;
    /// 采样时用它取当前步的宏观场；力矩表示没有常驻宏观场。
    const IObservationServices* services_ = nullptr;
    core::Index num_nodes_ = 0;
    core::Index start_step_ = 0;
    std::string prefix_;

    // Running means
    mutable std::vector<core::real_t> mean_ux_, mean_uy_, mean_uz_, mean_rho_;

    // Reynolds stress accumulators (M2)
    mutable std::vector<core::real_t> Ruu_, Rvv_, Rww_, Ruv_, Ruw_, Rvw_;

    mutable core::Index sample_count_ = 0;

    /// 单测要直接驱动统计核心：configure 需要整套装配，而这里要验证的只是公式。
    friend class TimeAveragedFieldTestAccess;
};

} // namespace opencal::observers
// ── Self-registration (default constructor + configure()) ──────────
OPENCAL_REGISTER_OBSERVER(opencal::core::IObserver, opencal::observers::TimeAveragedField,
                              "TimeAveragedField", time_averaged_field);
