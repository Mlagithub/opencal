#pragma once

#include <OpenCAL/observers/block_sampling.hpp>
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
 * The observer runs online (no post-processing needed).  每块各自累计、各自
 * 输出字段文件（文件名带块号），时间序列里的总量则是全归约后的值。
 */
class TimeAveragedField : public CsvTimeSeriesObserver {
public:
    TimeAveragedField() = default;

    ~TimeAveragedField() override { finalize(); }

    /// Two-phase init: extracts per-block views, start_step, interval,
    /// output_path from args.
    void configure_impl(const pipeline::ObserverFactoryArgs& args) override;

    void finalize() const;

    /// Number of samples taken so far.
    core::Index sample_count() const { return sample_count_; }

protected:
    std::vector<core::real_t> compute(core::Index step, int /*parity*/) const override;

private:
    /// 一块的累加器：只覆盖该块自有区的节点。
    struct BlockAccumulator {
        SampleTarget target;
        std::vector<core::real_t> mean_ux, mean_uy, mean_uz, mean_rho;
        std::vector<core::real_t> Ruu, Rvv, Rww, Ruv, Ruw, Rvw;
    };

    void allocate_accumulators();
    void write_mean_velocity() const;
    void write_reynolds_stress() const;
    void write_mean_density() const;

    /// 每块一个文件；单块时块号不进入文件名，避免改变既有输出布局。
    std::string block_file(std::size_t index, const char* name) const;

    mutable std::vector<BlockAccumulator> accumulators_;
    /// 采样时用它取当前步的宏观场；力矩表示没有常驻宏观场。
    const IObservationServices* services_ = nullptr;
    core::Index start_step_ = 0;
    std::string prefix_;

    mutable core::Index sample_count_ = 0;

    /// 单测要直接驱动统计核心：configure 需要整套装配，而这里要验证的只是公式。
    friend class TimeAveragedFieldTestAccess;
};

} // namespace opencal::observers
// ── Self-registration (default constructor + configure()) ──────────
OPENCAL_REGISTER_OBSERVER(opencal::core::IObserver, opencal::observers::TimeAveragedField,
                              "TimeAveragedField", time_averaged_field);
