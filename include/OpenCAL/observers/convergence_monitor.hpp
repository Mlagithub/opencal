#pragma once
// ============================================================================
//  convergence_monitor.hpp — steady-state residual of the macro velocity
// ============================================================================
//
//  Representation-neutral: the monitor pulls one fresh MacroFieldView per block
//  from caller-supplied samples, so the same implementation serves the PDF and
//  moment schemes.
//
//  Residual definition (relative L2 change of the velocity vector):
//
//    R_L2 = sqrt( Σ |u^n - u^{n-k}|² / Σ |u^n|² )
//
//  summed over the sampled (fluid) nodes of every block this rank owns.  The
//  comparison uses the previous check, whose stride is a multiple of the
//  two-layer update parity.  A max-norm variant is computed in the same pass
//  and reported as a diagnostic:
//
//    R_Linf = max |u^n - u^{n-k}| / max( max |u^n|, ε )
//
//  Both are unitless and scale-independent.  Two convergence modes:
//    Absolute — R_L2 < tolerance
//    Trend    — R_L2 dropped to factor × peak for consecutive checks

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/macro_field_view.hpp>
#include <OpenCAL/observers/observer_base.hpp>

#include <cstddef>
#include <fstream>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace opencal::observers {

/// 一块在本步的宏观采样输入。
///
/// 分解把同一个物理场拆到多块、多 rank 上，所以「收敛残差」必须按块累加再
/// 归约：拿单独一块代表全局会把其他块的贡献丢掉。视图指向模拟的活动缓冲区，
/// 只在本次采样内有效，不能跨步保存。
struct MacroSample {
    /// 本块本步的宏观场；返回 nullopt 表示该块拿不到场，本次采样作废。
    std::function<std::optional<domain::MacroFieldView>()> view;
    /// 本块参与统计的本地下标；空表示整个视图。
    std::vector<core::Index> nodes;
};

class ConvergenceMonitor : public ObserverBase {
public:
    enum class Mode { Absolute, Trend };

    /// @param samples   每块的宏观场入口与本块采样节点
    /// @param interval  Check convergence every N steps
    /// @param tolerance Normalized L2 residual threshold for convergence
    ConvergenceMonitor(std::vector<MacroSample> samples,
                       core::Index interval = 100,
                       core::real_t tolerance = 1e-6)
        : ObserverBase(interval), samples_(std::move(samples)),
          tolerance_(tolerance)
    {
    }

    void process(core::Index step, int /*parity*/) const override;

    // ---- Queries ----

    /// Whether the last check found the field converged.
    bool has_converged() const { return converged_; }

    /// Whether numerical blowup (NaN, Inf, or velocity > 100) was detected.
    bool has_diverged() const { return diverged_; }

    /// Normalized L2 residual from the last check (unitless).
    core::real_t residual() const { return residual_; }

    /// Normalized max-norm residual from the last check (diagnostic).
    core::real_t residual_linf() const { return residual_linf_; }

    /// Absolute max velocity difference from the last check.
    core::real_t last_raw_diff() const { return last_raw_diff_; }

    // ---- Mode configuration ----

    /// Enable trend detection mode.
    /// @param factor   Exit when residual < factor × peak (e.g., 0.1 = 90% decay)
    /// @param consecutive_checks  Number of consecutive decreases required
    /// @param warmup_steps  Steps to skip before tracking residual
    void enable_trend_mode(core::real_t factor = 0.1,
                           int consecutive_checks = 3,
                           core::Index warmup_steps = 200) {
        mode_ = Mode::Trend;
        factor_ = factor;
        consecutive_checks_ = consecutive_checks;
        warmup_steps_ = warmup_steps;
    }

    /// Set the warmup step count (even in Absolute mode, initial transients
    /// should be skipped).
    void set_warmup_steps(core::Index steps) { warmup_steps_ = steps; }

    /// Enable CSV output: "Step,ResidualL2,ResidualLinf,MaxVelocity".
    void set_csv_output(const std::string& path);

private:
    /// 取本步所有块的宏观场；任一块拿不到就返回空（局部和不能代表全局）。
    std::optional<std::vector<domain::MacroFieldView>> sample_views() const;

    /// 本块参与统计的节点数：空表表示整个视图。
    static std::size_t sampled_count(const MacroSample& sample,
                                     const domain::MacroFieldView& view);

    std::vector<MacroSample> samples_;
    core::real_t tolerance_;

    mutable std::vector<core::real_t> prev_u_;   // 3 * sampled nodes, flat
    mutable core::real_t residual_ = 1.0;
    mutable core::real_t residual_linf_ = 1.0;
    mutable core::real_t last_residual_ = 1.0;
    mutable core::real_t last_raw_diff_ = 0.0;
    mutable bool converged_ = false;
    mutable bool diverged_ = false;

    // Trend mode state
    Mode mode_ = Mode::Absolute;
    core::real_t factor_ = 0.1;
    int consecutive_checks_ = 3;
    core::Index warmup_steps_ = 200;
    mutable core::real_t peak_residual_ = 0.0;
    mutable int below_streak_ = 0;

    // CSV output (optional)
    mutable std::ofstream csv_file_;
};

} // namespace opencal::observers
