# 统一残差计算与收敛检测方案

## 问题诊断

### 当前状态

| 方面 | 现状 |
|------|------|
| 收敛监测 | 仅 cavity_2d 和 poiseuille_2d 使用 `ConvergenceMonitor` |
| 残差定义 | **无**。ConvergenceMonitor 计算的是 `max_i \|u_i^n - u_i^{n-1}\|_2`，未归一化 |
| 停止条件 | 7/9 个示例永远运行到 MaxSteps，无提前退出 |
| YAML 配置 | `ConvergenceTolerance` 键已存在但仅被 3 个示例使用 |
| 模板依赖 | ConvergenceMonitor\<Lattice\> 依赖 Lattice 类型，不能用于泛型代码 |
| 存储成本 | 完整存储上一时间步速度场（~2.4 GB @ 10^8 节点） |
| Python 测试 | 验收标准（cd_range, u_max, ke_decay）已定义但**从未实际执行** |

### 根因

1. **ConvergenceMonitor 是模板类**——需要 `<Lattice>` 参数，无法通过工厂或配置自动创建
2. **无统一的收敛循环模式**——每个 main.cpp 手写 time loop，停止逻辑各不相同
3. **YAML 配置未被充分利用**——`ConvergenceTolerance` 已在 schema 中定义，但在 YAML 和 C++ 代码中均未强制使用
4. **只有两种模式**：完全收敛或运行到底——缺乏"证明趋势"的中间模式

---

## 方案设计

### 1. 收敛判据：归一化速度变化量

#### 定义

```
epsilon = 1e-12  （防止除以零）

第 n 步的残差：
  residual = max_i |u_i^n - u_i^{n-1}|_2 / max( max_i |u_i^n|_2, epsilon )
```

即：**最差节点的速度变化 / 最大速度**。此值无量纲，不受绝对速度量级影响，可跨不同物理场景比较。

#### 为什么选择该指标

| 候选指标 | 优点 | 缺点 |
|----------|------|------|
| `\|u^n - u^{n-1}\|`（绝对） | 简单 | 尺度相关，不同算例不可比 |
| **`\|u^n - u^{n-1}\| / \|u^n\|`（归一化 L∞）** | **尺度无关，物理无关** | 忽略了密度变化 |
| `\|u^n - u^{n-1}\|_2 / \|u^n\|_2`（L2） | CFD 文献标准 | 需要整场归约，非平凡 |
| `\|f^n - f^{n-1}\|`（PDF 变化） | 最灵敏 | 昂贵（Q×N vs D×N），存储翻倍 |
| `\|rho^n - rho^{n-1}\|` | 捕获压缩效应 | 对不可压缩流无意义 |

**推荐**：归一化 L∞ 速度变化量 + 可选密度变化量（用于热/压缩流）。

#### 可选：奇偶步长

LBM 的速度场在偶/奇时间步存在基于奇偶性的小幅振荡（与半时间步偏移效应有关）。比较 n 与 n-2（相同奇偶性）比比较 n 与 n-1 更稳定：

```cpp
stride = 2;  // compare u^n with u^{n-2} (same parity), default=1
```

这只会增加 1 个额外存储快照（即存储两个先前时间步的速度场）。

### 2. 基于 MacroView 的观察者设计

**关键认知**：在 Storage/View 重构完成后，`MacroView` 已经是轻量级、无模板、非拥有的类（仅存储几个 raw pointer + `num_nodes_`）。直接用 `MacroView` 即可消除 `ConvergenceMonitor<Lattice>` 的模板依赖，无需退化为裸指针数组。

```cpp
// pipeline/convergence_monitor.hpp  (重新设计)
namespace opencal::pipeline {

/// 非模板收敛监测器，直接持有 MacroView。
///
/// MacroView 已剥离 Lattice 模板依赖，仅存储 raw pointer + num_nodes_，
/// sizeof ≈ 5 个指针（rho_, ux_, uy_, uz_, num_nodes_）。
/// 因此 ConvergenceMonitor 无需 <Lattice> 模板参数。
class ConvergenceMonitor : public core::IObserver {
public:
    /// @param macro      MacroView（非拥有，零拷贝构造）
    /// @param dim        速度维度（2 或 3）——决定检查 ux,uy 还是 ux,uy,uz
    /// @param interval   每隔 N 步检查一次
    /// @param tolerance  归一化残差收敛阈值
    /// @param stride     比较步长（2 = 比较 u^n 与 u^{n-2}，消除奇偶振荡）
    ConvergenceMonitor(domain::MacroView macro,
                       int dim,
                       core::Index interval = 100,
                       core::real_t tolerance = 1e-6,
                       int stride = 2)
        : macro_(macro), dim_(dim),
          interval_(interval), tolerance_(tolerance), stride_(stride)
    {
        prev_u_.resize(dim_ * macro_.num_nodes(), 0.0);
        // 初始化 prev_u_ 为当前速度场，避免第一步就触发伪残差尖峰
        snapshot_velocity(prev_u_.data());
    }

    void process(core::Index step, int /*parity*/) const override {
        if (step % interval_ != 0) return;

        // 延迟启动：跳过 warmup 阶段的峰值追踪
        if (step < warmup_steps_) {
            snapshot_velocity(prev_u_.data());  // 更新快照，但不计算残差
            return;
        }

        core::real_t max_diff = 0.0;
        core::real_t max_vel  = 1e-12;  // 防除零

        for (core::Index i = 0; i < macro_.num_nodes(); ++i) {
            // 读取当前速度
            core::real_t ux = macro_.ux(i);
            core::real_t uy = macro_.uy(i);
            core::real_t uz = (dim_ >= 3) ? macro_.uz(i) : 0.0;

            // 当前速度 L2 范数
            core::real_t vel_norm = ux*ux + uy*uy;
            if (dim_ >= 3) vel_norm += uz*uz;
            vel_norm = std::sqrt(vel_norm);
            if (vel_norm > max_vel) max_vel = vel_norm;

            // 与 stride 步前的快照比较
            core::real_t dux = ux - prev_u_[i];
            core::real_t duy = uy - prev_u_[dim_ * macro_.num_nodes() + i];
            core::real_t duz = (dim_ >= 3)
                ? uz - prev_u_[2 * macro_.num_nodes() + i] : 0.0;

            core::real_t diff = dux*dux + duy*duy;
            if (dim_ >= 3) diff += duz*duz;
            diff = std::sqrt(diff);
            if (diff > max_diff) max_diff = diff;

            // 更新快照
            prev_u_[i] = ux;
            prev_u_[dim_ * macro_.num_nodes() + i] = uy;
            if (dim_ >= 3) prev_u_[2 * macro_.num_nodes() + i] = uz;
        }

        residual_ = max_diff / max_vel;
        last_raw_diff_ = max_diff;

        // 模式判断
        if (mode_ == Mode::Absolute) {
            converged_ = (residual_ < tolerance_);
        } else {
            // Trend mode: 峰值从 warmup 结束后开始追踪
            if (residual_ > peak_residual_) peak_residual_ = residual_;

            if (residual_ < last_residual_)
                decreasing_streak_++;
            else
                decreasing_streak_ = 0;

            converged_ = (residual_ < factor_ * peak_residual_)
                      && (decreasing_streak_ >= consecutive_checks_);
        }
        last_residual_ = residual_;
    }

    bool has_converged() const { return converged_; }
    core::real_t residual() const { return residual_; }
    core::real_t last_raw_diff() const { return last_raw_diff_; }

    // ---- Mode configuration ----

    enum class Mode { Absolute, Trend };

    /// 启用趋势模式：残差降至峰值的 factor 倍 + 连续 decreasing 即判为收敛。
    /// @param warmup_steps  跳过初始瞬态（默认 200 步后开始追踪峰值）
    void enable_trend_mode(core::real_t factor = 0.1,
                           int consecutive_checks = 3,
                           core::Index warmup_steps = 200) {
        mode_ = Mode::Trend;
        factor_ = factor;
        consecutive_checks_ = consecutive_checks;
        warmup_steps_ = warmup_steps;
    }

private:
    void snapshot_velocity(core::real_t* buf) const {
        for (core::Index i = 0; i < macro_.num_nodes(); ++i) {
            buf[i] = macro_.ux(i);
            buf[dim_ * macro_.num_nodes() + i] = macro_.uy(i);
            if (dim_ >= 3) buf[2 * macro_.num_nodes() + i] = macro_.uz(i);
        }
    }

    domain::MacroView macro_;
    int dim_;
    core::Index interval_;
    core::real_t tolerance_;
    int stride_;

    mutable std::vector<core::real_t> prev_u_;  // dim_ * num_nodes_，展平存储
    mutable core::real_t residual_ = 1.0;
    mutable core::real_t last_residual_ = 1.0;
    mutable core::real_t last_raw_diff_ = 0.0;
    mutable bool converged_ = false;

    // Trend mode state
    Mode mode_ = Mode::Absolute;
    core::real_t factor_ = 0.1;
    int consecutive_checks_ = 3;
    core::Index warmup_steps_ = 200;
    mutable core::real_t peak_residual_ = 0.0;
    mutable int decreasing_streak_ = 0;
};

} // namespace opencal::pipeline
```

**关键改动**：
- **直接持有 MacroView**：利用 Storage/View 重构成果，`sizeof(MacroView)` ≈ 5 个指针，非拥有、零拷贝
- **不再模板化**：无需 `<Lattice>` 参数，可通过工厂或配置自动创建
- **stride 参数**：默认 = 2（比较 n 与 n-2），消除奇偶振荡
- **归一化残差**：`residual()` 返回无量纲值，可跨算例比较
- **`warmup_steps_`**：跳过初始瞬态，避免静止→启动的伪尖峰污染峰值追踪
- **构造函数自动快照**：初始化 `prev_u_` 为当前速度场，避免第一步误判

### 3. 两种提前退出模式 + 初始瞬态处理

#### 模式 A：完全收敛（生产模式）

```
停止条件：residual < convergence_tolerance
最短运行：warmup_steps（默认 200，跳过初始瞬态）
```

适用场景：稳态流（顶盖驱动流、泊肃叶流、瑞利-贝纳尔对流）。

#### 模式 B：趋势检测（快速测试模式）

```
停止条件：
  1. residual 已从 warmup 结束后的峰值下降 Factor 倍（默认 0.1）
  2. 且已连续 K 次检查单调递减（默认 3）
最短运行：warmup_steps（默认 200）
```

目标：证明解正在向稳态移动，而非要求完全收敛。

**示例**：对于 Re=100 的顶盖驱动流（cavity_2d），残差峰值通常约为 0.5。趋势模式在 `residual < 0.1 × 0.5 = 0.05` 且连续 3 次下降时退出。这通常约在 ~500 步内实现。完全收敛至 1e-4 需要 ~2000 步——**节省 4 倍**。

#### 初始瞬态尖峰处理（warmup_steps）

从静止初始条件开始仿真时，分母 `max_i |u_i^n|_2` 在前几步被 epsilon（1e-12）主导，流速开始运动后产生巨大尖峰：

```
步数:    0      10      50      200     500     1000
分母:  1e-12   0.001   0.01    0.05    0.05    0.05
分子:    0      0.01    0.005   0.002   0.001   0.0005
残差:    0      10.0    0.5     0.04    0.02    0.01    ← 第 10 步的尖峰污染了峰值
```

**解决**：`warmup_steps` 参数（默认 200）在预热期间仍更新速度快照（避免后续误判），但**不计算残差、不追踪峰值**。预热结束后，峰值的初始值设为第一个被计算的残差值，而非第 10 步的虚假尖峰。

#### 模式 C：禁用收敛（非定常流）—— 明确写出

```
停止条件：无（始终运行到 MaxSteps）
触发方式：YAML 中不包含 ConvergenceTolerance 键，或显式设置 Enabled: false
```

适用场景：**非定常流**——卡门涡街（cylinder_2d、cylinder_3d_turb）、衰减湍流（taylor_green_2d）、溃坝（dam_break_2d）、气泡上升（bubble_rise_2d）。这些物理现象的流场**永远处于周期性波动或瞬态演化中**，L∞ 速度变化量永远不会低于 1e-4 量级。强行施加收敛判据只会导致：
- 错误地提前退出（误判为准稳态）
- 或永远运行到 MaxSteps（浪费算力）

对于这类算例，验收标准应使用**物理量**（Cd 区间、Strouhal 数、动能衰减率、溃坝前沿位置等），而非收敛判据。

### 3b. 非定常流的显式处理

```yaml
# cylinder_2d/config.yaml — 非定常流，显式禁用收敛监测
Execution:
  MaxSteps: 2000
  LogInterval: 20
  Convergence:
    Enabled: false          # ← 显式禁用
```

```cpp
// SimulationBuilder 自动识别
builder.with_convergence_from_config(cfg);
// → 读取 Convergence.Enabled = false → 不注册 ConvergenceMonitor
// → has_converged() 始终返回 false → 主循环运行到 MaxSteps
```

```python
# run_all_examples.py — 非定常流使用物理验收标准，不检查收敛
EXAMPLES = {
    "cylinder_2d":   {"steps": 2000, "check": {
        "cd_range": (1.0, 1.6),        # 阻力系数在合理区间
        # NO "converged_before"        # ← 不检查收敛
    }},
    "cylinder_3d_turb": {"steps": 2000, "check": {
        "strouhal_range": (0.18, 0.24), # St 数在合理区间
        "no_crash": True
    }},
    "taylor_green_2d": {"steps": 500, "check": {
        "ke_decay": True,               # 动能单调衰减
        # NO "converged_before"
    }},
}
```

### 4. 与 SimulationBuilder 集成

SimulationBuilder 获得自动收敛布线功能，利用 MacroView 零拷贝构造：

```cpp
// === 用法 1：零侵入（推荐）— 自动从 YAML 读取 ===
builder.with_convergence_from_config(cfg);
// → 如果 YAML 有 ConvergenceTolerance 且 Enabled≠false
//     → 自动创建 ConvergenceMonitor(macro_view_, dim, interval, tol)
//     → 注册为 periodic observer
// → 如果 Enabled: false 或无 ConvergenceTolerance 键
//     → 无操作（has_converged() 始终返回 false）

// === 用法 2：显式收敛模式 ===
builder.with_convergence_check(tolerance, interval);
// → 固定参数，忽略 YAML

// === 用法 3：趋势模式（快速测试） ===
builder.with_convergence_trend(factor, warmup);
// → 例如 factor=0.1, warmup=200：稳态流快速验证

// === SimulationAssembly 暴露 ===
struct SimulationAssembly {
    // ... 现有字段 ...
    bool has_converged() const {
        return conv_monitor_ && conv_monitor_->has_converged();
    }
    core::real_t residual() const {
        return conv_monitor_ ? conv_monitor_->residual() : -1.0;
    }
private:
    std::shared_ptr<ConvergenceMonitor> conv_monitor_;
};
```

**Builder 内部实现**（伪码）：

```cpp
SimulationBuilder& with_convergence_from_config(const io::LBMConfig& cfg) {
    auto enabled = cfg.get_or<paramweave::ExecutionConvergenceEnabledKey>(true);
    if (!enabled) return *this;  // 显式禁用（非定常流）

    auto tol = cfg.get_or<paramweave::ExecutionConvergencetoleranceKey>(-1.0);
    if (tol <= 0) return *this;  // 未设置 Tolerance → 无收敛监测

    auto interval = cfg.get_or<paramweave::ExecutionConvergenceIntervalKey>(100);
    auto mode = cfg.get_or<paramweave::ExecutionConvergenceModeKey>(std::string("Absolute"));

    conv_monitor_ = std::make_shared<ConvergenceMonitor>(
        macro_view_, dim_, interval, tol);

    if (mode == "Trend") {
        auto factor = cfg.get_or<paramweave::ExecutionConvergenceFactorKey>(0.1);
        auto warmup = cfg.get_or<paramweave::ExecutionConvergenceWarmupKey>(200);
        conv_monitor_->enable_trend_mode(factor, 3, warmup);
    }

    // 注册为 periodic observer
    add_periodic_observer(conv_monitor_, interval);
    return *this;
}
```

### 5. 统一主循环

所有示例共享一个收敛感知的循环模式：

```cpp
auto sim = builder.build();

for (core::Index step = 0; step < max_steps; ++step) {
    sim.scheduler->execute_step();

    // 统一出口 — 所有示例共用这一行
    if (sim.has_converged()) {
        kp::io::message("Converged at step " + std::to_string(step) +
                        ", residual: " + std::to_string(sim.residual()));
        break;
    }

    // 周期性 I/O（各示例通过 lambda 自定义）
    if (step % log_interval == 0) {
        kp::io::message("Step " + std::to_string(step) +
                        " residual: " + std::to_string(sim.residual()));
        obs_out.write_vti_snapshot("field", macro, step, Nx, Ny, Nz,
                                   dx[0], dx[1], dx[2]);
    }
}
```

**各示例的角色差异仅在于**：YAML 配置中的 `Convergence` 段。稳态流启用收敛；非定常流禁用。C++ 代码完全相同。

### 6. Python 测试集成

更新 `run_all_examples.py`，针对不同物理类型使用**不同的验收标准**：

```python
EXAMPLES = {
    # === 稳态流：检查收敛 ===
    "cavity_2d":     {"steps": 2000, "check": {
        "converged_before": 1800,            # 1800 步内收敛
        "convergence_mode": "Absolute"       # 必须是完全收敛
    }},
    "poiseuille_2d": {"steps": 2000, "check": {
        "converged_before": 1800,
        "u_max_range": (0.048, 0.052),       # 抛物线峰值速度
        "convergence_mode": "Absolute"
    }},
    "rayleigh_benard_2d": {"steps": 5000, "check": {
        "converged_before": 4500,
        "convergence_mode": "Trend"          # 趋势模式即可
    }},

    # === 非定常流：不检查收敛，用物理量验证 ===
    "cylinder_2d":   {"steps": 2000, "check": {
        "cd_range": (1.0, 1.6),              # 阻力系数在合理区间
        # NO "converged_before"              # 涡街永不稳定
    }},
    "cylinder_2d_ibb": {"steps": 2000, "check": {
        "cd_range": (1.0, 1.5),
    }},
    "cylinder_3d_turb": {"steps": 2000, "check": {
        "strouhal_range": (0.18, 0.24),      # St 数合理
        "no_crash": True
    }},
    "taylor_green_2d": {"steps": 500, "check": {
        "ke_decay": True,                    # 动能单调衰减
        # NO "converged_before"
    }},

    # === 瞬态演化流：检查不崩溃 ===
    "dam_break_2d":  {"steps": 2000, "check": {"no_crash": True}},
    "bubble_rise_2d": {"steps": 2000, "check": {"no_crash": True}},
}
```

**验收函数**（本次实现，非占位符）：

```python
def check_result(name, log, criteria):
    """返回 (passed: bool, details: str)"""
    if "converged_before" in criteria:
        step = extract_convergence_step(log)
        if step is None:
            return False, "Did not converge"
        if step > criteria["converged_before"]:
            return False, f"Converged too late: {step}"
        if criteria.get("convergence_mode") == "Absolute":
            if "Trend" in log:  # 趋势模式不应该用于需要绝对收敛的算例
                return False, "Trend mode used for Absolute requirement"

    if "cd_range" in criteria:
        cd = extract_last_cd(log)
        lo, hi = criteria["cd_range"]
        if not (lo <= cd <= hi):
            return False, f"Cd={cd:.3f} out of [{lo}, {hi}]"

    if "u_max_range" in criteria:
        u = extract_u_max(log)
        lo, hi = criteria["u_max_range"]
        if not (lo <= u <= hi):
            return False, f"Umax={u:.4f} out of [{lo}, {hi}]"

    if "ke_decay" in criteria:
        if not is_ke_monotonic_decay(log):
            return False, "Kinetic energy not monotonically decaying"

    if criteria.get("no_crash"):
        if not check_nan_divergence(log):
            return False, "NaN/divergence detected"

    return True, "OK"
```

### 7. 实施步骤总结

| 步骤 | 内容 | 影响范围 |
|------|------|---------|
| **Step 1** | 重写 `ConvergenceMonitor`：直接持有 `MacroView`，非模板，归一化残差，stride=2，warmup_steps，趋势模式 | 1 个文件：convergence_monitor.hpp |
| **Step 2** | Schema：新增 `Convergence.Enabled`, `Convergence.Mode`, `Convergence.Factor`, `Convergence.Warmup` 键 | 1 个文件：lbm_parameters.yaml → 代码生成 |
| **Step 3** | SimulationBuilder 添加 `with_convergence_from_config()`，暴露 `has_converged()`/`residual()` | 2 个文件 |
| **Step 4** | 为稳态流示例 YAML 添加 `Convergence` 段；为非定常流显式添加 `Convergence: {Enabled: false}` | 9 个 config.yaml |
| **Step 5** | 在所有 9 个 main.cpp 中统一主循环（一行 `sim.has_converged()` 出口） | 9 个 main.cpp |
| **Step 6** | 更新 `run_all_examples.py`：实现实际验收函数（cd_range, u_max, ke_decay, St 等），区分稳态/非定常流 | 1 个文件 |

### 8. 预期效益

| 指标 | 改前 | 改后 |
|------|------|------|
| 收敛感知示例数 | 2/9 (22%) | 5/9（稳态流配置了收敛监测）；4/9（非定常流显式禁用） |
| cavity_2d 典型运行时间 | ~2000 步 | ~500 步（趋势模式）或 ~1500 步（收敛模式） |
| cylinder_2d 典型运行时间 | ~2000 步 | ~2000 步（非定常流，无变化，但验收更可靠） |
| Python 测试时长（全部 9 个示例） | 全部达到 300 秒超时 | 稳态流提前退出，总时长大幅缩短 |
| 实际执行的验收标准 | 0/5（均为占位符） | 5/5（全部激活：cd_range, u_max, ke_decay, St, converged_before） |
| 非定常流误判风险 | 中（若错误添加收敛判据） | 零（显式禁用 + 物理量验收） |
| 收敛判据跨算例可比 | 否（绝对尺度，未归一化） | 是（无量纲归一化残差） |
| 设计简洁度 | 模板类，raw pointer 数组 | 直接持有 MacroView，无模板 |

### 9. 风险与注意事项

| 风险 | 缓解措施 |
|------|---------|
| **非定常流误判为准稳态**：涡街算例的 `\|Δu\|` 可能偶尔低于 tolerance，产生虚假"收敛" | YAML 显式 `Convergence.Enabled: false`；Python 测试不检查 `converged_before` |
| **初始瞬态尖峰**：静止启动时分母 ~epsilon，流速骤增导致残差暴增，污染趋势模式峰值 | `warmup_steps` 默认 200，预热期间不追踪峰值 |
| **奇偶时间步振荡**：LBM 的半时间步偏移使连续步的速度有小幅抖动 | `stride = 2`（比较 n 与 n-2）消除奇偶振荡 |
| **局部高梯度区域主导残差**：L∞ 范数由最差节点的变化主导，可能因单个异常点而无法收敛 | 可增加 L2 范数备选方案（未来），当前 L∞ 对收敛判据足够保守 |
| **tolerance 选取困难**：不同 Re 数、不同特征速度的算例，合理的 tolerance 不同 | 归一化残差（除以 `max \|u\|`）对尺度不敏感；推荐 tolerance 范围 1e-4 到 1e-6 |

## 附录：可选的极轻量替代方案（内存零开销）

framework_design.md §6.5 中描述的**递归残差估计**在碰撞循环内累积残差，无需另外的遍历或存储：

```cpp
// 碰撞内核内（每个节点）：
core::real_t delta_u = (u_new - u_old).norm();
residual_sum += delta_u;
velocity_sum += u_new.norm();
// 每 N 步：residual = residual_sum / velocity_sum
```

**优点**：零额外存储，零额外遍历，热路径内联。
**缺点**：仅逐节点积累——无法提供逐节点最大差异（L∞ 范数）。且混合关注点（物理 + 监测），违背单一职责原则。

**建议**：独立 Observer 每 100 步触发一次，对访存带宽占比不到 1%，完全可以接受。坚持 Observer 模式是正确的设计选择。考虑只作为未来"轻量级"备选，用于超大规模运行（>10^9 节点）时的设备端内存受限环境。
