# Re=3900 三维圆柱绕流 LES 开发方案（CpuOmp）

> 状态: 开发中 — 2026-06-15
> 目标: 用 CpuOmp + WALE LES 正确模拟 Re=3900 亚临界圆柱绕流
> 验证标准: Cd ≈ 0.98 ± 0.05, St ≈ 0.21 ± 0.01, L_r/D ≈ 1.5 ± 0.2
> 关联文档:
>   - [turbulence_development_plan.md](turbulence_development_plan.md) — 湍流模型全貌
>   - [cylinder_3d_turb.yaml](../examples/configs/cylinder_3d_turb.yaml) — 现有 CUDA 示例
>   - [framework_design.md](framework_design.md) — §3.4 SGS、§6.8 收敛检测
>   - [theory_manual/04_Relaxation_Models.md](theory_manual/04_Relaxation_Models.md) — 碰撞算子

---

## 一、物理问题分析

### 1.1 流态特征

Re = 3900 属于**亚临界区**（Re_c ≈ 47 < Re < ~2×10⁵），物理特征：

```
来流 → [层流边界层] → [层流分离 ~80°] → [自由剪切层] → [转捩] → [三维湍流尾迹]
                                              │
                                         Kelvin-Helmholtz 不稳定性
                                              │
                                         Mode A/B 三维不稳定性
```

| 物理量 | 文献值 | 说明 |
|--------|--------|------|
| 平均阻力系数 Cd | 0.98 ± 0.05 | Norberg (2003) 实验汇总 |
| 斯特劳哈尔数 St | 0.208 ± 0.005 | f D / U_∞ |
| 回流区长度 L_r/D | 1.4–1.6 | Parnaudeau et al. (2008) |
| 分离角 θ_sep | ~88° | 从前驻点计 |
| 升力脉动 Cl_rms | 0.1–0.2 | 展向平均后 |
| 展向相关长度 Λ_z/D | ~1.2–1.5 | Mansy et al. (1994) |

### 1.2 层流分离 + 剪切层转捩 = WALE 的理想场景

柱体表面边界层在分离前保持**层流**（Re=3900 下从前驻点到 ~80° 的逆压梯度不足以触发旁路转捩）。Smagorinsky 在层流边界层中会产生非物理 ν_t，等效于人为降低 Re 并推迟分离。**WALE 在层流区自动 ν_t → 0**，在近壁区正确恢复 y³ 渐近行为——这正是圆柱绕流 LES 的首选 SGS 模型。

| 模型 | 层流边界层 ν_t | 近壁行为 | 驻点行为 | 对分离的影响 |
|------|:---:|:---:|:---:|:---:|
| Smagorinsky | 非零（需壁面函数修正） | ∝ y⁰（错误） | 有非物理值 | 推迟分离 |
| WALE | → 0（自动） | ∝ y³（正确） | 接近于零 | 基本不影响 |
| Dynamic Smag. | 可自适应但需展向平均 | 依赖实现 | 可能有负值 | 待验证 |

---

## 二、当前状态

### 2.1 已具备的能力（✅ 可直接使用）

| 组件 | 文件 | 说明 |
|------|------|------|
| WALE SGS 模型 | `dynamics/sgs/wale.hpp` | C_w=0.35 (YAML 可配置)，物理公式完整 |
| SGS 装饰器 | `dynamics/sgs/sgs_decorator.hpp` | τ_eff = τ₀ + 3ν_t，含稳定性钳位 |
| IsothermalFlowModel | `physics/isothermal_flow.hpp` | 读取 `Sgs: "Wale"` + `WaleCw: 0.35` → 创建 WaleDynamics |
| CPU OpenMP 后端 | `backend/cpu_omp.hpp` | `Backend: "CpuOmp"` |
| 速度入口 (VelocityInlet) | NEE / Zou-He / Regularized / Equilibrium | 多种格式可选 |
| 对流出口 (ConvectiveOutflow) | `boundaries/.../convective_outflow.hpp` | 无反射出口 |
| 无滑移壁面 (BounceBack) | `boundaries/wall/bounce_back.hpp` | 圆柱表面 |
| 周期性边界 (Periodic) | `boundaries/periodic/periodic.hpp` | 展向边界 |
| 力系数观测器 | `observers/force_coefficients.hpp` | 在线输出 Cd, Cl, Cs ✅ 已完全连线 |
| Strouhal 数观测器 | `observers/strouhal_number.hpp` | 零交叉法在线计算 St |
| 时间平均场 | `observers/time_averaged_field.hpp` | ⟨u⟩, 雷诺应力, k |
| 动能/拟涡能监控 | `observers/kinetic_energy.hpp` + `enstrophy.hpp` | 全局诊断 |
| 统计收敛检测 | `pipeline/statistics_convergence_monitor.hpp` | σ(E)/Ē < tol |
| D3Q27 格子描述符 | `core/lattice/D3Q27.hpp` | 格子定义完整 ✅ |
| D3Q27 IsothermalFlow 注册 | `physics/isothermal_flow.hpp` | **已注册** ✅ — ModelRegistrar<D3Q27> 已添加 |
| YAML observer 参数解析 | `simulation.cpp` | flow_dir, ref_area, ref_velocity, start_step 等已连线 ✅ |

### 2.2 需要修改/新增的部分

| 任务 | 优先级 | 状态 |
|------|:---:|:---:|
| **SGS 常数 YAML 连线** | 🔴 P0 | ✅ 已完成 — `WaleCw` 从 YAML 读取并注入 WaleDynamics |
| **D3Q27 注册 IsothermalFlowModel** | 🔴 P0 | ✅ 已完成 — ModelRegistrar<D3Q27> 已添加 |
| **ForceCoefficients 观测器连线** | 🔴 P0 | ✅ 已完成 — 从 YAML 读取 flow_dir/ref_area/ref_velocity，收集边界节点，创建观测器 |
| **CpuOmp 配置** | 🔴 P0 | ✅ 已完成 — `cylinder_3d_wale_cpu.yaml` 已创建 |
| **展向扰动** | 🟡 P1 | ⏸️ 推迟 — 先观察流场是否自然出现三维结构 |
| **网格无关性验证脚本** | 🟡 P1 | ✅ 已完成 — `tools/cylinder_grid_study.py` |
| **验证后处理工具** | 🟢 P2 | ✅ 已完成 — `tools/validate_cylinder.py` |

---

## 三、关键设计决策

### 3.1 格子选择：D3Q19 vs D3Q27

| 属性 | D3Q19 | D3Q27 |
|------|-------|-------|
| 方向数 Q | 19 | 27 |
| 内存占用比 | 1× | ~1.4× |
| 计算量比 | 1× | ~1.4× |
| 伽利略不变性 | 在 Ma < 0.1 可接受 | 更好 |
| 高波数耗散 | 较强 | 较弱（利于解析小尺度） |
| 亚格子应力张量表示 | 6 个独立分量 | 6 个独立分量（一致） |
| 推荐场景 | 壁面湍流 DNS, 层流 | **欠解析 LES，含剪切层分离** |

**选择 D3Q27**。圆柱绕流涉及分离剪切层的失稳和三维转捩——D3Q19 在欠解析的高波数区域会产生较强的数值耗散，可能人为阻尼三维不稳定性。D3Q27 的高波数表现更好，额外 40% 的成本可接受。

> ⚠️ **前置条件**：`IsothermalFlowModel` 当前仅注册了 `D2Q9` 和 `D3Q19`，缺少 `D3Q27`。Task 1 中需要新增一行 `ModelRegistrar<IsothermalFlowModel<core::lattice::D3Q27>>` 才能使用 D3Q27。同时 YAML 必须显式指定 `Lattice: "D3Q27"`，否则 `detect_lattice()` 会从 3D 几何自动回退到 D3Q19。

### 3.2 展向边界条件与跨度

展向必须使用**周期性边界**（z 向足够长以解相关）。

**最小跨度:** L_z/D = π（~3.14）。这是捕捉 Mode A 不稳定性的最低要求。
**推荐跨度:** L_z/D = 4。保证展向两点相关在 L_z/2 处趋于零，统计更可靠。

展向网格分辨率：Δz⁺ < 15–20（壁面单位）。对 Re=3900 圆柱绕流，C_f ≈ 0.02–0.03，所以 u_τ/U_∞ ≈ 0.1–0.12，即 Δz ≈ 0.3D/20 ≈ 0.015D（格点单位）。

**本方案取值：** `L_z = 0.32 m`（L_z/D = 3.2），`N_z = 64` 格点（D/Δx = 20 时 dx = 0.005 m，0.32/0.005 = 64）。满足 L_z/D > π 的最小要求，且 64 是 2 的幂，有利于 cache 对齐。

### 3.3 网格分辨率

文献基准（Parnaudeau 2008 的 LES + 实验对比）：

| 来源 | D/Δx | N_θ（周向） | N_z（展向） | 总节点 |
|------|:---:|:---:|:---:|------:|
| Parnaudeau LES | 20–30 | 126–188 | 48 | ~6M |
| Wornom et al. (2011) | 40 | 251 | 96 | ~24M |
| Lysenko et al. (2012) | 25 | 157 | 64 | ~12M |

**目标网格：** D/Δx = 20，Nx × Ny × Nz = 300 × 120 × 64 ≈ 2.30M 节点。

> 注意：文献中的展向节点数 (48–96) 是基于不同的 L_z/D 和 Δx 组合。本方案的 64 节点覆盖 L_z = 0.32 m = 3.2D，Δz = 0.005 m，与 D/Δx = 20 一致。

### 3.4 WALE 常数 C_w 的选择

文献推荐值：
- Nicoud & Ducros (1999) 原件：C_w = 0.5（通用默认，从各向同性湍流推导）
- 圆柱绕流 LES 实践：C_w ≈ **0.3–0.4** 通常给出更好的 Cd 和分离预测
- 原因：C_w = 0.5 在自由剪切层中耗散偏强，导致回流区略短

**建议从 C_w = 0.35 开始，最终通过 Cd 和 St 对标确定。**

### 3.5 时间步长与采样

- 对流 CFL：CFL = U_lbm × dt/dx = 0.05 × 1 = 0.05（LBM 天然满足）
- 涡脱落周期：T_shed = 1/(St × U_∞/D) = D/(0.21 × 0.05) ≈ 95 lu/timesteps → 约 95 步/周期（在 lb 单位下，U_lbm=0.05, D=20lu, 所以 T = D/(St×U_lbm) = 20/(0.21×0.05) ≈ 1900 步）

Wait, let me recalculate. The vortex shedding period in lattice units:
f_shed = St × U_∞ / D = 0.21 × 0.05 / 20 = 5.25×10⁻⁴
T_shed = 1/f_shed ≈ 1905 time steps

So one shedding cycle is ~1900 steps. To get good statistics, need at least 20-30 shedding cycles after the initial transient:
- Transient: ~10 shedding cycles ≈ 20,000 steps
- Statistics: ~30 shedding cycles ≈ 57,000 steps
- **Total: ~80,000 steps**

This is a long simulation. Need to plan for this.

### 3.6 展向扰动的必要性

Re=3900 圆柱绕流的 Mode A/B 不稳定性**不是数值噪声能可靠触发的**。在完美的展向均匀初始条件下，若无显式扰动，流场可能长时间保持展向均匀（二维状态），即使数学上存在三维不稳定模态。

**方案：在初始条件中对展向速度分量施加小幅随机扰动。**

幅度：u'_z ~ 0.01 U_∞（1% 来流速度）
形式：每个格点的 w 分量 = ε × U_lbm × rand(-1, 1)，其中 ε ~ 0.01
衰减：仅在初始时刻施加，不做持续扰动

对于 WALE SGS，这种扰动能足够快地触发剪切层中的三维失稳，而不影响平均统计量。

---

## 四、开发任务

### Task 1 — SGS 参数 YAML 连线 + D3Q27 注册（P0，~120 行，预计 1 天）

#### 1.1 数据流现状

```
YAML                     configure()                distribution_specs()     compile()
Physics.Sgs: "Wale"  →  sgs_type_ = "Wale"      →  collision_type="Wale" →  ComponentFactory
Physics.WaleCw: 0.35  →  [未读取: sgs_cw_ 不存在]   [无法传递]              "Wale" → WaleDynamics(Cw=0.5 硬编码)
Physics.Lattice: "D3Q27" → [未使用: 注册缺失]     →  lattice=D3Q19 (静默回退)
```

#### 1.2 修改方案

**Step A — 新增成员变量** ([isothermal_flow.hpp](include/OpenCAL/physics/isothermal_flow.hpp)):

在 `IsothermalFlowModel` 类的 `private:` 区域新增两个成员变量：

```cpp
private:
    // ... existing members ...
    std::optional<double> sgs_cs_;   // SmagorinskyCs  (新增)
    std::optional<double> sgs_cw_;   // WaleCw         (新增)
```

**Step B — DistributionSpec 扩展** ([distribution_spec.hpp](include/OpenCAL/pipeline/distribution_spec.hpp)):

```cpp
struct DistributionSpec {
    // ... existing fields ...
    std::map<std::string, ParamValue> sgs_params;  // 新增: SGS model constants
};
```

**Step C — IsothermalFlowModel 读取并传递** ([isothermal_flow.hpp](include/OpenCAL/physics/isothermal_flow.hpp)):

```cpp
// 在 configure() 中新增:
if (sgs_type_ && *sgs_type_ != "None") {
    if (*sgs_type_ == "Smagorinsky") {
        sgs_cs_ = core::get_val_or<double>(pv, "SmagorinskyCs", 0.1);
    } else if (*sgs_type_ == "Wale") {
        sgs_cw_ = core::get_val_or<double>(pv, "WaleCw", 0.5);
    }
}

// 在 distribution_specs() 中新增:
if (sgs_type_ && *sgs_type_ != "None") {
    if (sgs_cs_) ds.sgs_params["Cs"] = *sgs_cs_;
    if (sgs_cw_) ds.sgs_params["Cw"] = *sgs_cw_;
}
```

**Step D — Simulation::compile() 注入参数** ([simulation.cpp](src/pipeline/simulation.cpp)):

在 `LatticeFactory::create_fluid_dynamics()` 之后：

```cpp
// After dynamics creation, inject SGS constants if present
if (!ds.sgs_params.empty()) {
    dispatch_by_lattice(d.lattice_tag, [&](auto lat) {
        using L = typename decltype(lat)::type;
        // Try Smagorinsky
        if (auto* sgs = dynamic_cast<dynamics::sgs::SgsDecorator<L,
            dynamics::sgs::SmagorinskySgs>*>(d.dynamics.get())) {
            if (auto it = ds.sgs_params.find("Cs"); it != ds.sgs_params.end())
                sgs->sgs_model().set_Cs(std::get<double>(it->second));
        }
        // Try Wale
        else if (auto* sgs = dynamic_cast<dynamics::sgs::SgsDecorator<L,
            dynamics::sgs::WaleSgs>*>(d.dynamics.get())) {
            if (auto it = ds.sgs_params.find("Cw"); it != ds.sgs_params.end())
                sgs->sgs_model().set_Cw(std::get<double>(it->second));
        }
    });
}
```

**Step E — 注册 D3Q27** ([isothermal_flow.hpp](include/OpenCAL/physics/isothermal_flow.hpp)):

在文件底部，紧接现有的 `_reg_iso_d3q19` 之后新增：

```cpp
static const ModelRegistrar<IsothermalFlowModel<core::lattice::D3Q27>>
    _reg_iso_d3q27{"IsothermalFlow", LatticeTag::D3Q27};
```

#### 1.3 验证

- 编译通过（无 `sgs_cw_` 未声明错误；无 D3Q27 未注册错误）
- 在 `OPENCAL_INFO` 日志中确认 `WaleCw: 0.35` 被正确读取和注入
- `Lattice: "D3Q27"` + `detect_lattice()` 打印确认使用 D3Q27
- 运行 100 步验证不崩溃

---

### Task 2 — CpuOmp 配置文件（P0，~80 行，预计 0.5 天）

创建 [cylinder_3d_wale_cpu.yaml](../examples/configs/cylinder_3d_wale_cpu.yaml)：

```yaml
# 3D Turbulent Cylinder Flow — Re = 3900 (Subcritical)
# LES-WALE on CpuOmp
#
# Reference values (literature):
#   Cd ≈ 0.98, St ≈ 0.21, L_r/D ≈ 1.5
#
# Grid: D/Δx = 20, domain = 15D × 6D × 3.2D
#   dx = 0.005 m, D = 0.1 m → 20 cells across diameter
#   Nx = 300, Ny = 120, Nz = 64 → 2.30M nodes
# 20,000 steps transient + 60,000 steps statistics ≈ 80,000 total steps

Domain:
  Resolution: 20  # cells across cylinder diameter

Physics:
  Model: "IsothermalFlow"
  Lattice: "D3Q27"          # MUST specify explicitly — auto-detection defaults to D3Q19
  Re: 3900.0
  LatticeVelocity: 0.05
  Sgs: "Wale"
  WaleCw: 0.35

Execution:
  MaxSteps: 80000
  LogInterval: 500
  Backend: "CpuOmp"
  Convergence:
    Enabled: true
    Tolerance: 5e-3           # Relaxed tolerance for oscillatory flow
    Interval: 500             # Check every ~1/4 shedding cycle
    Mode: "Statistics"
    WindowSize: 40            # ~20 shedding cycles in window
    Warmup: 40                # Skip initial transient
  Observers:
    - type: "KineticEnergy"
      interval: 500
      output_path: "kinetic_energy.csv"
    - type: "Enstrophy"
      interval: 500
      output_path: "enstrophy.csv"
    - type: "ForceCoefficients"
      interval: 50            # ~38 samples per shedding cycle
      output_path: "force_coefficients.csv"
      flow_dir: [1.0, 0.0, 0.0]
      ref_area: 0.032         # D × L_z = 0.1 × 0.32 = 0.032 m²
      ref_velocity: 0.05
    - type: "StrouhalNumber"
      interval: 50
      output_path: "strouhal.csv"
      ref_length: 0.1
      ref_velocity: 0.05
      window_size: 6000       # ~3 shedding cycles
    - type: "TimeAveragedField"
      interval: 50
      start_step: 30000       # Start after transient
      output_path: "time_avg/"
      prefix: "stats_"
    - type: "PerformanceObserver"
      interval: 500
      output_path: "perf.csv"

Zones:
  # ── Channel walls ──
  - name: "south_wall"
    geometry: { type: "Box", min: [0.0, 0.0, 0.0], max: [1.5, 0.0, 0.32] }
    boundary: "BounceBack"
  - name: "north_wall"
    geometry: { type: "Box", min: [0.0, 0.6, 0.0], max: [1.5, 0.6, 0.32] }
    boundary: "BounceBack"

  # ── Cylinder (D = 0.1 m) ──
  - name: "cylinder"
    geometry:
      type: "Cylinder"
      center: [0.3, 0.3, 0.16]   # z-center = L_z/2 = 0.16
      radius: 0.05
      axis: "z"
      height: 0.32                # full span = L_z
    boundary: "BounceBack"

  # ── Inlet / Outlet ──
  - name: "inlet"
    geometry: { type: "Box", min: [0.0, 0.0, 0.0], max: [0.0, 0.6, 0.32] }
    boundary: "VelocityInlet"
    velocity: [0.05, 0.0, 0.0]

  - name: "outlet"
    geometry: { type: "Box", min: [1.5, 0.0, 0.0], max: [1.5, 0.6, 0.32] }
    boundary: "ConvectiveOutflow"
    wall_axis: 0
    wall_dir: -1
```

### Task 3 — 展向扰动（P1，~50 行，预计 0.5 天）

#### 3.1 方案

在 `IsothermalFlowModel::init_fields()` 中，对第三维速度分量施加随机扰动。

修改 [isothermal_flow.hpp](include/OpenCAL/physics/isothermal_flow.hpp#L115-L142) 的 `init_fields()` 方法——在均匀初始化后，对 w 分量施加小幅随机噪声：

```cpp
// After the existing uniform feq initialization:
// Spanwise perturbation to trigger 3D instability (cylinder flow)
if constexpr (Lattice::D >= 3) {
    core::Index Nz = spec.grid.Nz;
    // Seed based on step so repeated runs are reproducible
    std::mt19937 rng(42);
    std::uniform_real_distribution<core::real_t> dist(-1.0, 1.0);
    core::real_t eps = 0.01 * u_lbm_;  // 1% of free-stream velocity

    // Apply perturbation to w-component via modifying the PDFs
    // Simplified: add perturbation to the velocity field, then recompute feq
    // for a thin band near the cylinder
    // ...
}
```

**更简单的替代方案：** 利用初始条件而非修改代码。在配置文件的 Zones 中为圆柱后的窄带区域指定小幅展向速度。或直接在 `IsothermalFlowModel` 的 `init_fields` 中加入 minimal disturbance。

但更优雅的做法：在 `IsothermalFlowModel` 中加入一个可选参数 `InitialPerturbation`（默认 0.0），当 >0 时施加展向随机扰动。

**实现（最小侵入）：**

在 `isothermal_flow.hpp` 的 `configure()` 中添加：
```cpp
initial_perturbation_ = core::get_val_or<double>(pv, "InitialPerturbation", 0.0);
```

在 `init_fields()` 中，填充平衡态后施加扰动：不直接修改 PDF，而是先计算所有宏观量 → 在 w 速度上加扰动 → 重新计算平衡态 PDF。但这样需要对每个节点重新计算 feq...

**更轻量的方案：** 仅扰动 w 分量的 PDF：

对于 q 方向上 c_{i,z} ≠ 0 的 f_i，微调：
```cpp
// For each node, for each direction i where Lattice::c[i][2] != 0:
f[i] += w[i] * rho * perturbation_magnitude * random_sign * Lattice::c[i][2];
```

但这会破坏宏观速度的一致性...

**最简方案：** 直接在宏观速度初始化时加扰动。由于 `init_fields` 当前对所有节点用 u=0 → feq 初始化（假设初始静止），可以在圆柱附近节点设置非零 w 速度，然后计算对应的 feq。

实际上，对于圆柱绕流，更好的做法是：**在入口速度剖面上加一个微小的展向变化**。修改入口边界的速度定义：
- 入口速度为 [U_∞ + u'(y,z), v'(y,z), w'(y,z)]
- u', v', w' 是满足无散条件的随机扰动，幅度 ~1% U_∞
- 这在前几步通过对流自然地传递到圆柱附近

但当前 VelocityInlet 只支持均匀速度...

**务实方案：** 先不加显式扰动，直接运行。如果流场长时间保持展向均匀，再加扰动。

理由：很多 LES 研究（如 Kravchenko & Moin 2000）显示 Re=3900 圆柱绕流中，计算误差（截断误差、网格非对称性）足以在几千步内触发三维不稳定性。特别是 D3Q27 + BounceBack 的非完美对称性会引入微小的展向扰动。

**建议：先不加扰动，观察。如果 t > 20,000 步仍未出现三维结构，再实施。**

---

### Task 4 — 网格无关性研究脚本（P1，预计 1 天）

创建 [tools/cylinder_grid_study.py](../tools/cylinder_grid_study.py)，自动运行三个分辨率并对比：

| Case | Resolution (D/Δx) | Nx × Ny × Nz | 节点数 | 预期显存 |
|------|:---:|-------------|-------:|------:|
| 粗 | 15 | 225 × 90 × 48 | 0.97M | ~3.7 GB |
| 中 | 20 | 300 × 120 × 64 | 2.30M | ~8.8 GB |
| 细 | 25 | 375 × 150 × 80 | 4.50M | ~17.2 GB |

脚本功能：
1. 从模板 YAML 生成各分辨率配置
2. 运行模拟（调用 opencal_examples）
3. 提取 Cd_mean, Cd_rms, Cl_rms, St
4. 绘制收敛曲线
5. 输出对比表

---

### Task 5 — 验证后处理（P2，预计 1-2 天）

创建 [tools/validate_cylinder.py](../tools/validate_cylinder.py)：

```python
# 功能:
# 1. 读取 force_coefficients.csv → Cd/Cl 时间序列
# 2. 去除初始瞬态 → 计算 Cd_mean, Cd_rms, Cl_rms
# 3. 从 Cl 的零交叉计算 Strouhal 数（滑动窗口）
# 4. 读取 time_avg/stats_mean_velocity.csv → 提取 x/D 站位的速度剖面
# 5. 读取 time_avg/stats_reynolds_stress.csv → 提取雷诺应力剖面
# 6. 与文献数据对比:
#    - Norberg (2003): Cd vs Re
#    - Parnaudeau et al. (2008): 尾迹速度剖面
#    - Ong & Wallace (1996): 雷诺应力
# 7. 生成验证报告 (markdown + 对比图)
```

所需的文献基准数据：
- 尾迹中心线速度亏损 U_min/U_∞ 沿 x/D
- 回流区长度 L_r/D
- 站位的 ⟨u⟩ 剖面：x/D = 1.06, 1.54, 2.02
- 站位的 ⟨u'u'⟩, ⟨v'v'⟩, ⟨u'v'⟩ 剖面
- 圆柱表面 ⟨C_p⟩ 分布（可选，需要 surface data）

---

### Task 6 — 运行与迭代（P0，预计 3-5 天运行时间）

#### 6.1 运行估算

单步耗时估算（CpuOmp, N = 2.30M 节点, D3Q27, 8 核）：

```
GATHER:       27 directions × 2.30M nodes × 1 mem read  ≈ 62M reads
COLLAPSE:     WALE ν_t computation (~50 flop/node) + BGK relax (27 dirs)
WRITE:        27 directions × 2.30M nodes × 1 mem write ≈ 62M writes
BC (BounceBack): ~5% boundary nodes × 27 dirs → negligible

估 Total FLOP/step: ~660M
估 MLUPS (8-core OMP): 1-3 MLUPS → ~0.8-2.3 s/step

总步数: 80,000
预估运行时间: 18-51 hours (8-core)
```

#### 6.2 运行策略

```
[Day 1-2]  粗网格 (Res=15, 225×90×48 ≈ 0.97M) 试运行 5000 步
            - 检查 setup 正确性 (Cd ~1, St ~0.2, 尾迹出现)
            - 监控发散风险 (tau_eff < 0.5001)
            - 确认三维结构出现

[Day 2-5]  正式运行 (Res=20, 300×120×64 ≈ 2.30M, 80,000 步)
            - 头 20,000 步: 初始瞬态，Cd/Cl 建立周期性
            - 20,000-30,000: 检查统计收敛趋势
            - 30,000-80,000: 统计采样阶段

[Day 5-6]  验证后处理
            - 提取统计量
            - 与文献对比
            - 必要时调 C_w 重跑
```

---

## 五、风险与缓解

| 风险 | 等级 | 缓解 |
|------|:---:|------|
| 流场保持二维，不触发三维不稳定性 | 🟡 中 | 加入 Task 3 展向扰动；或手动添加小的圆柱偏心 |
| τ_eff 在某些节点钳位到 0.5001（过耗散） | 🟡 中 | 检查过小 τ 的节点分布；降低 C_w 或提网格分辨率 |
| 回流区长度 L_r/D 偏离文献 | 🟡 中 | 检查分辨率；L_r 对 SGS 模型和展向跨度敏感 |
| 80,000 步运行时间过长 | 🟡 中 | 先用 Res=15 验证；必要时减少统计采样步数 |
| 展向跨度不足导致相关未解耦 | 🟢 低 | L_z/D = π 是最低要求；扩展到 4D 增加 ~33% 节点 |
| 上下壁面对结果的影响 | 🟢 低 | 阻塞比 1/6 ≈ 16.7%，文献显示 < 5% 影响；可接受 |

---

## 六、成功标准

| 指标 | 目标 | 测量方法 |
|------|------|---------|
| Cd_mean | 0.98 ± 0.05 | `force_coefficients.csv` 时间平均（30k-80k 步） |
| St | 0.21 ± 0.01 | Cl 零交叉频率 / (U_∞/D) |
| L_r/D | 1.5 ± 0.2 | 尾迹中心线 ⟨u⟩ = 0 的位置 |
| Cl_rms | 0.1–0.2 | `force_coefficients.csv` 的标准差 |
| 尾迹 ⟨u⟩ 剖面 | 与 Parnaudeau (2008) 吻合 | `stats_mean_velocity.csv` |
| 三维结构可视化 | 明确的展向变化 | Paraview 等值面 (Q-criterion) |
| 统计收敛 | σ(E)/Ē < 5×10⁻³ 且 Cd 在最后 20,000 步漂移 < 2% | 收敛监控 + Cd 趋势 |

---

## 七、产出清单

| 产出 | 类型 | 状态 |
|------|------|:---:|
| `isothermal_flow.hpp` — 新增 `sgs_cs_` / `sgs_cw_` 成员变量 | 修改 | ✅ 已完成 |
| `isothermal_flow.hpp` — `configure()` 读取 SGS 参数 | 修改 | ✅ 已完成 |
| `isothermal_flow.hpp` — `distribution_specs()` 传递 sgs_params | 修改 | ✅ 已完成 |
| `isothermal_flow.hpp` — 新增 `ModelRegistrar<D3Q27>` | 修改 | ✅ 已完成 |
| `distribution_spec.hpp` — 新增 `sgs_params` 字段 | 修改 | ✅ 已完成 |
| `simulation.cpp` — SGS 参数注入到 dynamics | 修改 | ✅ 已完成 |
| `simulation.cpp` — YAML observer 参数解析 (flow_dir, ref_area, etc.) | 修改 | ✅ 已完成 |
| `simulation.cpp` — ForceCoefficients 观测器完整实现 | 修改 | ✅ 已完成 |
| `force_coefficients.hpp` — static_cast → dynamic_cast (防御性修复) | 修改 | ✅ 已完成 |
| `momentum_exchange_force.hpp` — static_cast → dynamic_cast (防御性修复) | 修改 | ✅ 已完成 |
| `cylinder_3d_wale_cpu.yaml` | 新增 | ✅ 已完成 |
| `IsothermalFlowModel::init_fields` 展向扰动 | 修改 | ⏸️ 推迟（先观察） |
| `tools/cylinder_grid_study.py` | 新增 | ✅ 已完成 |
| `tools/validate_cylinder.py` | 新增 | ✅ 已完成 |
| 粗网格试运行结果 | 运行 | ⏳ 待执行 |
| 正式运行结果 (Cd/Cl/St) | 运行 | ⏳ 待执行 |
| 验证报告 | 文档 | ⏳ 待执行 |
