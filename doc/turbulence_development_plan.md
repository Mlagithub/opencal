# 湍流模型开发方案

> 状态: 规划中 — 2026-06-15
> 前置分析: 基于对代码库湍流支持程度的全面审计
> 关联文档:
>   - [framework_design.md](framework_design.md) — §3.4 亚格子湍流模型、§3.5 多相流
>   - [gpu_backend_design.md](gpu_backend_design.md) — §9 SGS GPU 设计方案
>   - [TASK.md](TASK.md) — 远期 backlog BL3 (WMLES)
>   - [theory_manual/04_Relaxation_Models.md](theory_manual/04_Relaxation_Models.md) — 碰撞算子理论基础

---

## 一、当前基线

### 1.1 已实现的湍流能力

| 层次 | 组件 | 文件 | 状态 |
|------|------|------|:---:|
| SGS 物理模型 | Smagorinsky (C_s = 0.1) | `dynamics/sgs/smagorinsky.hpp` | ✅ |
| | WALE (C_w = 0.5) | `dynamics/sgs/wale.hpp` | ✅ |
| 碰撞装饰器 | SgsDecorator\<L, SgsModel\> | `dynamics/sgs/sgs_decorator.hpp` | ✅ |
| 动力学注册 | SmagorinskyDynamics\<L\> | `dynamics/sgs/smagorinsky_dynamics.hpp` | ✅ |
| | WaleDynamics\<L\> | `dynamics/sgs/wale_dynamics.hpp` | ✅ |
| 格子支持 | D2Q5/D2Q9/D3Q7/D3Q19/D3Q27 × 2 种 SGS | 全部注册 | ✅ |
| YAML 配置 | `Sgs: [None, Smagorinsky, Wale]` | `schema/lbm_parameters.yaml` | ✅ |
| 物理模型集成 | `IsothermalFlowModel` 读取 SGS 配置 | `physics/isothermal_flow.hpp` | ✅ |
| CPU 后端 | 完整 SGS 碰撞（含 body_force） | `sgs_decorator.hpp:109` | ✅ |
| GPU 后端 | `gpu_sgs_collision.cu` | `src/backend/gpu_sgs_collision.cu` | ❌ 仅占位 |

### 1.2 已实现的湍流诊断工具 (Observers)

| Observer | 功能 | 文件 |
|----------|------|------|
| KineticEnergy | 全场总动能 E_k | `observers/kinetic_energy.hpp` |
| Enstrophy | 全场总拟涡能 Ω | `observers/enstrophy.hpp` |
| TimeAveragedField | ⟨u⟩, 雷诺应力 R_{αβ}, k | `observers/time_averaged_field.hpp` |
| ForceCoefficients | Cd, Cl, Cs | `observers/force_coefficients.hpp` |
| StrouhalNumber | St 数（零交叉法） | `observers/strouhal_number.hpp` |
| MomentumExchangeForce | MEM 总力 | `observers/momentum_exchange_force.hpp` |
| StatisticsConvergenceMonitor | σ(E)/Ē 统计收敛 | `pipeline/statistics_convergence_monitor.hpp` |

### 1.3 已有湍流示例

| 示例 | 配置 | 说明 |
|------|------|------|
| `cylinder_3d_turb.yaml` | Re=3900, D3Q27, Smagorinsky, CUDA | 三维圆柱绕流（亚临界），仅此一例 |

### 1.4 已知限制

- **SGS 模型常数硬编码**：YAML schema 已定义 `SmagorinskyCs` / `WaleCw`，但未接入 `IsothermalFlowModel`（标注 "Not yet wired"）
- **GPU SGS kernel 为空壳**：`gpu_sgs_collision.cu` 仅含 `#ifdef OPENCAL_ENABLE_CUDA // Stub` 占位
- **无 RANS 模型**：整个 RANS 体系（k-ε / k-ω SST / Spalart-Allmaras）完全空白
- **无湍流入口边界条件**：仅支持均匀速度入口
- **无壁面函数**：仅支持无滑移反弹边界
- **无热-湍流耦合**：涡热扩散率 α_t = ν_t / Pr_t 未实现
- **无湍流单元测试**：`tests/` 目录零湍流相关测试

---

## 二、成熟度总览

```
当前湍流支持成熟度:  ████████░░░░░░░░░░░░  40%

  LES 基础 (Smagorinsky + WALE)       ████████████████████  95% (CPU)
  GPU LES                              ██                   10% (仅占位)
  Dynamic SGS / Vreman                 ░░░░░░░░░░░░░░░░░░░░   0%
  壁面模化 LES (WMLES)                 ░░░░░░░░░░░░░░░░░░░░   0%
  RANS (k-ε / k-ω SST / SA)           ░░░░░░░░░░░░░░░░░░░░   0%
  湍流入口边界条件                     ░░░░░░░░░░░░░░░░░░░░   0%
  湍流-热/组分耦合                     ░░░░░░░░░░░░░░░░░░░░   0%
  湍流验证案例                         ████                 20% (1 个示例)
  湍流诊断工具                         ████████████         60%
  配置完备性                           ██████               30% (参数未连线)
```

---

## 三、六阶段开发路线

```
Phase 1             Phase 2              Phase 3              Phase 4             Phase 5             Phase 6
完善 LES 基础       GPU SGS 内核         RANS 模型体系        湍流边界与壁面      热/组分耦合         验证与诊断

Dynamic Smag.       GPU SGS kernel      k-ε Standard         SEM 合成涡          Turbulent Prandtl   湍流验证案例集
Vreman SGS          Tensor2 __device__   k-ω SST              DFG 方法           涡热扩散率耦合      高级诊断工具
YAML 参数连线       统一 RelaxOp 模板     Spalart-Allmaras    对数律壁面函数      涡组分扩散率        E(k) 能谱
SGS 单元测试        性能验证             RANS 装饰器          WMLES 射线采样     SGS 热装饰器        POD 模态分解
                                        RANS Physics Model

~600 行             ~500 行              ~1500 行             ~1000 行            ~600 行             ~2000 行
风险: 低            风险: 中             风险: 中             风险: 中            风险: 低            风险: 低
```

| Phase | 累积效果 | 风险 | 依赖 |
|-------|---------|:---:|------|
| 1 — 完善 LES 基础 | Dynamic Smagorinsky + Vreman 可用，YAML 可调参，有测试覆盖 | 低 | 无（在现有 SGS 装饰器上扩展） |
| 2 — GPU SGS 内核 | GPU 端可运行 SGS 模型，性能与 CPU 一致 | 中 | Phase 1 + GPU 后端 Phase 1-2 |
| 3 — RANS 模型体系 | k-ε / k-ω SST / SA 可用，RANS 稳态模拟能力 | 中 | 新增额外标量场存储 + 输运方程求解 |
| 4 — 湍流边界 | 合成湍流入口 + 壁面函数 + WMLES 基础 | 中 | Phase 1 (LES) + Phase 3 (RANS 壁面律共享) |
| 5 — 热/组分耦合 | 涡热扩散率 + 涡组分扩散率，湍流传热/传质 | 低 | Phase 1 + Phase 3 + 现有 ThermalConvectionModel |
| 6 — 验证与诊断 | 完整 benchmark 套件 + 高级湍流分析工具 | 低 | Phase 1-5 |

---

## 四、Phase 1 — 完善 LES 基础框架（短期，~2-3 周）

### 目标

补全 SGS 模型家族、让 YAML 参数可用、添加测试覆盖。

### 4.1 Dynamic Smagorinsky (`dynamics/sgs/dynamic_smagorinsky.hpp`)

**物理原理：**
通过 Germano 恒等式在粗/细两种滤波尺度上建立应力关系，动态计算局部 Smagorinsky 常数 C_s(x,t)，避免人为调参：

$$ C_s^2 = \frac{\langle L_{ij} M_{ij} \rangle}{\langle M_{kl} M_{kl} \rangle} $$

其中 $L_{ij} = \widehat{\bar{u}_i \bar{u}_j} - \hat{\bar{u}}_i \hat{\bar{u}}_j$ 为 Leonard 应力（可解量），$M_{ij}$ 为模型应力差。

**实现要点：**
- 新增 `DynamicSmagorinskySgs` 类（纯模型，类似 `SmagorinskySgs`）
- Test-filter 操作：在 3×3×3 模板上对速度场做盒式滤波
- 在 `relax()` 方法中：计算非平衡应力 → 局部应变率 → test-filter 速度 → Germano 恒等式 → 局部 C_s → ν_t
- 对负涡粘做 clipping（ν_t ≥ 0）或做空间平均
- 在 SGS 装饰器中可通过模板参数切换

**文件：** `include/OpenCAL/dynamics/sgs/dynamic_smagorinsky.hpp`
**新增注册：** `DynamicSmagorinskyDynamics<L>` for D2Q9/D3Q19/D3Q27
**工作量：** ~350 行

### 4.2 Vreman SGS (`dynamics/sgs/vreman.hpp`)

**物理原理：**
纯代数模型，基于速度梯度张量 α_{ij} = ∂u_j/∂x_i 的不变量构造涡粘系数：

$$ \nu_t = C_v \sqrt{\frac{B_\beta}{\alpha_{ij} \alpha_{ij}}} $$

其中 $B_\beta = \beta_{11}\beta_{22} - \beta_{12}^2 + \beta_{11}\beta_{33} - \beta_{13}^2 + \beta_{22}\beta_{33} - \beta_{23}^2$，
$\beta_{ij} = \sum_{m} \alpha_{mi} \alpha_{mj}$。

**优势：** 计算成本远低于 Dynamic Smagorinsky（无 test-filter），层流区域自动零涡粘，转捩预测优于标准 Smagorinsky。

**实现要点：**
- 新增 `VremanSgs` 类，`compute_nu_t(const Tensor2<D>& S)` 接口
- 速度梯度从非平衡应力重构：g_{αβ} ≈ -Π_{αβ}^neq / (ρ cs² τ₀) × 2
- 计算 β 矩阵及其不变量
- 注册到 SGS 装饰器

**文件：** `include/OpenCAL/dynamics/sgs/vreman.hpp`
**新增注册：** `VremanDynamics<L>` for D2Q9/D3Q19/D3Q27
**工作量：** ~180 行

### 4.3 YAML 参数连线

**当前问题：** `schema/lbm_parameters.yaml` 已定义 `SmagorinskyCs` (0.01–0.3) 和 `WaleCw` (0.1–1.0)，但标注 "Not yet wired — uses hardcoded Cs=0.1 / Cw=0.5"。

**修改文件：**
- `isothermal_flow.hpp:54` — 读取 `SmagorinskyCs` / `WaleCw` / `VremanCv` 配置
- `DistributionSpec` — 新增 `std::map<std::string, ParamValue> sgs_params` 字段
- `simulation.cpp` — 在 `compile()` 中将 SGS 参数注入 `SgsDecorator`

**工作量：** ~80 行

### 4.4 SGS 单元测试 (`tests/test_sgs.cpp`)

**测试内容：**
- `SmagorinskyFormula`: 固定应变率 → 验证 ν_t 公式输出
- `WaleFormula`: 纯剪切 (g_xy only) → 验证 ν_t = 0
- `WaleNearWall`: 验证 y³ 壁面渐近行为
- `VremanFormula`: 层流速度 → 验证 ν_t = 0
- `SgsDecoratorTauClamp`: 验证 τ_eff ≥ 0.5001 下界
- `SgsDecoratorBgk`: 均匀流 → SGS 不改变平衡态

**工作量：** ~250 行

### Phase 1 产物清单

| 产物 | 文件 | 状态 |
|------|------|:---:|
| Dynamic Smagorinsky 模型 | `dynamics/sgs/dynamic_smagorinsky.hpp` | 待实现 |
| Vreman SGS 模型 | `dynamics/sgs/vreman.hpp` | 待实现 |
| Vreman Dynamics 注册 | `dynamics/sgs/vreman_dynamics.hpp` | 待实现 |
| YAML → SGS 参数注入 | `isothermal_flow.hpp` + `simulation.cpp` | 待修改 |
| Schema 新增 VremanCv | `schema/lbm_parameters.yaml` | 待修改 |
| SGS 单元测试 | `tests/test_sgs.cpp` | 待实现 |
| YAML 配置示例 | `examples/configs/cylinder_3d_dynamic_smag.yaml` | 待实现 |

---

## 五、Phase 2 — GPU SGS 碰撞内核（中期，~3-4 周）

### 目标

实现 SGS 模型的 GPU 端碰撞，使其与现有 GPU 后端集成。

### 5.1 前置条件：Tensor2 + compute_nu_t `__device__` 化

当前 CPU SGS 模型的 `relax()` 方法中使用了 `Tensor2` 运算和张量不变量。GPU 端需要：

- `core/math/tensor.hpp` 的所有方法标记 `OPENCAL_HOST_DEVICE`
- `SmagorinskySgs::compute_nu_t()` / `WaleSgs::compute_nu_t()` 标记 `OPENCAL_HOST_DEVICE`
- 新增 `VremanSgs::compute_nu_t()` 同样标记

### 5.2 统一 SGS RelaxOp 模板

按照 GPU 设计文档 §9.1 的方案，实现设备端 SGS RelaxOp：

```cpp
// 设备端 SGS relax 算子（GPU 设计文档 §9 已规划）
template <typename L, typename SgsModel>
struct DeviceSgsRelaxOp {
    real_t tau0;
    typename SgsModel::Params sgs_params;  // Cs / Cw / Cv ...
    real_t body_force[3];

    __device__
    std::array<real_t, L::Q> relax(
        const std::array<real_t, L::Q>& f_in,
        real_t rho,
        const Vector<real_t, L::D>& u,
        const Vector<real_t, L::D>& force) const;
};
```

- GATHER 阶段复用现有 `launch_generic_collision_kernel` 的 gather 逻辑
- COLLAPSE 阶段使用 DeviceSgsRelaxOp
- 每节点计算非平衡应力 → 应变率 → ν_t → ω_eff → BGK 弛豫

### 5.3 需要修改的文件

| 文件 | 修改内容 |
|------|---------|
| `core/math/tensor.hpp` | `OPENCAL_HOST_DEVICE` 标注 |
| `dynamics/sgs/smagorinsky.hpp` | `OPENCAL_HOST_DEVICE` 标注 |
| `dynamics/sgs/wale.hpp` | `OPENCAL_HOST_DEVICE` 标注 |
| `dynamics/sgs/vreman.hpp` | 新文件（Phase 1）同步标注 |
| `src/backend/gpu_sgs_collision.cu` | 从占位 → 完整 kernel 实现 |
| `src/backend/gpu_collision_inst.cu` | 新增 SGS 模板实例化 |
| `backend/gpu_dynamics.hpp` | 新增 `DeviceSgsParams` 结构体 |

### 5.4 验证标准

- `cylinder_3d_turb.yaml` 在 GPU 和 CPU 上运行，结果误差 < 1e-6
- `compute-sanitizer` 无非法内存访问、无 race condition
- MLUPS 不低于相同网格下 BGK 的 70%

### Phase 2 产物清单

| 产物 | 状态 |
|------|:---:|
| Tensor2 / SGS 模型 `__device__` 标注 | 待实现 |
| DeviceSgsRelaxOp 模板 | 待实现 |
| `gpu_sgs_collision.cu` 完整实现 | 待实现 |
| SGS × D2Q9/D3Q19/D3Q27 GPU 实例化 | 待实现 |
| GPU/CPU SGS 结果一致性测试 | 待实现 |

---

## 六、Phase 3 — RANS 模型体系（中期，~5-7 周）

### 目标

建立完整的 RANS 模型族，为高 Re 工业流动提供高效稳态/非稳态模拟能力。

### 6.1 架构设计：RANS 装饰器模式

RANS 模型与 LES SGS 模型共享相同的基础模式——修改有效弛豫时间 τ_eff = τ + 3·ν_t。但 RANS 需要**额外的输运方程**来求解湍流量（k, ε, ω, ν̃）：

```
                     ┌─────────────────────────┐
                     │    RansDecorator<L, M>   │  ← 类似 SgsDecorator
                     │                         │
  f_i ──→ GATHER ──→│  ① 宏观量 (ρ, u)         │──→ f_out
                     │  ② 湍流量 (k, ε, ω, ν̃)  │
                     │  ③ ν_t = f(k, ε, ...)  │
                     │  ④ τ_eff = τ + 3·ν_t   │
                     │  ⑤ BGK/MRT 弛豫         │
                     └─────────────────────────┘
                              │
  额外分布 (g_k, g_ε, ...) ──┘
```

**关键设计决策：**
- **RANS 湍流量使用独立的 LBM 分布求解**（类似 ThermalConvectionModel 用 D2Q5 求解温度）
  - 优点：与现有 LBM 管道完全兼容，共享 GATHER/COLLAPSE 内核，GPU 移植路径清晰
  - 缺点：每增加一个湍流量需增加一个分布（内存开销 ~Q/N 比例）
- 每个湍流量的输运方程为对流-扩散-反应型 (ADR)，天然适配 LBM
- 涡粘系数 ν_t 由 RANS 模型公式从湍流量场计算

### 6.2 k-ε Standard (`dynamics/rans/k_epsilon.hpp`)

**输运方程：**
$$\frac{\partial k}{\partial t} + u_j \frac{\partial k}{\partial x_j} = P_k - \varepsilon + \frac{\partial}{\partial x_j}\left[(\nu + \frac{\nu_t}{\sigma_k})\frac{\partial k}{\partial x_j}\right]$$
$$\frac{\partial \varepsilon}{\partial t} + u_j \frac{\partial \varepsilon}{\partial x_j} = C_{\varepsilon 1} \frac{\varepsilon}{k} P_k - C_{\varepsilon 2} \frac{\varepsilon^2}{k} + \frac{\partial}{\partial x_j}\left[(\nu + \frac{\nu_t}{\sigma_\varepsilon})\frac{\partial \varepsilon}{\partial x_j}\right]$$

其中 $P_k = \nu_t S^2$ 为湍动能产生项，$\nu_t = C_\mu k^2 / \varepsilon$。

**标准常数：** C_μ = 0.09, C_{ε1} = 1.44, C_{ε2} = 1.92, σ_k = 1.0, σ_ε = 1.3

**实现要点：**
- `KepsilonModel` 类：声明 3 个分布 — fluid (D2Q9/D3Q19) + k (D2Q5/D3Q7) + ε (D2Q5/D3Q7)
- `KepsilonRansDecorator<FluidL, ScalarL>`：在 `relax()` 中计算 ν_t = C_μ k²/ε，修改 τ_eff
- k 和 ε 的 ADR 求解使用 LBM 标准碰撞 + 源项
- 壁面函数处理 k 和 ε 的近壁边界条件
- YAML 配置：`Physics.Model: "KepsilonRANS"`

**工作量：** ~600 行

### 6.3 k-ω SST (`dynamics/rans/k_omega_sst.hpp`)

**核心思想：** Menter 的 SST 模型在近壁区使用 k-ω，远场切换到 k-ε（通过混合函数 F₁），解决了 k-ω 对入口湍流度敏感的问题。

**输运方程（简化）：**
$$\frac{\partial k}{\partial t} + ... = \tilde{P}_k - \beta^* k \omega + \frac{\partial}{\partial x_j}\left[(\nu + \sigma_k \nu_t)\frac{\partial k}{\partial x_j}\right]$$
$$\frac{\partial \omega}{\partial t} + ... = \frac{\gamma}{\nu_t} P_k - \beta \omega^2 + \frac{\partial}{\partial x_j}\left[(\nu + \sigma_\omega \nu_t)\frac{\partial \omega}{\partial x_j}\right] + 2(1-F_1)\sigma_{\omega 2}\frac{1}{\omega}\frac{\partial k}{\partial x_j}\frac{\partial \omega}{\partial x_j}$$

**涡粘系数：** $\nu_t = \frac{a_1 k}{\max(a_1 \omega, S F_2)}$（Bradshaw 假设限制器）

**实现要点：**
- 类似 k-ε 的 3 分布架构（fluid + k + ω）
- F₁ 和 F₂ 混合函数基于壁面距离 y
- 交叉扩散项 (CD_{kω}) 的处理
- 涡粘限制器（SST 的关键创新）

**工作量：** ~500 行

### 6.4 Spalart-Allmaras (`dynamics/rans/spalart_allmaras.hpp`)

**方程：** 单方程模型，直接输运涡粘系数 ν̃：
$$\frac{\partial \tilde{\nu}}{\partial t} + u_j \frac{\partial \tilde{\nu}}{\partial x_j} = c_{b1} \tilde{S} \tilde{\nu} - c_{w1} f_w \left(\frac{\tilde{\nu}}{y}\right)^2 + \frac{1}{\sigma}\frac{\partial}{\partial x_j}\left[(\nu + \tilde{\nu})\frac{\partial \tilde{\nu}}{\partial x_j}\right] + \frac{c_{b2}}{\sigma}\frac{\partial \tilde{\nu}}{\partial x_j}\frac{\partial \tilde{\nu}}{\partial x_j}$$

**优势：** 仅需 2 个分布（fluid + ν̃），内存开销小；空气动力学外流的标准选择。

**实现要点：**
- 2 分布架构
- ν̃ 的 ADR 求解 + 非线性源项（破坏项 f_w）
- ν_t = ν̃ f_{v1} 转换
- 壁面边界：ν̃_wall = 0

**工作量：** ~350 行

### 6.5 RANS Physics Model (`physics/turbulent_flow.hpp`)

新增 `TurbulentFlowModel`：实现 `IPhysicsModel`，读取 `TurbulenceModel: [Kepsilon, KomegaSST, SpalartAllmaras]` 配置，声明对应的分布和耦合。

### Phase 3 产物清单

| 产物 | 文件 | 状态 |
|------|------|:---:|
| RANS 装饰器基类 | `dynamics/rans/rans_decorator.hpp` | 待实现 |
| ADR 源项求解器 | `dynamics/rans/adr_source.hpp` | 待实现 |
| k-ε Standard | `dynamics/rans/k_epsilon.hpp` | 待实现 |
| k-ω SST | `dynamics/rans/k_omega_sst.hpp` | 待实现 |
| Spalart-Allmaras | `dynamics/rans/spalart_allmaras.hpp` | 待实现 |
| RANS Physics Model | `physics/turbulent_flow.hpp` | 待实现 |
| RANS YAML schema | `schema/lbm_parameters.yaml` | 待修改 |

---

## 七、Phase 4 — 湍流入口边界与壁面模化（中期，~4-6 周）

### 目标

提供真实的湍流入口生成能力和高 Re 壁面模化（WMLES）。

### 7.1 合成涡方法 — SEM (`boundaries/inlet_outlet/turbulent_inlet/sem.hpp`)

**原理 (Jarrin 2006)：** 在入口平面随机分布 N 个虚拟涡旋，每个涡旋 i 有中心 (y_i, z_i)、强度 Γ_i、特征半径 σ_i。入口脉动速度为所有涡旋诱导速度的叠加：

$$ u'(y,z,t) = \frac{1}{\sqrt{N}} \sum_{i=1}^{N} \Gamma_i f_\sigma(x - x_i) \times (x - x_i) $$

通过 Cholesky 分解将各向同性脉动映射到给定的雷诺应力张量 R_{ij}。

**实现要点：**
- `SyntheticEddyMethod` 类：在入口平面管理涡旋集合
- `generate_fluctuations(t)` → 计算入口平面各节点的 (u', v', w')
- 叠加到平均速度剖面上
- 涡旋对流（随时间沿流向推进）
- 支持读取目标雷诺应力剖面（从 RANS 或实验数据）

**工作量：** ~400 行

### 7.2 DFG 方法 (`boundaries/inlet_outlet/turbulent_inlet/dfg.hpp`)

**原理：** 基于傅里叶模态合成（类似 Kraichnan 的随机傅里叶模），直接构造满足给定能谱 E(k) 和各向异性雷诺应力张量的速度脉动场。

**优势：** 数学上严格满足连续性和无散条件。

**工作量：** ~300 行

### 7.3 对数律壁面函数 (`boundaries/wall/wall_function.hpp`)

**原理：** 在第一个流体格点（离开壁面 y⁺ 处）施加壁面切应力 τ_w，其中 τ_w 通过假设对数速度剖面反算：

$$ u^+ = \frac{1}{\kappa} \ln(y^+) + B \quad (\text{光滑壁}) $$

从壁面临点速度 u_p 迭代求解摩擦速度 u_τ，然后计算 τ_w = ρ u_τ²。

**实现要点：**
- `WallFunctionBc` 类：实现 `IBoundaryProcessor`
- 需要壁面法向量 n_w（从预处理几何获取）
- Newton-Raphson 迭代求解 u_τ（通常 3-5 次迭代收敛）
- 支持粗糙度修正（ΔB 项）
- 对 WMLES 和 RANS 共用同一壁面函数

**工作量：** ~250 行

### 7.4 WMLES 射线采样 API (`domain/wall_raycast.hpp`)

**背景：** [TASK.md](TASK.md#L831-L844) BL3 已规划此项。

**功能：** 为 WMLES 提供沿壁面法向延伸数个格点的非邻居宏量读取：

```cpp
struct WallSensor {
    core::Index wall_idx;          // 壁面格点
    core::Vector<real_t, 3> normal; // 壁面外法向
    core::real_t sensor_dists[5];  // 采样距离 (lb units)
};
// API: 沿法向读取速度
core::Vector<real_t, 3> sample_velocity(const WallSensor& sensor, int k);
```

**工作量：** ~200 行

### Phase 4 产物清单

| 产物 | 状态 |
|------|:---:|
| SEM 合成湍流入口 | 待实现 |
| DFG 傅里叶合成入口 | 待实现 |
| 对数律壁面函数 | 待实现 |
| WMLES 射线采样 API | 待实现 |
| 湍流入口 YAML 配置 | 待修改 |

---

## 八、Phase 5 — 湍流-热/组分耦合（中期，~3-4 周）

### 目标

将涡粘/涡扩散概念扩展到热输运和组分输运，使湍流传热/传质模拟成为可能。

### 8.1 湍流普朗特数模型 (`dynamics/sgs/turbulent_prandtl.hpp`)

**物理：** 涡热扩散率 α_t = ν_t / Pr_t，其中 Pr_t ≈ 0.85–0.9（典型值）。

修改 `SgsDecorator` 或新增 `SgsThermalDecorator`，在计算 ν_t 后同步计算 α_t 并注入温度分布的有效弛豫时间：

$$ \tau_{T,eff} = \tau_T + 3 \cdot \alpha_t $$

**工作量：** ~200 行

### 8.2 湍流施密特数模型 (`dynamics/sgs/turbulent_schmidt.hpp`)

**物理：** 涡组分扩散率 D_t = ν_t / Sc_t，其中 Sc_t ≈ 0.7（典型值）。

用于多组分/被动标量输运的湍流模拟。

**工作量：** ~150 行

### 8.3 SGS 热装饰器 (`dynamics/sgs/sgs_thermal_decorator.hpp`)

扩展 `SgsDecorator`，使其能够：
1. 接收热分布的 MacroView/MacroView
2. 在 `relax()` 中同时修改流体和热分布的 τ_eff
3. 通过 CouplingSpec 声明流体→温度的单向耦合

**工作量：** ~250 行

### Phase 5 产物清单

| 产物 | 状态 |
|------|:---:|
| 湍流普朗特数模型 | 待实现 |
| 湍流施密特数模型 | 待实现 |
| SGS 热装饰器 | 待实现 |
| ThermalConvectionModel 湍流耦合 | 待修改 |
| 热湍流验证示例 | 待实现 |

---

## 九、Phase 6 — 验证案例与高级诊断（长期，~6-8 周）

### 目标

建立标准湍流验证案例库和高级湍流分析工具。

### 9.1 湍流验证案例

| Benchmark | 配置 | 验证目标 | 参考数据 |
|-----------|------|---------|---------|
| 衰减各向同性湍流 (DIT) | 128³, Re_λ ≈ 70 | 能谱 E(k) ∝ k⁻⁵⸍³, 能量衰减率 | Comte-Bellot & Corrsin (1971) |
| 湍流槽道流 | Re_τ = 180/395/590 | ⟨u⟩⁺, u'_rms, v'_rms, w'_rms, -⟨u'v'⟩ | Kim et al. (1987), Moser et al. (1999) |
| 后台阶流 | Re_h = 5100 | 再附长度 X_r/h | Jovic & Driver (1994) |
| 周期山状流 | Re = 10595 | 分离泡大小、速度剖面 | ERCOFTAC 基准 |
| 方柱绕流 | Re = 22000 | Cd_mean, Cd_rms, Cl_rms, St | Lyn et al. (1995) |
| 平板湍流边界层 (TBL) | Re_θ ≈ 4000 | C_f, 形状因子 H, 速度亏损律 | Wieghardt (1944) |

### 9.2 高级湍流诊断工具

| 工具 | 文件 | 说明 |
|------|------|------|
| **湍动能谱 E(k)** | `observers/energy_spectrum.hpp` | 3D FFT → 球壳平均 → E(k)，验证 Kolmogorov 标度 |
| **涡识别** | `observers/vortex_identification.hpp` | Q-criterion, λ₂-criterion, Δ-criterion 三种方法 |
| **两点空间相关** | `observers/two_point_correlation.hpp` | R_{uu}(r), R_{vv}(r)；积分尺度 L_{11} |
| **POD 模态分解** | `observers/pod.hpp` | 快照 POD (SVD)，提取含能相干结构 |
| **湍流统计量** | `observers/turbulence_statistics.hpp` | 偏斜因子 S(u')、平坦因子 F(u')、速度增量 PDF |
| **Taylor 微尺度** | `observers/taylor_microscale.hpp` | λ = √(15ν u'_rms²/ε) |
| **湍流耗散率** | `observers/dissipation_rate.hpp` | ε = 2ν ⟨s_{ij} s_{ij}⟩ 或从能谱估算 |

### 9.3 验证自动化脚本

在 `tools/` 下新增湍流验证套件：
- 自动运行 benchmark → 提取关键物理量 → 与参考数据对比 → 生成验证报告
- 集成到 CI（可选）

### Phase 6 产物清单

| 产物 | 状态 |
|------|:---:|
| 6 个湍流验证案例 (YAML + 参考数据) | 待实现 |
| 7 个高级诊断工具 | 待实现 |
| 验证自动化脚本 | 待实现 |

---

## 十、风险与缓解

| 风险 | 等级 | Phase | 缓解措施 |
|------|:---:|-------|------|
| Dynamic Smagorinsky 负涡粘导致数值不稳定 | 🟡 中 | 1 | 空间平均 + 裁剪 (C_s ≥ 0)；可回退到标准 Smagorinsky |
| GPU SGS kernel 寄存器溢出（D3Q27 + WALE） | 🟡 中 | 2 | 分步计算 ν_t；必要时限制 block 线程数 |
| RANS 壁面边界条件实现复杂度 | 🟡 中 | 3 | 参考 OpenFOAM 壁面函数实现；先用低 Re 数验证 |
| k-ε/k-ω 模型数值刚性问题 | 🟡 中 | 3 | 使用源项线性化；负 k/ε/ω 做下界裁剪 |
| SEM 入口生成的计算开销 | 🟢 低 | 4 | 涡旋数 N 可调（典型值 100-500）；入口面通常仅占全场 1-5% |
| WMLES 与周期性边界的兼容性 | 🟢 低 | 4 | 只在固体壁面标记处启用，跳过周期性面 |
| 多分布 RANS 的显存压力 | 🟢 低 | 3 | 单方程 SA 模型作为轻量备选；未来考虑 A-A 单缓冲 |

---

## 十一、与其他开发路线的交叉依赖

| 依赖 | 影响 | 建议 |
|------|------|------|
| **GPU 后端 Phase 1-2** (`__host__ __device__` 共享) | Phase 2 (GPU SGS) 必须等 GPU 数学库 `__device__` 化 | 已完成 (commit `5c1d426`) |
| **A-A 单缓冲** (GPU Phase 4) | RANS 多分布的内存需求可通过 A-A 减半 | 非阻塞，可先后实施 |
| **多相流 (Shan-Chen)** | 湍流 + 多相流耦合（如雾化模拟）是更远期目标 | Phase 6+ 事项 |
| **IBM (浸入边界法)** | IBM + 湍流壁面模化的交互 | 远期 (BL1+BL3) |
| **MPI 域分解** (`communication/`) | 大尺度湍流 DNS/LES 需要多 GPU | `communication/` 模块成熟后启用 |

---

## 十二、里程碑与交付规划

```
Month 1          Month 2          Month 3          Month 4-5        Month 6+
[Phase 1]       [Phase 2]        [Phase 3]         [Phase 4]        [Phase 5+6]
 LES 完善        GPU SGS          RANS 体系         边界与壁面       耦合与验证
                                                    
 M1: 交付       M2: 交付         M3: 交付           M4: 交付         M6: 交付
 Dynamic Smag.  GPU SGS kernel   k-ε + SA           SEM + 壁面函数   热耦合 + DIT
 Vreman         + 验证           RANS Physics       DFG + WMLES     槽道流 + 后台阶
 YAML 连线                                        射线采样 API     E(k) + POD
 单元测试
```

### 各阶段成功标准

| Phase | 成功标准 |
|-------|---------|
| 1 | 所有新增 SGS 模型通过单元测试；Dynamic Smagorinsky 在 DIT 测试中 C_s 自适应 |
| 2 | GPU SGS 与 CPU 结果误差 < 1e-6；`compute-sanitizer` 无报警 |
| 3 | 湍流槽道流 ⟨u⟩⁺ 与 DNS 数据误差 < 5%；后台阶再附长度误差 < 10% |
| 4 | SEM 入口生成的雷诺应力与目标偏差 < 5%；壁面函数在 log 区恢复正确 u⁺ |
| 5 | 湍流 Rayleigh-Bénard 对流的 Nu-Ra 标度律正确 |
| 6 | 所有 benchmark 自动运行；验证报告自动生成 |

---

## 附录 A：I/O 数据流（湍流扩展视角）

```
YAML 配置
  │
  ├── Physics.Model: "IsothermalFlow" / "KepsilonRANS" / ...
  ├── Physics.Sgs: "Smagorinsky" / "Wale" / "DynamicSmagorinsky" / "Vreman"
  ├── Physics.SmagorinskyCs: 0.12       ← 新连线
  ├── Physics.WaleCw: 0.4               ← 新连线
  ├── Physics.VremanCv: 0.07            ← 新增
  ├── Physics.TurbulenceModel: "Kepsilon" ← 新增
  │     TurbulenceParams:
  │       Cmu: 0.09
  │       Ce1: 1.44
  │       ...
  ├── Zones: ...
  │     boundary: "TurbulentInlet"       ← 新增边界类型
  │       method: "SEM"
  │       turbulence_intensity: 0.05
  │       integral_length: 0.1
  │       reynolds_stress_tensor: [...]  ← 可选
  │     boundary: "WallFunction"         ← 新增边界类型
  │       roughness: 0.0
  └── Observers:
        - type: "EnergySpectrum"         ← 新增
        - type: "VortexIdentification"   ← 新增
        - type: "POD"                    ← 新增
```

## 附录 B：文件清单对照

| 状态 | 文件 | Phase |
|:---:|------|:---:|
| ✅ | `dynamics/sgs/smagorinsky.hpp` | — |
| ✅ | `dynamics/sgs/wale.hpp` | — |
| ✅ | `dynamics/sgs/sgs_decorator.hpp` | — |
| ✅ | `dynamics/sgs/smagorinsky_dynamics.hpp` | — |
| ✅ | `dynamics/sgs/wale_dynamics.hpp` | — |
| ❌ | `dynamics/sgs/dynamic_smagorinsky.hpp` | 1 |
| ❌ | `dynamics/sgs/vreman.hpp` | 1 |
| ❌ | `dynamics/sgs/vreman_dynamics.hpp` | 1 |
| ❌ | `src/backend/gpu_sgs_collision.cu` (实现) | 2 |
| ❌ | `dynamics/rans/rans_decorator.hpp` | 3 |
| ❌ | `dynamics/rans/adr_source.hpp` | 3 |
| ❌ | `dynamics/rans/k_epsilon.hpp` | 3 |
| ❌ | `dynamics/rans/k_omega_sst.hpp` | 3 |
| ❌ | `dynamics/rans/spalart_allmaras.hpp` | 3 |
| ❌ | `physics/turbulent_flow.hpp` | 3 |
| ❌ | `boundaries/inlet_outlet/turbulent_inlet/sem.hpp` | 4 |
| ❌ | `boundaries/inlet_outlet/turbulent_inlet/dfg.hpp` | 4 |
| ❌ | `boundaries/wall/wall_function.hpp` | 4 |
| ❌ | `domain/wall_raycast.hpp` | 4 |
| ❌ | `dynamics/sgs/turbulent_prandtl.hpp` | 5 |
| ❌ | `dynamics/sgs/turbulent_schmidt.hpp` | 5 |
| ❌ | `dynamics/sgs/sgs_thermal_decorator.hpp` | 5 |
| ❌ | `observers/energy_spectrum.hpp` | 6 |
| ❌ | `observers/vortex_identification.hpp` | 6 |
| ❌ | `observers/two_point_correlation.hpp` | 6 |
| ❌ | `observers/pod.hpp` | 6 |
| ❌ | `observers/turbulence_statistics.hpp` | 6 |
| ❌ | `observers/taylor_microscale.hpp` | 6 |
| ❌ | `observers/dissipation_rate.hpp` | 6 |
| ❌ | `tests/test_sgs.cpp` | 1 |
| ❌ | `tests/test_rans.cpp` | 3 |
| ❌ | `tools/turbulence_benchmark.py` | 6 |
