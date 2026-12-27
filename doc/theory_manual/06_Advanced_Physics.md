# 06. 复杂物理模型 (Advanced Physics)

## 理论基础

原生的 LBM 主要处理单相、等温不可压缩流体。为了求解实际工程中的复杂问题（例如油水气多相流、相变热流、对流传热等），我们需要在分布函数演化中添加“外力项 (Force terms)”或多维标量场。

### 1. Shan-Chen 多相流伪势模型
Shan-Chen (SC) 模型通过在节点间引入“伪势”相互作用力，引发流体自发地相分离（如气泡和液滴）。

相互作用力定义为：
$$ \mathbf{F}(\mathbf{x}, t) = -G \psi(\mathbf{x}, t) \sum_{i} w_i \psi(\mathbf{x} + \mathbf{c}_i \Delta t, t) \mathbf{c}_i $$
其中 $G$ 为作用强度（负值代表吸引，控制表面张力），$\psi$ 为有效密度（伪势函数），通常由真实密度及状态方程 (Equation of State, EOS) 给出：
$$ \psi(\rho) = \sqrt{\frac{2(p(\rho) - c_s^2 \rho)}{G c_s^2}} $$

为了将这个力引入流体，在宏观速度中会添加动量转移，并使得流体局部失去平衡从而发生相变。

### 2. 润湿边界（接触角控制）
在 SC 模型中，通过为固体节点人为指定一个伪势值 $\psi_{wall}$ 可以控制流体在墙壁上的润湿性（亲水或疏水）。

### 3. 热对流与 Boussinesq 假定
Boussinesq 近似用于不可压缩温差驱动流动。温度作为标量被耦合到流体的体力中：
$$ \mathbf{F}_b = \rho \mathbf{g} \beta (T - T_{ref}) $$

配置项 `Physics.g_beta` 为可选字段，默认值 `0` 表示不显式给定浮力系数：此时由瑞利数关系 $\beta g = Ra \cdot \nu \cdot \alpha / (\Delta T \cdot H^3)$ 推导，其中 $H$ 取全局域高度（不含 halo，与块划分无关）。当 `Physics.g_beta` 配置为正值时，该值直接作为浮力系数使用，优先于上述公式推导结果。两种来源最终解析为同一份耦合系数，Boussinesq 耦合与初始化日志都读取这一结果。

`ThermalConvection` 目前只支持 `Physics.Representation: Pdf`。`Moment` 路径尚未实现温度标量的对流-扩散输运与热壁面演化，运行下去只会把初始温度作为静态浮力源；因此 `ThermalConvection + Moment` 会在配置阶段被明确拒绝并提示改用 `Pdf`，不会静默运行。通用的 `Moment` 流体与 `BoussinesqCoupling` 组合能力仍在 scheme 层保留。

---

## 💻 代码映射 (Code Mapping)

> **核心文件**：
> - [shan_chen_force_sweep.hpp](../../include/OpenCAL/dynamics/multiphase/shan_chen/shan_chen_force_sweep.hpp)
> - [interaction_registry.cpp](../../src/pipeline/interaction_registry.cpp)
> - [boussinesq_coupling.hpp](../../include/OpenCAL/dynamics/multi_distribution/thermal/boussinesq_coupling.hpp)

### Shan-Chen 的代码实现（Phase A 力 Sweep）
由于计算 $\mathbf{F}(\mathbf{x}, t)$ 需要访问周围邻居的 $\psi$，它不能只在一个节点的碰撞过程中完成（否则会出现读写竞争与依赖问题）。因此作用力被实现为一个独立的 `ISweep`，由调度器在碰撞前的 Phase A 执行：

```cpp
template <typename Lattice, typename EOS>
class ShanChenForceSweep final : public core::ISweep {
public:
    void execute(int /*parity*/, core::Index /*step*/) override {
        // 第一步：计算整个网格（流体+固体）的 psi 值
        // 固体节点被赋予设定的 wall_psi_

        // 第二步：遍历流体节点，通过 Lattice::c 和邻居索引，加权收集周边的 psi
        // 计算得到的 F（含重力与 Guo 稳定性裁剪）写入全局 ForceView
    }
};
```

流体的碰撞与迁移仍由 `PullEngine` 负责；它只从 ForceView 读取力并施加 Guo 氏力偏移。作用力与碰撞因此完全解耦，调度器按阶段组合二者。

### Registry 解析
在 `lbm_parameters.yaml` 的 `Physics.Model: Pseudopotential` 中，`interaction_registry.cpp` 完成自动装配：
```cpp
d.scheme->set_force_field(&d.force_view.value());
auto sweep = std::make_shared<ShanChenForceSweep<L, ShanChenEOS>>(
    pdfs, *d.macro_view, *sim.flag_field, *d.force_view, eos, G, wall_psi,
    gravity, 1, fluid_span);
sim.sweep_host->add_sweep(SweepPhase::PreCollision, std::move(sweep));
// 不再包装或替换分布自身的 scheme
```

> 📖 **下一步**：[07. Execution Pipeline & Data Flow](07_Execution_Pipeline.md) 将这些物理模型串联为完整的三阶段调度与数据流，展示从 `main()` → YAML → `compile()` → `execute_step()` → `gather_then_collapse()` 的完整调用栈。

---

## 4. ZCS 相容且守恒相场模型 (Consistent & Conservative Phase Field Model)

为了解决传统多相流 LBM 在大密度比（如 $1000:1$ 水-气）下由于质量不守恒引发的界面数值不稳定性，OpenCAL++ 实现了 Zhan-Chai-Shi (2022) 提出的相容且守恒相场模型。

### 4.1 物理控制方程
模型由相场方程（Allen-Cahn 或 Cahn-Hilliard）与相容重构的 Navier-Stokes 方程组成。为满足质量与动量输运的一致性，动量方程的对流项中引入了界面扩散引起的额外动量通量 $\mathbf{m}^{\phi C} \mathbf{u}$：
$$ \frac{\partial(\rho\mathbf{u})}{\partial t} + \nabla\cdot(\rho\mathbf{u}\mathbf{u} + \mathbf{m}^{\phi C}\mathbf{u}) = -\nabla p + \nabla\cdot\mu[\nabla\mathbf{u} + (\nabla\mathbf{u})^T] + \mathbf{F} $$
其中 $\mathbf{m}^{\phi C} = -\frac{d\rho}{d\phi} M_\phi \mathbf{D}(\phi)$。

### 4.2 💻 代码映射 (Code Mapping)
> **核心文件**：
> - [zcs_equilibrium.hpp](../../include/OpenCAL/dynamics/multiphase/phase_field/zcs_equilibrium.hpp) — ZCS 平衡态计算
> - [zcs_bgk_collision.hpp](../../include/OpenCAL/dynamics/multiphase/phase_field/zcs_bgk_collision.hpp) — ZCS 叶节点碰撞算子
> - [zcs_force.hpp](../../include/OpenCAL/dynamics/multiphase/phase_field/zcs_force.hpp) — ZCS 一致力源项计算
> - [phase_field_coupling.cpp](../../src/dynamics/multiphase/phase_field/phase_field_coupling.cpp) — 预碰撞扫掠

#### A. 界面通量内化于平衡态二阶矩
为保持 LBM 的纯显式计算高效特性（避免在源项中隐式计算速度梯度），ZCS 模型将 $\mathbf{m}^{\phi C}\mathbf{u}$ 作为内禀对流的一部分塞入平衡态分布函数 $g_i^{eq}$ 的二阶矩项中。
在 `ZcsEquilibrium::compute` 中，定义二阶张量 $\mathbf{Q}$ 并计算双点乘（Frobenius 乘积） $\mathbf{Q} : (\mathbf{c}_i\mathbf{c}_i - c_s^2\mathbf{I})$：
```cpp
// Q_ab = ρ * u_a * u_b + m^(φC)_a * u_b
core::real_t Q_ab = rho * u[a] * u[b] + m_phi_c[a] * u[b];
```
双点乘在代码中拆分为迹的偏差 `dev = Q_cc - cs2 * Q_trace` 并通过模板展开：
```cpp
core::real_t dev = Q_cc - cs2 * Q_trace;
s_i = w_i * (c_dot_ru / cs2 + dev / (2.0 * cs2 * cs2));
```

#### B. 一致力源项简化 (`ZcsForce`)
由于修改了平衡态，泰勒展开会引入非物理截断误差。`ZcsForce` 借助论文的 Remark 3 简化方案（低马赫数下误差在 $O(Ma\Delta t)$ 以内），将二阶矩 $\mathbf{M}_{2F}$ 逼近为：
$$ \mathbf{M}_{2F} \approx \mathbf{u}\mathbf{F} + \mathbf{F}\mathbf{u} $$
并在 `ZcsForce::compute_source_term` 中施加相应的力修正源项。

---

## 5. 亚格子湍流模型 (Subgrid-scale Turbulence Models)

对于高雷诺数流动，OpenCAL++ 在组合子碰撞框架下集成了大涡模拟 (LES) 亚格子尺度 (SGS) 湍流模型。

### 5.1 理论基础
SGS 模型通过在流体分子粘度 $\nu_0$ 上叠加一个局部涡粘度（Eddy Viscosity） $\nu_t$ 来模拟亚格子脉动产生的耗散：
$$ \nu_{total} = \nu_0 + \nu_t $$
相应的松弛频率变为 $\omega_{total} = 1 / (\tau_0 + \tau_t)$。

* **Smagorinsky 模型**：
  $$ \nu_t = (C_s \Delta x)^2 |\bar{S}| $$
  其中 $|\bar{S}| = \sqrt{2\bar{S}_{ij}\bar{S}_{ij}}$ 是应变率张量的模。
* **WALE 模型**：
  $$ \nu_t = (C_w \Delta x)^2 \frac{(s_{ij}^d s_{ij}^d)^{3/2}}{(\bar{S}_{ij}\bar{S}_{ij})^{5/2} + (s_{ij}^d s_{ij}^d)^{5/4}} $$
  其中 $s_{ij}^d$ 是速度梯度张量的对称平方和。WALE 的优势在于在壁面剪切流层流区其涡粘度能自发降为 0（满足 $y^3$ 渐近特征），无需壁面函数。

### 5.2 💻 代码映射 (Code Mapping)
SGS 涡粘度的计算和叠加均通过碰撞组合子 `AddSGS` 装饰在基础碰撞算子外层：
> **核心文件**：
> - [smagorinsky_sgs.hpp](../../include/OpenCAL/dynamics/sgs/smagorinsky_sgs.hpp) — Smagorinsky 涡粘度计算
> - [wale_sgs.hpp](../../include/OpenCAL/dynamics/sgs/wale_sgs.hpp) — WALE 涡粘度计算
> - [add_sgs.hpp](../../include/OpenCAL/dynamics/combinator/add_sgs.hpp) — SGS 叠加组合子

在 `AddSGS` 算子的执行中，首先提取局部的应变率张量 $\bar{S}_{ij}$（从非平衡态二阶矩 $f_i - f_i^{eq}$ 自动重构），然后调用具体 SGS 策略（`SmagorinskySgs` 或 `WaleSgs`）的静态方法计算出相应的 `tau_t`，并修改松弛频率参数传递给基础碰撞算子：
```cpp
real_t nu_t = SgsPolicy::compute_nu_t(f_in, rho, u, ...);
real_t tau_total = tau_phys + nu_t / cs_sq;
// 动态覆写 tau 参数后，委托给 BaseOp 执行碰撞
```
通过这种高度内联的方式，SGS 计算完全零虚函数开销，且能与任意 LBM 碰撞模型（BGK, MRT, TRT 等）进行无缝组合。

