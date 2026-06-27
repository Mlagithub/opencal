# 计划：复现 ZCS 论文全部 5 个基准案例

## 背景

ZCS 论文（Zhan, Chai, Shi 2022, arXiv:2111.00847v1）提出了 5 个基准案例来验证一致守恒相场 LBM。当前 OpenCAL++ 代码实现了部分功能，存在多个公式层面的差距。前期调试确定：(a) well-balanced 初始化将虚假流降低 78×，(b) M=5 是圆形液滴最优值，(c) 已修复两个 bug（压力公式 τ→0.5、well-balanced 两遍初始化）。

目标：系统性地消除所有公式差距，为全部 5 个案例生成 YAML 配置及所需代码。

## 五个案例

| # | 案例 | 方程 | 关键难点 | 论文章节 |
|---|------|------|---------|---------|
| 1 | 方形液滴变形 | CH | CH 方程、1000:1 密度比、尖角初始化 | §4.1 |
| 2 | 分层泊肃叶流 | AC | 体力驱动、解析解验证 | §4.2 |
| 3 | 理想壁面液滴铺展 | AC | 润湿边界条件、接触角测量 | §4.3 |
| 4 | Rayleigh-Taylor 不稳定性 | CH | 均值密度重力、扰动初始化 | §4.4 |
| 5 | 溃坝 | AC | 逆线性粘度、梯形障碍物 | §4.5 |

## 公式差距（来自代码分析）

### 严重 — 阻塞所有案例
1. **相场格子 D2Q5→D2Q9**：论文两个分布都用 D2Q9。代码用 D2Q5 做标量。D2Q9 提供 4 阶各向同性 Laplacian，D2Q5 仅 2 阶。修复：`phasefield.hpp` 中模型注册从 `PhaseFieldModel<D2Q9,D2Q5>` 改为 `PhaseFieldModel<D2Q9,D2Q9>`。

2. **BGK 替代 MRT**：论文使用 MRT，s_g¹=s_g²=s_g⁴=s_g⁶=1.0（非流体动力矩完全松弛）。代码用 BGK（所有矩相同 ω）。这导致非流体动力矩有 O(1) 误差。延后处理——BGK+D2Q9 应先能验证数学正确性。

3. **Cahn-Hilliard 未实现**：代码仅有 AC 源项（`ChemicalPotentialSource`）。CH 需要 `ChemicalPotentialCHSource`（用 ∇μ 替代 λn）。案例 1 和 4 需要 CH。

### 高 — 影响多个案例
4. **润湿 BC 符号可能反了**：`wetting_boundary.cpp` 55 行使用 `+` 而论文 Eq.56 使用 `-`。需通过案例 3 验证。

5. **逆线性粘度缺失**：论文 Eq.26：`1/ν 按 φ 线性插值`。溃坝（案例 5）使用。代码只有单一 τ。需要通过 ExtraDataView 标量场支持逐节点 τ(φ)。

6. **RTI 重力偏移缺失**：论文 Eq.601：`F = (ρ - ρ_mean)·g`。代码使用 `F = ρ·g`。导致虚假的整体加速。

### 中等 — 特定案例
7. **无 CH 源项**（案例 1、4）
8. **无泊肃叶解析解验证器**（案例 2）
9. **无接触角观测器**（案例 3）
10. **无 D_u^rms / S_m^rms 观测器**（案例 1）
11. **方形液滴配置 β,κ,ρ 比错误**（案例 1）
12. **无梯形障碍物几何**（案例 5）
13. **ZCS 平衡态 ρ₀=0 vs 论文 ρ₀=1**

## 实现计划 — 4 个阶段

### 阶段 1：基础修复（解决阻塞所有案例的问题）

**1.1 相场格子 D2Q5→D2Q9**
- 文件：`include/OpenCAL/physics/phasefield.hpp` ~568-580 行
- 修改模板注册：`PhaseFieldModel<D2Q9,D2Q5>` → `PhaseFieldModel<D2Q9,D2Q9>`
- 3D 同理：`D3Q19,D3Q19` 和 `D3Q27,D3Q27`
- 验证 `ScalarBgkCollision<D2Q9>`、`ChemicalPotentialSource<D2Q9>`、`PhaseFieldCoupling<D2Q9>` 编译通过
- 更新 `wetting_boundary.cpp` 模板实例化

**1.2 修复润湿 BC 符号**
- 文件：`src/dynamics/multiphase/phase_field/wetting_boundary.cpp` 55 行
- 论文 Eq.56：`n·∇φ = -ξ cos(θ) (φ-φ_A)(φ-φ_B)`
- 离散化：`(φ_fluid - φ_wall)/Δx = -ξ cos(θ) f(φ_wall)`
- Anti-bounce-back：`φ_target = φ_wall - Δx ξ cos(θ) f(φ_wall)`（负号）
- 当前代码用 `+`——如验证确认，改为 `-`

**1.3 CH 接口厚度定义**
- 文件：`include/OpenCAL/physics/phasefield.hpp` init_fields
- AC 平衡态：W = √(2κ/β) — 已正确
- CH 平衡态：W = √(κ/β) — 需要分支
- 当 `equation_ == "CahnHilliard"` 时使用 W_CH = √(κ/β)

**1.4 修复方形液滴 YAML 参数**
- 文件：`examples/configs/phasefield_square_drop_2d.yaml`
- 匹配论文：β=0.00625, κ=0.000005, ρ 比 1000:1, 域 [-1,1]²
- 需要阶段 1.1（D2Q9）和阶段 3（CH）完成后才能工作

### 阶段 2：AC 方程案例（2 + 3）

**2.1 分层泊肃叶流配置**
- 新文件：`examples/configs/phasefield_poiseuille_2d.yaml`
- 网格：10×100, x 方向周期, 顶底 bounce-back
- 体力 G_x 通过 `Physics.BodyForce`，水平界面在 y=0.5
- 密度比：10, 100, 1000

**2.2 泊肃叶解析解验证器**
- 新文件：`include/OpenCAL/observers/poiseuille_validator.hpp`, `.cpp`
- 模式：参照 `KineticEnergy` 观测器
- 计算论文 Eq.434-436 的 U_e(y)，通过 global_sum 报告 Err_u

**2.3 PhaseFieldModel 体力注入**
- 文件：`include/OpenCAL/physics/phasefield.hpp` configure()
- 读取 `Physics.BodyForce`（PhysicsSpec 中已存在），传递给流体动力学
- 注意：`simulation.cpp` 430-435 行已注入 body_force——验证 PhaseField 路径使用它

**2.4 液滴铺展配置**
- 新文件：`examples/configs/phasefield_droplet_spreading_2d.yaml`
- 半圆 R₀=35 在底壁上，周期 x，无通量顶
- 接触角：30°, 45°, 60°, 90°, 120°, 150°
- ρ=1000:1, μ 比=100:1, W=5, dx=1

**2.5 接触角观测器**
- 新文件：`include/OpenCAL/observers/contact_angle_observer.hpp`, `.cpp`
- 在壁面附近找到 φ=0 轮廓，计算 H 和 L
- 报告 θ = 2·arctan(2H/L) 及解析比较

**2.6 可变粘度基础设施**（与阶段 4 共享）
- 文件：`phasefield.hpp`, `phase_field_coupling.hpp/.cpp`, `bgk_param_interface.hpp`
- 向流体分布添加 `viscosity` 标量场
- 耦合写入 `τ(φ) = τ_A + (τ_B-τ_A)(φ-φ_A)/(φ_B-φ_A)` 到标量
- BGK 碰撞从 ExtraDataView 读取逐节点 τ
- 初始可用均匀粘度跑通 AC 案例，复杂实现延后

### 阶段 3：CH 方程案例（1 + 4）

**3.1 Cahn-Hilliard 源项**
- 新文件：`include/OpenCAL/dynamics/multiphase/phase_field/chemical_potential_ch_source.hpp`
- 模式：与 `ChemicalPotentialSource` 平行，但使用 ∇μ 替代 λn
- 源项：`S_i = -M·ω/cs² · w_i · (c_i · ∇μ)`
- ExtraDataView 句柄用于 ∇μ 分量

**3.2 CH 耦合修改**
- 文件：`src/dynamics/multiphase/phase_field/phase_field_coupling.cpp`
- 耦合循环中：对邻居 μ 值计算 ∇μ（与 ∇φ 相同模板）
- 添加 SoA 存储：`grad_mu_x_`, `grad_mu_y_`, `grad_mu_z_`
- 添加访问器 `grad_mu_data(int d)` 用于 ExtraDataView 注册
- 在 `interaction_registry.cpp` 为 CH 模式注册 ∇μ 通道

**3.3 PhaseFieldModel 接入 CH**
- 文件：`include/OpenCAL/physics/phasefield.hpp` init_fields()
- 当 `equation_ == "CahnHilliard"`：使用 `ChemicalPotentialCHSource` 替代 `ChemicalPotentialSource`
- 注册 ∇μ ExtraDataView 句柄
- 注意：CH 使用与 AC 相同的 τ_φ = M/cs² + 0.5（相同扩散时间尺度）

**3.4 方形液滴 CH 配置**（续 1.4）
- 更新 `phasefield_square_drop_2d.yaml`，正确 β,κ + Equation: "CahnHilliard"
- 添加收敛观测器，目标 D_u^rms < 1e-8 和 S_m^rms < 1e-3

**3.5 D_u^rms 和 S_m^rms 观测器**
- 新文件：`rms_velocity_observer.hpp/.cpp`, `mass_conservation_observer.hpp/.cpp`
- D_u^rms：使用应变率张量的速度散度，√(⟨|∇·u|²⟩)
- S_m^rms：使用一致质量通量，√(⟨∂_t ρ + ∇·m^CC⟩²)

**3.6 RTI 配置 + 扰动初始化**
- 新文件：`examples/configs/phasefield_rayleigh_taylor_2d.yaml`
- 网格：150×600, At=0.5（ρ 比 3:1）, Re=3000, Pe=105
- 初始界面：`h(x) = 2d + 0.1d·cos(2πx/d)`，带相场 tanh 平滑
- 修改 `init_fields`：当 `rti_amplitude > 0` 时支持扰动初始化

**3.7 均值密度重力偏移**
- 文件：`phase_field_coupling.cpp` 230 行
- 改动：`F[gravity_dir] += (rho - ρ_mean) * gravity`
- ρ_mean = (ρ_A + ρ_B)/2 存储为成员

### 阶段 4：溃坝（案例 5）

**4.1 梯形障碍物几何**
- 方案A：多个小 Box 的并集近似斜面
- 方案B：新的 `TrapezoidIndicator` 预处理类
- 在 `add_zones_to_pipeline` 中注册几何类型 "Trapezoid"

**4.2 逆线性粘度**
- 续自 2.6 基础设施
- 论文 Eq.26：`1/ν(φ) = (φ-φ_B)/(φ_A-φ_B)·(1/ν_A - 1/ν_B) + 1/ν_B`
- 逐节点计算 `τ(φ) = 0.5 + 3·ν(φ)`，写入粘度标量场
- 流体碰撞从 ExtraDataView 读取逐节点 τ

**4.3 溃坝配置**
- 新文件：`examples/configs/phasefield_dam_break_2d.yaml`
- 水/空气属性：ρ_w=998, ρ_a=1.2, σ=0.073, μ_w/μ_a=56
- 域：0.2×0.1 m，适当分辨率
- 初始水柱：Box [0, a]×[0, a], a=0.05
- 右壁梯形障碍物
- 壁面接触角 90°，向下重力

## 验证计划

每个案例对照论文结果验证：
1. **方形液滴**：稳态 D_u^rms ≈ 5.9×10⁻⁹，S_m^rms ≈ 1.6×10⁻⁴
2. **泊肃叶流**：所有密度比 Err_u < 9×10⁻³
3. **液滴铺展**：预测 θ 与理论值误差在 ~1° 内
4. **RTI**：气泡/尖钉位置匹配 Fig.8-9
5. **溃坝**：前沿位置 L/a 和高度 H/a 匹配 Fig. 21-22

## 主要修改文件

- `include/OpenCAL/physics/phasefield.hpp` — 方程切换、初始化、动力学创建
- `src/dynamics/multiphase/phase_field/phase_field_coupling.cpp` — CH 耦合、可变粘度、重力偏移
- `src/dynamics/multiphase/phase_field/wetting_boundary.cpp` — 符号修复
- `include/OpenCAL/dynamics/registered_models.hpp` — 新动力学注册

## 新建文件

- `include/OpenCAL/dynamics/multiphase/phase_field/chemical_potential_ch_source.hpp`
- `include/OpenCAL/observers/{poiseuille_validator,contact_angle,rms_velocity,mass_conservation}_observer.hpp`
- `examples/configs/phasefield_{poiseuille,droplet_spreading,rayleigh_taylor,dam_break}_2d.yaml`
