# OpenCAL 碰撞模型组合子模式设计方案

---

## 目录

1. [问题分析](#1-问题分析)
2. [设计目标与原则](#2-设计目标与原则)
3. [核心概念定义](#3-核心概念定义)
4. [组合子库](#4-组合子库)
5. [统一 CPU/GPU 路径](#5-统一-cpugpu-路径)
6. [注册与调度系统](#6-注册与调度系统)
7. [性能分析](#7-性能分析)
8. [示例：模型定义 Before/After](#8-示例模型定义-beforeafter)
9. [已知限制与待解决问题](#9-已知限制与待解决问题)
    - [附录 A: 文件组织](#附录-a-文件组织)
    - [附录 B: 对其他模块的影响分析](#附录-b-对其他模块的影响分析)
    - [附录 C: 关键决策记录](#附录-c-关键决策记录)

---

## 1. 问题分析

### 1.1 当前架构

OpenCAL 当前的碰撞模型系统采用**双重实现**模式：

```
CPU 路径:                            GPU 路径:
IDynamics (虚基类)                    RelaxOp (__host__ __device__ 仿函数)
    │                                     │
    ├── BgkDynamics                       ├── BgkRelaxOp
    ├── TrtDynamics                       ├── TrtRelaxOp
    ├── MrtDynamics                       ├── MrtRelaxOp
    ├── CumulantDynamics                  ├── CumulantRelaxOp
    ├── RegularizedDynamics               ├── RegularizedRelaxOp
    ├── SmagorinskyDynamics               ├── SmagorinskyRelaxOp
    └── WaleDynamics                      └── WaleRelaxOp
```

**Force 处理:** 力集成硬编码在两个位置 — (1) `BgkDynamics::relax()` 中的 Guo 速度偏移，(2) `launch_generic_collision_kernel` 中的 Guo 速度偏移。

**SGS 处理:** 两条完全不共享代码的路径 — (3) CPU 端的 `SgsDecorator<L, SgsModel>`（继承 IDynamics，内联 BGK 松弛），(4) GPU 端的 `SmagorinskyRelaxOp` / `WaleRelaxOp`（独立的 `operator()` 仿函数）。

### 1.2 当前架构的结构性问题

| # | 问题 | 影响 |
|---|------|------|
| P1 | **双重实现** — 每个物理模型需要 CPU (`*Dynamics`) 和 GPU (`*RelaxOp`) 两套代码 | 新增模型工作量×2，保持一致性需要人工审查 |
| P2 | **SGS 硬编码 BGK** — `SgsDecorator` 只能包装 BGK，不能与 MRT/TRT/Cumulant 组合 | 无法表达 "MRT + Smagorinsky" 等常用组合 |
| P3 | **Force 集成硬编码** — Guo 速度偏移嵌入在 BGK 类和 GPU kernel 中，EDM/Boussinesq 各有独立路径 | 新增力方案需要在多处修改 |
| P4 | **CPU-only 模型** — `CentralMomentDynamics` 无 GPU 实现 | 功能不对称 |
| P5 | **组合爆炸不可覆盖** — 5 个维度的正交组合产生 162+ 种可能模型，当前手写仅覆盖 ~9 种 | 大量物理上有意义的组合无法使用 |
| P6 | **代码重复** — SGS 的涡粘计算逻辑在 `SgsDecorator::relax()` 和 `SmagorinskyRelaxOp::operator()` 中各写一次 | 维护成本高，bug 修复可能不同步 |

### 1.3 数学基础：LBM 碰撞的统一代数结构

所有 LBM 碰撞模型共享相同的函数形式：

```
f_post = f_pre - Ω · (f_pre - f_eq) + S(force) + C(coupling)
```

其中：
- **Ω** — 松弛算子，在不同空间中实现：
  - 分布空间: `Ω = ω · I` (BGK)
  - 投影空间: `Ω = ω₊ · Π₊ + ω₋ · Π₋` (TRT)
  - 矩空间: `Ω = M⁻¹ · diag(sₖ) · M` (MRT)
  - 累积量空间: `Ω = C⁻¹ · diag(sₖ) · C` (Cumulant)
- **S(force)** — 力源项 (Guo / EDM / 速度偏移)
- **C(coupling)** — 多相/多组分耦合项 (Shan-Chen / 自由能)

**关键的代数闭合性**: 两个碰撞算子的组合仍然是碰撞算子。这意味着可以构建**组合子** (combinator) — 高阶类型函数，接受一个碰撞算子并返回增强后的碰撞算子。

---

## 2. 设计目标与原则

### 2.1 设计目标

| 目标 | 描述 | 衡量标准 |
|------|------|----------|
| G1 | **单一实现** | 每个物理效应只写一次，CPU 和 GPU 共享同一份代码 |
| G2 | **正交组合** | 5 个维度（松弛基、力方案、SGS、多相、矩空间）可任意组合 |
| G3 | **零运行时开销** | 组合在编译期完全展开，生成与手写等价的内联代码 |
| G4 | **可扩展** | 新增力方案/湍流模型仅需实现一个策略类, 与所有现有模型自动组合 |

### 2.2 设计原则

1. **组合优于继承** — 使用模板嵌套而非虚函数多态来构建复杂模型
2. **概念优于接口** — 使用 C++ 概念 (concepts) 约束模板参数，编译期报错而非运行时
3. **策略参数化** — 每个正交维度作为独立的策略类
4. **类型即文档** — 模型定义是自描述的编译期类型别名
5. **统一签名** — 所有组合子满足相同的 6 参数 `(f_in, rho, u, force, d_params, f_out)` 调用约定

---

## 3. 核心概念定义

### 3.1 CollisionOp 统一概念

所有碰撞算子（叶节点和组合子）遵守**统一的 6 参数调用签名**：

```cpp
void operator()(const real_t f_in[], real_t rho, const real_t u[],
                const real_t force[], const void* d_params,
                real_t f_out[]) const;
```

**为什么不区分 5 参数 / 6 参数？**

| 参数 | 有 force 的组合子 | 无 force 的叶节点 | 说明 |
|------|-------------------|-------------------|------|
| `f_in[]` | ✓ 使用 | ✓ 使用 | 分布函数 |
| `rho`   | ✓ 使用 | ✓ 使用 | 密度 |
| `u[]`   | ✓ 使用 | ✓ 使用 | 速度 |
| `force[]` | ✓ 使用（计算 u_eff + 源项） | ✗ 忽略 | 统一签名，`[[maybe_unused]]` |
| `d_params` | ✓ 透传或覆写 | ✓ 使用 | 松弛参数 |
| `f_out[]` | ✓ 写入 | ✓ 写入 | 碰撞后分布 |

- **所有物理动量源项汇入同一个 `force[D]`** — 重力、浮力、多相相互作用、IBM 反馈力均通过 ForceView / body_force 提供，不存在第 7 个参数的场景
- **统一 6 参数消除了**：C++ 名称隐藏、`if constexpr (has_force)` GPU kernel 分派、5↔6 参数桥接样板、概念分裂

#### 3.1a 基础概念：CollisionOp

用户自定义的碰撞算子只需满足此概念。包含调用签名和静态能力声明，**不包含** 组合子之间的内部协议。

```cpp
template <typename T, typename Lattice>
concept CollisionOp = requires(T op,
                                const core::real_t f_in[Lattice::Q],
                                core::real_t rho,
                                const core::real_t u[Lattice::D],
                                const core::real_t force[Lattice::D],
                                const void* d_params,
                                core::real_t f_out[Lattice::Q]) {
    // 统一调用签名
    { op.operator()(f_in, rho, u, force, d_params, f_out) } -> std::same_as<void>;

    // 设备参数类型
    typename T::param_type;

    // 静态能力声明（值语义 — static constexpr 是 prvalue）
    { T::has_force }      -> std::same_as<bool>;
    { T::has_sgs }        -> std::same_as<bool>;
    { T::has_multiphase } -> std::same_as<bool>;
    { T::moment_space }   -> std::same_as<bool>;
    { T::sgs_variant }    -> std::same_as<SgsVariant>;
    { T::force_variant }  -> std::same_as<ForceVariant>;

    // 基础参数访问（供 AddForce 查询 tau/omega/body_force）
    requires requires(const void* params) {
        { op.get_tau(params) }        -> std::same_as<core::real_t>;
        { op.get_omega(params) }      -> std::same_as<core::real_t>;
        { op.get_body_force(params) } -> std::same_as<core::Vector<core::real_t, Lattice::D>>;
    };
};
```

#### 3.1b 扩展概念：ShearAwareCollisionOp

**仅 `AddSGS` 的 BaseCollision 需要满足此概念。** 普通叶节点实现 `CollisionOp` 即可，无需实现剪切感知接口 — 如果用户不打算用 SGS，就完全不需要关心 `get_shear_tau`。

```cpp
template <typename T, typename Lattice>
concept ShearAwareCollisionOp = CollisionOp<T, Lattice> &&
    requires(const void* params, typename T::param_type& p) {
        // 获取基础剪切松弛时间 τ_shear
        { T::get_shear_tau(params) } -> std::same_as<core::real_t>;
        // 修改剪切相关的松弛参数
        { T::modify_shear_params(p, core::real_t{}) } -> std::same_as<void>;
    };

// AddSGS 的约束:
template <typename Lattice, ShearAwareCollisionOp<Lattice> BaseCollision,
          SgsModel SgsModel_>
struct AddSGS : BaseCollision { ... };
```

所有内置碰撞基（BgkCollision、LiftToMomentSpace<*, MrtTransform>、LiftToMomentSpace<*, CumulantTransform>、LiftToMomentSpace<*, TrtTransform>）均同时满足 `CollisionOp` 和 `ShearAwareCollisionOp`。


**参数来源统一视图**：

```
                ┌─────────────────────────────────┐
                │         CollisionOp              │
                │  (f_in, rho, u, force, params)   │
                │              → f_out             │
                └─────────────────────────────────┘
                     ↑          ↑           ↑
                     │          │           │
    GATHER 阶段       │    ForceView /      │
    f_in ← neighbors  │    body_force       │
                      │    (所有动量源)      │
                 compute_rho()         Device*Params
                 compute_velocity()    (松弛率等)
```

### 3.2 ForceScheme 概念

```cpp
/**
 * ForceScheme 概念：力的应用策略。
 */
enum class ForceMode { VelocityShift, SourceTerm };

template <typename T, typename Lattice>
concept ForceScheme = requires {
    { T::mode } -> std::same_as<ForceMode>;
    requires T::mode == ForceMode::VelocityShift || T::mode == ForceMode::SourceTerm;

    // 速度偏移: 给定原始速度 u 和力 F，计算有效速度 u_eff
    requires requires(const core::real_t u[Lattice::D],
                      const core::real_t force[Lattice::D],
                      core::real_t rho, core::real_t tau,
                      core::real_t u_eff[Lattice::D]) {
        { T::compute_effective_velocity(u, force, rho, tau, u_eff) } -> std::same_as<void>;
    } || T::mode == ForceMode::SourceTerm;

    // 源项: 给定 f_eq 和力，计算源项增量
    requires requires(const core::real_t f_in[Lattice::Q],
                      core::real_t rho,
                      const core::real_t u[Lattice::D],
                      const core::real_t force[Lattice::D],
                      core::real_t omega,
                      core::real_t result[Lattice::Q]) {
        { T::compute_source_term(f_in, rho, u, force, omega, result) } -> std::same_as<void>;
    } || T::mode == ForceMode::VelocityShift;
};
```

### 3.3 SgsModel 概念

```cpp
/**
 * SgsModel 概念：亚格子湍流模型。
 *
 * 要求：给定应变率张量 S，返回涡粘系数 nu_t。
 * compute_nu_t 必须为 OPENCAL_HOST_DEVICE。
 */
template <typename T>
concept SgsModel = requires(const T& model,
                            const core::Tensor2<3, core::real_t>& S) {
    { model.compute_nu_t(S) } -> std::same_as<core::real_t>;
};

/**
 * SgsVariant 枚举 — 编译期标识 SGS 模型类型
 */
enum class SgsVariant : int {
    None        = 0,
    Smagorinsky = 1,
    Wale        = 2,
};

/**
 * ForceVariant 枚举 — 编译期标识力方案类型
 */
enum class ForceVariant : int {
    None           = 0,
    Guo            = 1,
    Edm            = 2,
    VelocityShift  = 3,
};
```

### 3.4 MomentTransform 概念

LBM 中矩空间变换分为两类：**固定变换**（MRT、TRT — 矩阵由格点几何决定，与流场无关）和**速度依赖变换**（Cumulant、CentralMoment — 需要以局部速度 u 为中心计算）。两种变换需分别定义概念：

```cpp
// ──── 固定变换 (MRT, TRT) ────
// 变换矩阵 M 是常数 (constexpr), 与宏观量无关。
template <typename T, typename Lattice>
concept FixedMomentTransform = requires {
    // 前向/逆向变换矩阵 (constexpr 常量)
    { T::forward_matrix() } -> std::same_as<const core::Tensor2<Lattice::Q, core::real_t>&>;
    { T::inverse_matrix() } -> std::same_as<const core::Tensor2<Lattice::Q, core::real_t>&>;

    // 变换: 不依赖速度
    requires requires(const core::real_t f[Lattice::Q], core::real_t m[Lattice::Q]) {
        { T::to_moments(f, m) } -> std::same_as<void>;
        { T::to_populations(m, f) } -> std::same_as<void>;
    };

    // 平衡态矩
    requires requires(core::real_t rho, const core::real_t u[Lattice::D],
                      core::real_t m_eq[Lattice::Q]) {
        { T::equilibrium(rho, u, m_eq) } -> std::same_as<void>;
    };

    // 剪切感知接口
    requires requires(const typename T::param_type& p) {
        { T::get_shear_tau(p) } -> std::same_as<core::real_t>;
        { T::modify_shear_params(
            std::declval<typename T::param_type&>(), core::real_t{}) } -> std::same_as<void>;
    };
};

// ──── 速度依赖变换 (Cumulant, CentralMoment) ────
// 不存在常数变换矩阵 — 中心矩和累积量以局部速度 u 为中心计算。
// to_moments 需要速度参数; forward_matrix() 不存在。
template <typename T, typename Lattice>
concept VelocityDependentTransform = requires {
    typename T::param_type;
    // 变换: 需要速度 u (中心矩以 u 为参考)
    requires requires(const core::real_t f[Lattice::Q],
                      const core::real_t u[Lattice::D],
                      core::real_t m[Lattice::Q]) {
        { T::to_moments(f, u, m) } -> std::same_as<void>;
        { T::to_populations(m, f) } -> std::same_as<void>;
    };

    // 平衡态: 在矩空间中定义 (中心矩的平衡态是位置独立的)
    requires requires(core::real_t rho, const core::real_t u[Lattice::D],
                      core::real_t m_eq[Lattice::Q]) {
        { T::equilibrium(rho, u, m_eq) } -> std::same_as<void>;
    };

    // 剪切感知接口 (速度依赖变换同样需要)
    requires requires(const typename T::param_type& p) {
        { T::get_shear_tau(p) } -> std::same_as<core::real_t>;
        { T::modify_shear_params(
            std::declval<typename T::param_type&>(), core::real_t{}) } -> std::same_as<void>;
    };
};
```

**`LiftToMomentSpace` 通过 `if constexpr (Transform::is_velocity_dependent)` 选择正确的调用路径**：
- 固定变换: `to_moments(f, m)` — 无 u 参数
- 速度依赖变换: `to_moments(f, u, m)` — 传入速度 u

---

## 4. 组合子库

### 4.1 组合子分类

```
                    ┌──────────────────────────────────────┐
                    │   CollisionOp 组合子 (编译期组合)    │
                    │                                      │
Layer 0: 叶节点      │  BgkCollision<L>                  │
                    │  RegularizedCollision<L>            │
                    │  (未来: EntropicCollision, ...)      │
                    │                                      │
Layer 1: 矩空间提升  │  LiftToMomentSpace<Collision,      │
                    │      Transform>                     │
                    │                                      │
Layer 2: 物理效应    │  AddForce<Collision, ForceScheme> │
                    │  AddSGS<Collision, SgsModel>       │
                    └──────────────────────────────────────┘

                    ┌──────────────────────────────────────┐
                    │  MultiphaseInteraction (ComposedDynamics 层)  │
                    │                                      │
                    │  NoMultiphase                        │
                    │  ShanChenInteraction<EOS>            │
                    │  FreeEnergyInteraction<EOS>          │
                    │  (未来: 其他多相模型)                │
                    └──────────────────────────────────────┘
```

> 多相流不在此分类中 — 它不是 CollisionOp 组合子，而是与碰撞正交的 `ComposedDynamics` 层策略（§4.8）。

### 4.2 Layer 0: 基础碰撞算子

```cpp
// =============================================================
// 文件: dynamics/combinator/bgk_collision.hpp
// 描述: 最基础的 BGK 碰撞，所有组合子的叶子节点
// =============================================================

template <typename Lattice>
struct BgkCollision {
    // ---- 概念满足声明 ----
    using param_type = DeviceBgkParams;
    static constexpr bool has_force       = false;
    static constexpr bool has_sgs         = false;
    static constexpr bool has_multiphase  = false;
    static constexpr bool moment_space    = false;
    static constexpr SgsVariant sgs_variant   = SgsVariant::None;
    static constexpr ForceVariant force_variant = ForceVariant::None;

    // ---- 状态 ----
    core::real_t omega;  // CPU 路径默认值; GPU 路径被 d_params 覆盖

    // ---- 核心碰撞 (统一 6 参数签名) ----
    OPENCAL_HOST_DEVICE void operator()(
        const core::real_t f_in[],
        core::real_t rho,
        const core::real_t u[],
        [[maybe_unused]] const core::real_t force[],  // 统一签名; BgkCollision 不使用 force
        const void* d_params,
        core::real_t f_out[]) const
    {
        // 参数提取: 优先从 d_params (GPU), 回退到成员变量 (CPU)
        // d_params 指向 DeviceBgkParams — static_cast 安全，因为:
        //   - 叶节点直接使用时: d_params 就是 DeviceBgkParams*
        //   - 被 AddSGS 包装时: AddSGS 在调用前已将 omega 覆写到
        //     DeviceBgkParams 副本的 omega/tau 字段中 (同类型，无 UB)
        core::real_t omega_eff = omega;
        core::real_t tau_eff = core::real_t(1) / omega;
        if (d_params != nullptr) {
            const auto& p = *static_cast<const param_type*>(d_params);
            omega_eff = p.omega;
            tau_eff   = p.tau;
        }

        #pragma unroll
        for (int i = 0; i < Lattice::Q; ++i) {
            core::real_t feq = compute_feq<Lattice>(i, rho, u);
            f_out[i] = f_in[i] - omega_eff * (f_in[i] - feq);
        }
    }

    // ---- 设备参数访问 (供外层组合子如 AddForce / AddSGS 使用) ----
    OPENCAL_HOST_DEVICE static core::real_t get_tau(const void* d_params) {
        if (d_params == nullptr) return core::real_t(0.5);
        return static_cast<const param_type*>(d_params)->tau;
    }
    OPENCAL_HOST_DEVICE static core::real_t get_omega(const void* d_params) {
        if (d_params == nullptr) return core::real_t(2.0);
        return static_cast<const param_type*>(d_params)->omega;
    }
    OPENCAL_HOST_DEVICE static core::Vector<core::real_t, Lattice::D> get_body_force(
        const void* d_params)
    {
        if (d_params == nullptr) return {};
        return static_cast<const param_type*>(d_params)->body_force;
    }

    // ---- 剪切感知接口 (供 AddSGS 使用) ----
    // BGK 的单松弛时间直接就是剪切松弛时间。
    OPENCAL_HOST_DEVICE static core::real_t get_shear_tau(const void* d_params) {
        return get_tau(d_params);  // BGK: τ_shear = τ
    }
    OPENCAL_HOST_DEVICE static void modify_shear_params(
        param_type& p, core::real_t tau_eff)
    {
        p.tau   = tau_eff;          // 覆写 τ
        p.omega = core::real_t(1) / tau_eff;  // 覆写 ω
    }
};

// ──── RegularizedCollision<L> — 叶节点, 非 Transform ─────────────
// Regularized LBM (Latt & Chopard 2006) 不是矩空间变换。其算法:
//   1. 计算非平衡应力 Π_{αβ}^neq
//   2. 重构 f_in_reg = f_eq + (Hermite 投影的 f_neq)
//   3. BGK 碰撞: f_out = f_in_reg - ω·(f_in_reg - f_eq)
// 因此必须实现为独立的叶节点, 不能通过 LiftToMomentSpace 表达。
// =================================================================
template <typename Lattice>
struct RegularizedCollision {
    using param_type = DeviceRegularizedParams;
    static constexpr bool has_force       = false;
    static constexpr bool has_sgs         = false;
    static constexpr bool has_multiphase  = false;
    static constexpr bool moment_space    = false;
    static constexpr SgsVariant sgs_variant   = SgsVariant::None;
    static constexpr ForceVariant force_variant = ForceVariant::None;

    core::real_t omega;

    OPENCAL_HOST_DEVICE void operator()(
        const core::real_t f_in[], core::real_t rho,
        const core::real_t u[],
        [[maybe_unused]] const core::real_t force[],
        const void* d_params, core::real_t f_out[]) const
    {
        const auto* p = static_cast<const param_type*>(d_params);
        core::real_t omega_eff = (d_params != nullptr) ? p->omega : omega;

        // 1) f_eq + 非平衡应力
        core::real_t feq[Lattice::Q];
        core::Tensor2<Lattice::D, core::real_t> Pi;
        for (int i = 0; i < Lattice::Q; ++i) {
            feq[i] = compute_feq<Lattice>(i, rho, u);
            core::real_t f_neq = f_in[i] - feq[i];
            for (int a = 0; a < Lattice::D; ++a)
                for (int b = 0; b < Lattice::D; ++b)
                    Pi(a,b) += Lattice::c_at(i,a) * Lattice::c_at(i,b) * f_neq;
        }

        // 2) Hermite 重构: f_reg = f_eq + Q_{αβ}·Π_{αβ}
        core::real_t cs4 = Lattice::cs_sq * Lattice::cs_sq;
        core::real_t inv2cs4 = 0.5 / cs4;
        core::real_t f_reg[Lattice::Q];
        for (int i = 0; i < Lattice::Q; ++i) {
            core::real_t Qab = 0;
            for (int a = 0; a < Lattice::D; ++a)
                for (int b = 0; b < Lattice::D; ++b)
                    Qab += (Lattice::c_at(i,a)*Lattice::c_at(i,b)
                            - (a==b ? Lattice::cs_sq : 0)) * Pi(a,b);
            f_reg[i] = feq[i] + Lattice::w_at(i) * inv2cs4 * Qab;
        }

        // 3) BGK 碰撞在重构后的分布上
        for (int i = 0; i < Lattice::Q; ++i)
            f_out[i] = f_reg[i] - omega_eff * (f_reg[i] - feq[i]);
    }

    // ── 参数访问 (与 BgkCollision 相同 — 单松弛时间) ──
    OPENCAL_HOST_DEVICE static core::real_t get_tau(const void* d_params) {
        if (!d_params) return 0.5;
        return static_cast<const param_type*>(d_params)->tau;
    }
    OPENCAL_HOST_DEVICE static core::real_t get_omega(const void* d_params) {
        if (!d_params) return 2.0;
        return static_cast<const param_type*>(d_params)->omega;
    }
    OPENCAL_HOST_DEVICE static core::Vector<core::real_t, Lattice::D> get_body_force(
        const void*) { return {}; }

    OPENCAL_HOST_DEVICE static core::real_t get_shear_tau(const void* d_params) {
        return get_tau(d_params);
    }
    OPENCAL_HOST_DEVICE static void modify_shear_params(
        param_type& p, core::real_t tau_eff) {
        p.tau = tau_eff; p.omega = 1.0 / tau_eff;
    }
};
```

### 4.3 Layer 1: 矩空间提升组合子

```cpp
// =============================================================
// 文件: dynamics/combinator/lift_to_moment_space.hpp
// 描述: 将分布空间碰撞提升到矩空间
//
// 变换流程:
//   f → M·f (to_moments)
//   m_eq = M·f_eq(rho, u)
//   m' = relax_moments(m, m_eq, d_params)   ← 逐矩松弛
//   f_out = M⁻¹·m'
//
// 典型用法:
//   using MRT = LiftToMomentSpace<BgkCollision<D3Q19>, MrtTransform<D3Q19>>;
//   using Cumulant = LiftToMomentSpace<BgkCollision<D3Q19>, CumulantTransform<D3Q19>>;
//
// ⚠ 参数类型切换: LiftToMomentSpace 的 param_type 是 Transform::param_type
//   (如 DeviceMrtParams), 不是 Base 的 param_type (DeviceBgkParams)。
//   因此必须显式隐藏 Base 的所有静态参数访问方法, 替换为使用自身 param_type 的版本。
// =============================================================

template <typename BaseCollision, typename Transform>
struct LiftToMomentSpace : BaseCollision {
    using Base = BaseCollision;
    using Lattice = typename Transform::Lattice;
    using param_type = typename Transform::param_type; // DeviceMrtParams 等
    using Base::Base;

    static constexpr bool moment_space = true;

    // ---- 核心碰撞 (统一 6 参数) ----
    OPENCAL_HOST_DEVICE void operator()(
        const core::real_t f_in[],
        core::real_t rho,
        const core::real_t u[],
        [[maybe_unused]] const core::real_t force[],
        const void* d_params,
        core::real_t f_out[]) const
    {
        core::real_t m[Lattice::Q], m_eq[Lattice::Q];

        // 1) 分布 → 矩 (根据变换类型选择路径)
        if constexpr (Transform::is_velocity_dependent) {
            // Cumulant / CentralMoment: 变换以 u 为中心
            Transform::to_moments(f_in, u, m);
        } else {
            // MRT / TRT: 固定常数矩阵变换
            Transform::to_moments(f_in, m);
        }
        Transform::equilibrium(rho, u, m_eq);

        // 2) 矩空间松弛
        core::real_t m_out[Lattice::Q];
        relax_moments(m, m_eq, d_params, m_out);

        // 3) 矩 → 分布
        Transform::to_populations(m_out, f_out);
    }

    // ---- 隐藏 Base 的参数访问 — 使用自身的 param_type ----
    OPENCAL_HOST_DEVICE static core::real_t get_tau(const void* d_params) {
        if (d_params == nullptr) return core::real_t(0.5);
        return Transform::get_shear_tau(*static_cast<const param_type*>(d_params));
    }
    OPENCAL_HOST_DEVICE static core::real_t get_omega(const void* d_params) {
        return core::real_t(1) / get_tau(d_params);
    }
    OPENCAL_HOST_DEVICE static core::Vector<core::real_t, Lattice::D> get_body_force(
        const void* /*d_params*/) {
        return {};  // 矩空间模型不携带体积力 (力通过 AddForce 处理)
    }

    // ---- 剪切感知接口 (供 AddSGS 使用) ----
    OPENCAL_HOST_DEVICE static core::real_t get_shear_tau(const void* d_params) {
        if (d_params == nullptr) return core::real_t(0.5);
        return Transform::get_shear_tau(*static_cast<const param_type*>(d_params));
    }
    OPENCAL_HOST_DEVICE static void modify_shear_params(
        param_type& p, core::real_t tau_eff) {
        Transform::modify_shear_params(p, tau_eff);
    }

private:
    OPENCAL_HOST_DEVICE void relax_moments(
        const core::real_t m[], const core::real_t m_eq[],
        const void* d_params, core::real_t m_out[]) const
    {
        const auto* p = static_cast<const param_type*>(d_params);
        for (int k = 0; k < Lattice::Q; ++k) {
            m_out[k] = m[k] - p->s[k] * (m[k] - m_eq[k]);
        }
    }
};
```

#### 4.3b Transform 必须提供的剪切感知接口

每个 Transform (MrtTransform, CumulantTransform 等) 必须实现：

```cpp
// ──── MrtTransform<D2Q9> 示例 ────
// D2Q9 MRT (Lallemand & Luo 2000):
//   矩排序: [ρ, e, ε, jx, qx, jy, qy, pxx, pxy]
//   剪切矩: s[7] = p_xx, s[8] = p_xy → 两者共享 s_nu
template <>
struct MrtTransform<D2Q9> {
    using param_type = DeviceMrtParams;
    static constexpr bool is_velocity_dependent = false;  // 常数矩阵

    OPENCAL_HOST_DEVICE static core::real_t get_shear_tau(const param_type& p) {
        return core::real_t(1) / p.s[7];  // s_nu
    }
    OPENCAL_HOST_DEVICE static void modify_shear_params(
        param_type& p, core::real_t tau_eff) {
        p.s[7] = core::real_t(1) / tau_eff;  // p_xx
        p.s[8] = core::real_t(1) / tau_eff;  // p_xy
        // s[1] (bulk), s[2] (eps), s[4]=s[6] (qx, qy) — 不受 SGS 影响
    }
};

// ──── MrtTransform<D3Q19> 示例 ────
// 剪切矩: s[9..13] 对应无迹应力张量的 5 个独立分量
template <>
struct MrtTransform<D3Q19> {
    OPENCAL_HOST_DEVICE static core::real_t get_shear_tau(const param_type& p) {
        return core::real_t(1) / p.s[9];  // s_nu
    }
    OPENCAL_HOST_DEVICE static void modify_shear_params(
        param_type& p, core::real_t tau_eff) {
        core::real_t omega_nu = core::real_t(1) / tau_eff;
        #pragma unroll
        for (int k = 9; k <= 13; ++k)  // stress tensor moments
            p.s[k] = omega_nu;
        // s[4] (energy), s[6..8] (energy flux), s[14..18] (higher) — 不变
    }
};

// ──── CumulantTransform<D3Q19> 示例 ────
template <>
struct CumulantTransform<D3Q19> {
    using param_type = DeviceCumulantParams;
    static constexpr bool is_velocity_dependent = true;  // ⚡ 需要 u

    OPENCAL_HOST_DEVICE static core::real_t get_shear_tau(const param_type& p) {
        return core::real_t(1) / p.omega_nu;
    }
    OPENCAL_HOST_DEVICE static void modify_shear_params(
        param_type& p, core::real_t tau_eff) {
        p.omega_nu = core::real_t(1) / tau_eff;
        // omega_bulk, omega_3, omega_4 不受 SGS 影响
    }
};

// ──── TrtTransform<L> (任意格点) ────
// TRT 将分布分解为对称 (+) 和反对称 (−) 部分:
//   f_plus = (f_i + f_opp(i))/2,  f_minus = (f_i - f_opp(i))/2
// 对称松弛率 ω_plus 控制体粘度，反对称松弛率 ω_minus 控制剪切粘度。
// SGS 只修改 ω_minus; ω_plus 保持不变。
template <typename Lattice>
struct TrtTransform {
    using param_type = DeviceTrtParams;

    // 从反对称松弛率计算剪切 τ
    OPENCAL_HOST_DEVICE static core::real_t get_shear_tau(const param_type& p) {
        return core::real_t(1) / p.omega_minus;
    }
    OPENCAL_HOST_DEVICE static void modify_shear_params(
        param_type& p, core::real_t tau_eff) {
        p.omega_minus = core::real_t(1) / tau_eff;
        // p.omega_plus — 不受 SGS 影响 (体粘度)
    }
};

// ──── MrtTransform<D3Q27> 示例 ────
// D3Q27 MRT 有 10 个应力张量相关的矩 (含迹)，其中 5 个无迹分量对应剪切。
// 具体索引取决于所选的矩基 (如 d'Humières 基 或 Karlin-Bösch 基)。
template <>
struct MrtTransform<D3Q27> {
    using param_type = DeviceMrtParams;

    OPENCAL_HOST_DEVICE static core::real_t get_shear_tau(const param_type& p) {
        return core::real_t(1) / p.s[9];  // s_nu (具体索引取决于矩基)
    }
    OPENCAL_HOST_DEVICE static void modify_shear_params(
        param_type& p, core::real_t tau_eff) {
        core::real_t omega_nu = core::real_t(1) / tau_eff;
        // 应力张量相关的无迹矩 (具体范围取决于矩基)
        #pragma unroll
        for (int k = 9; k <= 15; ++k) p.s[k] = omega_nu;
        // 能量和体粘相关矩 — 不受 SGS 影响
    }
};
```

#### 4.3c Transform 库总览

| Transform | 格点 | param_type | 剪切参数 | 不受 SGS 影响的参数 |
|-----------|------|-----------|----------|-------------------|
| `MrtTransform<D2Q9>` | D2Q9 | `DeviceMrtParams` | `s[7], s[8]` | `s[1]` (bulk), `s[2]` (ε), `s[4]=s[6]` (qx, qy) |
| `MrtTransform<D3Q19>` | D3Q19 | `DeviceMrtParams` | `s[9..13]` (5 个应力张量) | `s[4]` (energy), `s[6..8]` (flux), `s[14..18]` (higher) |
| `MrtTransform<D3Q27>` | D3Q27 | `DeviceMrtParams` | `s[9..15]` (无迹应力) | 能量/体粘/高阶 |
| `CumulantTransform<D3Q19>` ⚡ | D3Q19 | `DeviceCumulantParams` | `omega_nu` | `omega_bulk`, `omega_3`, `omega_4` |
| `TrtTransform<L>` | 任意 | `DeviceTrtParams` | `omega_minus` | `omega_plus` (体粘度) |

> ⚡ = 速度依赖变换 (`is_velocity_dependent = true`)。`LiftToMomentSpace` 通过 `if constexpr` 为这些变换传入局部速度 `u`。

**不属于 Transform 库的碰撞模型**：
- **Regularized** — 不是矩空间变换，而是对 `f_in` 的非平衡重构 + BGK。实现为独立叶节点 `RegularizedCollision<Lattice>`（见 §4.2b）。
- **CentralMoment** — 速度依赖变换（以 `u` 为中心），可通过 `CentralMomentTransform` 纳入 Transform 库。当前 CPU-only 的限制可通过实现剪切感知接口解决。

### 4.4 Layer 2a: AddForce 组合子

```cpp
// =============================================================
// 文件: dynamics/combinator/add_force.hpp
// 统一 6 参数签名 (f_in, rho, u, force, d_params, f_out)
// =============================================================

template <typename BaseCollision, typename ForceScheme, typename Lattice>
struct AddForce : BaseCollision {
    using Base = BaseCollision;
    using param_type = typename Base::param_type;
    using Base::Base;

    static constexpr bool has_force       = true;
    static constexpr ForceVariant force_variant = ForceScheme::variant;

    // =========================================================================
    // 统一 6 参数接口 — 与 CollisionOp 概念完全一致
    // =========================================================================
    OPENCAL_HOST_DEVICE void operator()(
        const core::real_t f_in[],
        core::real_t rho,
        const core::real_t u[],
        const core::real_t force[],
        const void* d_params,
        core::real_t f_out[]) const
    {
        if constexpr (ForceScheme::mode == ForceMode::VelocityShift) {
            // 1) 计算有效速度
            core::real_t u_eff[Lattice::D];
            core::real_t tau = Base::get_tau(d_params);
            ForceScheme::compute_effective_velocity(u, force, rho, tau, u_eff);

            // 2) 委托给 Base — 统一 6 参数 (Base 可能忽略 force)
            Base::operator()(f_in, rho, u_eff, force, d_params, f_out);

            // 3) 部分力方案 (如 Guo) 还有碰撞后源项
            if constexpr (ForceScheme::has_post_collision_source_term) {
                core::real_t omega = Base::get_omega(d_params);
                ForceScheme::compute_source_term(f_in, rho, u, force, omega, f_out);
            }
        } else {
            // SourceTerm 模式 (如 EDM)
            Base::operator()(f_in, rho, u, force, d_params, f_out);
            ForceScheme::compute_source_term(f_in, rho, u, force,
                Base::get_omega(d_params), f_out);
        }
    }
};
```

**组合子嵌套调用链 (统一 6 参数, 无名称隐藏)**:

```
GPU kernel (始终传 force, 即使 force = {0}):
  collision(f_in, rho, u, force, d_params, f_out)  ← 统一 6 参数
  
  AddSGS<AddForce<BgkCollision<L>, ...>, ...>:
    → AddSGS: 接收 force, 计算 tau_eff, 覆写 d_params, 透传 force
      → AddForce: 接收 force, 计算 u_eff + 源项, 透传 force
        → BgkCollision: 接收 force, 忽略 ([[maybe_unused]]), 使用 u_eff
  
  BgkCollision<L> (直接使用, 无组合子):
    → BgkCollision: 接收 force, 忽略 ([[maybe_unused]]), 直接用原始 u
```

**统一签名的核心优势**: 所有算子使用完全相同的 `operator()` 签名 →
不存在 C++ 名称隐藏 → 无需双重重载 → 无需 `if constexpr (has_force)` kernel 分派 → GPU kernel 是一段直线代码。

### 4.5 Layer 2b: AddSGS 组合子

```cpp
// =============================================================
// 文件: dynamics/combinator/add_sgs.hpp
//
// SGS 组合子包装任意碰撞算子，动态修改有效松弛时间:
//   1. 计算非平衡应力张量 Π_neq
//   2. 估计应变率 S = -Π_neq / (2 ρ cs² τ₀)
//   3. 通过 SgsModel 计算涡粘 nu_t
//   4. tau_eff = tau₀ + 3·nu_t
//   5. 在 Base::param_type 的栈副本上覆写 omega/tau 为有效值
//   6. 将副本指针传给 Base (同类型往返 — 无 UB)
//
// 安全前提: Base 必须实现 get_shear_tau(d_params) 和 modify_shear_params(p, tau_eff)。
// =============================================================

template <typename BaseCollision, typename SgsModel, typename Lattice>
struct AddSGS : BaseCollision {
    using Base = BaseCollision;
    // param_type 与 Base 相同 — void* 往返类型一致
    using param_type = typename Base::param_type;
    using Base::Base;

    static constexpr bool has_sgs = true;
    static constexpr SgsVariant sgs_variant = SgsModel::variant;

    SgsModel sgs_model;

    AddSGS() = default;
    AddSGS(core::real_t omega, SgsModel sgs = {})
        : Base(omega), sgs_model(sgs) {}

    // =========================================================================
    // 统一 6 参数接口 — force 透传给 Base
    // 由于所有算子使用相同的 6 参数签名，不存在 C++ 名称隐藏问题。
    // AddSGS 本身不使用 force，但它将其透传给 Base::operator()。
    // =========================================================================
    OPENCAL_HOST_DEVICE void operator()(
        const core::real_t f_in[],
        core::real_t rho,
        const core::real_t u[],
        const core::real_t force[],
        const void* d_params,
        core::real_t f_out[]) const
    {
        // 1) 获取剪切松弛时间 (BGK: τ; MRT: 1/s_nu; Cumulant: 1/omega_nu)
        core::real_t base_tau = Base::get_shear_tau(d_params);

        // 2) 计算非平衡应力
        auto Pi_neq = compute_noneq_stress<Lattice>(f_in, rho, u);

        // 3) 应变率估计
        core::real_t cs2 = Lattice::cs_sq;
        auto S = Pi_neq * (core::real_t(-1) /
                (core::real_t(2) * rho * cs2 * base_tau));

        // 4) 涡粘
        core::real_t nu_t = sgs_model.compute_nu_t(S);

        // 5) 有效松弛时间
        core::real_t tau_eff = base_tau + core::real_t(3) * nu_t;
        // 稳定性钳制
        if (tau_eff < core::real_t(0.5001)) tau_eff = core::real_t(0.5001);
        if (tau_eff > core::real_t(100.0))  tau_eff = core::real_t(100.0);

        // 6) 构造参数副本 → 剪切感知修改 → 委托
        //    Base::modify_shear_params 封装了"哪些参数对应剪切粘度"的知识:
        //      BGK     → 覆写 omega, tau
        //      MRT     → 覆写 s[7]=s[8] (D2Q9) 或 s[9..13] (D3Q19)
        //      Cumulant → 覆写 omega_nu
        //      体粘度和高阶矩松弛率不受影响
        param_type modified_params{};
        if (d_params != nullptr) {
            modified_params = *static_cast<const param_type*>(d_params);
        }
        Base::modify_shear_params(modified_params, tau_eff);

        // 7) 委托: 统一 6 参数 — force 透传, Base 按需使用或忽略
        Base::operator()(f_in, rho, u, force, &modified_params, f_out);
    }

    // ---- 重写 get_tau / get_omega 返回有效值 (供更外层组合子查询) ----
    OPENCAL_HOST_DEVICE static core::real_t get_tau(const void* d_params) {
        return Base::get_tau(d_params);
    }
};
```

**设计要点**：

1. **剪切感知接口** (`get_shear_tau` + `modify_shear_params`) 使 AddSGS 对任意松弛基通用。BGK 的"剪切参数"就是 omega；MRT 的是 s[kₙᵤ]；Cumulant 的是 omega_nu。AddSGS 不需要知道这些细节。
2. **栈副本，零堆分配**：`modified_params` 在 GPU 寄存器或 CPU 栈上构造。
3. **MRT+SGS 物理上更正确**：BGK 的 SGS 错误地将涡粘施加到体粘度上；MRT 的 SGS 只修改剪切相关的矩（如 D2Q9 的 s[7]=s[8]），体粘度和高阶矩的松弛率保持不变。
4. **⚠ 物理近似 — u vs u_eff**：当 `AddSGS` 包裹 `AddForce` 时，`AddForce` 先计算 `u_eff`，再将 `u_eff` 传给 `Base::operator()`（包含 `AddSGS`）。因此 `AddSGS::operator()` 接收到的 `u` 已经是力修正后的 `u_eff`。在低速外力场景 (|F|/|u| ≪ 1) 下，使用 `u_eff` 计算应变率的误差可忽略。高外力场景建议通过 `AddSGS<AddForce<...>>` 而非 `AddForce<AddSGS<...>>` 的嵌套顺序来缓解。

### 4.6 力方案重构示例

```cpp
// =============================================================
// 文件: dynamics/combinator/force/guo_force.hpp
// =============================================================

template <typename Lattice>
struct GuoForce {
    static constexpr ForceMode mode = ForceMode::VelocityShift;
    static constexpr ForceVariant variant = ForceVariant::Guo;
    static constexpr bool has_post_collision_source_term = true;

    // 速度偏移: u → u + tau * F / rho
    OPENCAL_HOST_DEVICE static void compute_effective_velocity(
        const core::real_t u[],
        const core::real_t force[],
        core::real_t rho,
        core::real_t tau,
        core::real_t u_eff[])
    {
        for (int d = 0; d < Lattice::D; ++d)
            u_eff[d] = u[d] + tau * force[d] / rho;
    }

    // Guo 力源项: S_i = (1 - ω/2) * w_i * [(c_i-u)·F/cs² + (c_i·u)(c_i·F)/cs⁴]
    // 参考: Guo et al. 2002, Phys. Rev. E 65, 046308, Eq. (20)
    // 所有三项均乘以统一因子 (1 - ω/2)。
    OPENCAL_HOST_DEVICE static void compute_source_term(
        const core::real_t f_pre[],
        core::real_t rho,
        const core::real_t u[],
        const core::real_t force[],
        core::real_t omega,
        core::real_t f_post[])
    {
        core::real_t cs2 = Lattice::cs_sq;
        core::real_t cs4 = cs2 * cs2;
        core::real_t prefactor = core::real_t(1) - core::real_t(0.5) * omega; // (1-ω/2)

        core::real_t u_dot_F = 0;
        for (int d = 0; d < Lattice::D; ++d) u_dot_F += u[d] * force[d];

        for (int i = 0; i < Lattice::Q; ++i) {
            core::real_t c_dot_F = 0, c_dot_u = 0;
            for (int d = 0; d < Lattice::D; ++d) {
                core::real_t ci = Lattice::c_at(i, d);
                c_dot_F += ci * force[d];
                c_dot_u += ci * u[d];
            }
            // 标准 Guo 公式: w_i * (1-ω/2) * [(c_i-u)·F/cs² + (c_i·u)(c_i·F)/cs⁴]
            core::real_t S_i = Lattice::w_at(i) * prefactor * (
                  c_dot_F / cs2
                - u_dot_F / cs2
                + (c_dot_F * c_dot_u) / cs4
            );
            f_post[i] += S_i;
        }
    }
};
```

### 4.7 碰撞组合子模型示例 (不含多相)

```cpp
// =============================================================
// 定义所有可能的模型作为类型别名
// =============================================================

using L = D3Q19;  // 或 D2Q9, D3Q27

// ---------------------------------------------------------------------------
// 纯基础模型 (无 SGS, 无力)
// ---------------------------------------------------------------------------
using Bgk         = BgkCollision<L>;
using Trt         = LiftToMomentSpace<BgkCollision<L>, TrtTransform<L>>;
using Mrt         = LiftToMomentSpace<BgkCollision<L>, MrtTransform<L>>;
using Cumulant    = LiftToMomentSpace<BgkCollision<L>, CumulantTransform<L>>;
using Regularized = RegularizedCollision<L>;  // 独立叶节点, 非 Transform

// ---------------------------------------------------------------------------
// 基础模型 + Guo 力
// ---------------------------------------------------------------------------
using BgkGuo      = AddForce<BgkCollision<L>, GuoForce<L>, L>;
using MrtGuo      = AddForce<Mrt, GuoForce<L>, L>;
using CumulantGuo = AddForce<Cumulant, GuoForce<L>, L>;

// ---------------------------------------------------------------------------
// 基础模型 + EDM 力
// ---------------------------------------------------------------------------
using BgkEdm      = AddForce<BgkCollision<L>, EdmForce<L>, L>;
using MrtEdm      = AddForce<Mrt, EdmForce<L>, L>;

// ---------------------------------------------------------------------------
// 基础模型 + Smagorinsky
// ---------------------------------------------------------------------------
using BgkSmag      = AddSGS<BgkCollision<L>, SmagorinskySgs, L>;
using MrtSmag      = AddSGS<Mrt, SmagorinskySgs, L>;
using CumulantSmag = AddSGS<Cumulant, SmagorinskySgs, L>;
using TrtSmag      = AddSGS<Trt, SmagorinskySgs, L>;

// ---------------------------------------------------------------------------
// 基础模型 + WALE
// ---------------------------------------------------------------------------
using BgkWale      = AddSGS<BgkCollision<L>, WaleSgs, L>;
using MrtWale      = AddSGS<Mrt, WaleSgs, L>;
using CumulantWale = AddSGS<Cumulant, WaleSgs, L>;

// ---------------------------------------------------------------------------
// 完整组合: 力 + SGS + 矩空间
// ---------------------------------------------------------------------------
using BgkGuoSmag      = AddSGS<BgkGuo, SmagorinskySgs, L>;
using MrtGuoSmag      = AddSGS<MrtGuo, SmagorinskySgs, L>;
using CumulantGuoSmag = AddSGS<CumulantGuo, SmagorinskySgs, L>;

using BgkEdmWale      = AddSGS<BgkEdm, WaleSgs, L>;
using MrtEdmWale      = AddSGS<MrtEdm, WaleSgs, L>;

// ---------------------------------------------------------------------------
// 碰撞组合数 (不含多相): 5 松弛基 × 3 力 × 3 SGS × 5 格点 = 225 个模型
// 含多相: × 5 多相策略 × 4 EOS = 4500 个物理上有意义的组合
// 实现成本: ~500 行 CollisionOp 组合子 + ~200 行 Transform 库
//           + ~200 行 MultiphaseInteraction 策略 = ~900 行
// ---------------------------------------------------------------------------
```

### 4.8 多相流策略 — MultiphaseInteraction (ComposedDynamics 层)

**不在 CollisionOp 内部, 而在 ComposedDynamics 层面。**

多相流模型的相互作用力计算需要**邻居密度访问**（非局部的），无法在 `operator()(f_in, rho, u, force, d_params, f_out)` 的逐点局部抽象内完成。正确的分层是：

```
ComposedDynamics<Lattice, Collision, MultiphaseInteraction>
    │
    ├── CollisionOp 层 (热路径, 每时间步每个节点)
    │   └── operator()(f_in, rho, u, force, d_params, f_out)
    │       力通过 AddForce 组合子应用
    │
    └── MultiphaseInteraction 层 (pre_collision, 每时间步每个节点)
        └── compute_interaction(PdfView, ForceView, idx)
            计算相互作用力 → 写入 ForceView → 下一步碰撞使用
```

#### 4.8a MultiphaseInteraction 概念

```cpp
/**
 * MultiphaseInteraction 概念：多相流相互作用力计算策略。
 *
 * 在 pre_collision_hook 中执行 — 拥有全局 PdfView 访问权限。
 * 计算结果写入 ForceView，随后由 AddForce 组合子在碰撞中消费。
 */
template <typename T, typename Lattice>
concept MultiphaseInteraction = requires(T interaction,
    domain::PdfView<Lattice>& pdfs,
    domain::ForceView& force_view,
    core::Index idx) {
    // 单节点相互作用力计算 (在 pre_collision sweep 中逐节点调用)
    { interaction.compute_node_force(pdfs, force_view, idx) } -> std::same_as<void>;
};
```

#### 4.8b 内置多相策略

```cpp
// ──── ShanChenInteraction<EOS> ──────────────────────────────────
// 伪势模型的 Shan-Chen 相互作用力:
//   F_int(x) = -G ψ(ρ(x)) Σ_i w_i ψ(ρ(x + c_i)) c_i
// 其中 ψ(ρ) 由状态方程 (EOS) 定义。
//
// 模板参数 EOS 提供: ψ(ρ) — 有效密度/伪势
// =================================================================
template <typename Lattice, typename EOS>
struct ShanChenInteraction {
    core::real_t G;           // 相互作用强度 (负值 = 吸引)
    core::real_t wall_psi;    // 壁面伪势值 (用于润湿边界)
    EOS eos;

    ShanChenInteraction(core::real_t G_, EOS eos_ = {})
        : G(G_), wall_psi(0), eos(eos_) {}

    void compute_node_force(
        domain::PdfView<Lattice>& pdfs,
        domain::ForceView& force_view,
        core::Index idx) const
    {
        // 1) 当前节点的 ρ 和 ψ
        core::real_t rho_center = pdfs.compute_rho(idx);
        core::real_t psi_center = eos.psi(rho_center);

        // 2) 遍历邻居方向, 累积 F_int = -G ψ(x) Σ w_i ψ(x+c_i) c_i
        core::Vector<core::real_t, Lattice::D> F{};
        for (int i = 0; i < Lattice::Q; ++i) {
            core::Index neighbor = pdfs.neighbor_index(idx, i);
            core::real_t rho_neighbor = pdfs.compute_rho(neighbor);
            core::real_t psi_neighbor = eos.psi(rho_neighbor);
            core::real_t weight = Lattice::w_at(i);
            for (int d = 0; d < Lattice::D; ++d) {
                F[d] += weight * psi_neighbor *
                    static_cast<core::real_t>(Lattice::c_at(i, d));
            }
        }
        for (int d = 0; d < Lattice::D; ++d) {
            F[d] *= -G * psi_center;
        }

        // 3) 写入 ForceView (累加到已有力, 如重力)
        force_view.add(idx, F);
    }
};

// ──── FreeEnergyInteraction ─────────────────────────────────────
// 自由能模型的化学势驱动相互作用力:
//   F_chem(x) = -ρ(x) ∇μ(x)
// 其中 μ = df/dρ - κ ∇²ρ  (化学势)
// =================================================================
template <typename Lattice, typename EOS>
struct FreeEnergyInteraction {
    core::real_t kappa;  // 界面张力系数
    EOS eos;

    void compute_node_force(
        domain::PdfView<Lattice>& pdfs,
        domain::ForceView& force_view,
        core::Index idx) const
    {
        // 1) 局部: μ_local = df/dρ
        core::real_t rho = pdfs.compute_rho(idx);
        core::real_t mu = eos.df_drho(rho);

        // 2) 非局部: κ ∇²ρ (通过有限差分/各向同性离散)
        core::real_t laplacian = pdfs.compute_laplacian_rho(idx);

        // 3) 化学势 + 力
        mu -= kappa * laplacian;
        // F = -ρ ∇μ, 其中 ∇μ 通过有限差分计算
        core::Vector<core::real_t, Lattice::D> F =
            pdfs.compute_gradient(idx, mu) * (-rho);

        force_view.add(idx, F);
    }
};

// ──── NoMultiphase (默认, 单相流) ──────────────────────────────
struct NoMultiphase {
    template <typename Lattice>
    void compute_node_force(domain::PdfView<Lattice>&,
        domain::ForceView&, core::Index) const {}
};
```

#### 4.8c 多相模型 = CollisionOp 组合 + MultiphaseInteraction 策略

每种多相流模型是**碰撞组合子**和**相互作用策略**的配对：

| 多相模型 | CollisionOp 组合 | MultiphaseInteraction | 说明 |
|---------|-----------------|----------------------|------|
| 单相流 | `AddForce<Bgk, Guo>` | `NoMultiphase` | 仅体积力 |
| Shan-Chen | `AddForce<Bgk, Guo>` | `ShanChenInteraction<EOS>` | 伪势力 → ForceView → Guo 力方案 |
| Free Energy (力形式) | `AddForce<Bgk, Guo>` | `FreeEnergyInteraction<EOS>` | 化学势力 → ForceView → Guo 力方案 |
| Phase Field | `AddForce<Bgk, Guo>` (动量分布) + Bgk (序参数分布) | `NoMultiphase` (耦合力在 scheduler 层) | 双分布耦合 |
| Color Gradient | `AddForce<Bgk, Guo>` (两个分布) | `NoMultiphase` (张力力在 sweep 中; recoloring 在 post_collision) | 跨分布操作 |
| 湍流多相流 | `AddSGS<AddForce<Bgk, Guo>, Smag>` | `ShanChenInteraction<EOS>` | SGS + 伪势力 |

**关键**: `CollisionOp` 和 `MultiphaseInteraction` 是正交的。前者处理"力如何修改碰撞"，后者处理"力从何来"。Any CollisionOp × Any MultiphaseInteraction = 完整多相流模型。

### 4.9 完整模型示例：声明式组合 (含多相)

```cpp
using L = D3Q19;

// ───────────────────────────────────────────────────────────────
// 碰撞组合子 (CollisionOp 层 — 与多相无关)
// ───────────────────────────────────────────────────────────────
using Bgk         = BgkCollision<L>;
using Mrt         = LiftToMomentSpace<BgkCollision<L>, MrtTransform<L>>;
using Cumulant    = LiftToMomentSpace<BgkCollision<L>, CumulantTransform<L>>;
using Trt         = LiftToMomentSpace<BgkCollision<L>, TrtTransform<L>>;

// 力方案组合
using BgkGuo      = AddForce<Bgk, GuoForce<L>, L>;
using MrtGuo      = AddForce<Mrt, GuoForce<L>, L>;
using CumulantGuo = AddForce<Cumulant, GuoForce<L>, L>;

// SGS + 力全组合
using BgkGuoSmag  = AddSGS<BgkGuo, SmagorinskySgs, L>;
using MrtGuoSmag  = AddSGS<MrtGuo, SmagorinskySgs, L>;
using MrtGuoWale  = AddSGS<MrtGuo, WaleSgs, L>;

// ───────────────────────────────────────────────────────────────
// 完整物理模型 = 碰撞组合 + 多相策略 (在 ComposedDynamics 中组装)
// ───────────────────────────────────────────────────────────────

// 单相流 + Guo 力 + Smagorinsky 湍流
using IsothermalSgsFlow = ComposedDynamics<L,
    BgkGuoSmag, NoMultiphase>;

// Shan-Chen 多相流 + Guo 力
using ShanChenFlow = ComposedDynamics<L,
    BgkGuo, ShanChenInteraction<L, CarnahanStarlingEOS>>;

// Shan-Chen 多相流 + Guo 力 + Smagorinsky 湍流
using ShanChenSgsFlow = ComposedDynamics<L,
    BgkGuoSmag, ShanChenInteraction<L, CarnahanStarlingEOS>>;

// MRT + Guo + Smagorinsky + Shan-Chen 多相 (所有能力全开)
using FullMultiphaseMrt = ComposedDynamics<L,
    MrtGuoSmag, ShanChenInteraction<L, CarnahanStarlingEOS>>;

// Free Energy 多相 + MRT + EDM 力
using FreeEnergyMrtFlow = ComposedDynamics<L,
    AddForce<Mrt, EdmForce<L>, L>, FreeEnergyInteraction<L, VanDerWaalsEOS>>;
```

**组合空间**: 5 松弛基 × 3 力方案 × 3 SGS × 3 多相策略 × 4 EOS × 5 格点 = **2700 个物理模型**。实现成本: ~500 行组合子代码 + ~200 行多相策略代码 + 注册行。

---

## 5. 统一 CPU/GPU 路径

### 5.1 核心理念

组合子的 `operator()` 已经标记为 `OPENCAL_HOST_DEVICE`，因此**同一个组合类型**可以直接用于 CPU 和 GPU：

```
  ┌──────────────────────────────────────────────┐
│  ComposedCollision<Lattice>                   │
│  OPENCAL_HOST_DEVICE operator()(...)          │
│  ┌──────────────┐  ┌─────────┐  ┌─────────┐  │
│  │ AddForce     │  │ AddSGS  │  │ BgkBase │  │
│  │ ::op()       │→ │ ::op()  │→ │ ::op()  │  │
│  └──────────────┘  └─────────┘  └─────────┘  │
└──────────────────────┬───────────────────────┘
                       │
         ┌─────────────┴─────────────┐
         ▼                           ▼
   CPU 调用:                    GPU 调用:
   gather_then_collapse         launch_generic_collision_kernel
   (host 函数模板)              (__global__ 函数模板)
```

### 5.2 GPU Kernel 重构

**重构前** — `launch_generic_collision_kernel` 硬编码 Guo 速度偏移：

```cpp
// 当前代码 (src/backend/gpu_collision.cu 173-181 行)
// Guo shift — 始终应用，无论 RelaxOp 是否支持力
core::real_t tau = CollisionParamExtractor<RelaxOp, Lattice>::get_tau(d_params);
auto body_force = CollisionParamExtractor<RelaxOp, Lattice>::get_body_force(d_params);
for (int d = 0; d < Lattice::D; ++d) {
    // SoA 布局: component d 起始于 d*N_stride, 全局索引 idx
    core::real_t Fd = (d_force != nullptr) ? d_force[d * N_stride + idx] : body_force[d];
    u_eff[d] = u[d] + tau * Fd / rho;
}
// ... 然后调用 relax_op(f_in, rho, u_eff, d_params, f_out)
```

**重构后** — 力处理移入组合子，kernel 保持干净，**所有数组使用 SoA 布局和全局索引**：

```cpp
// ============================================================================
// 统一 GPU 碰撞 kernel: SoA 内存布局, 全局索引寻址
// ============================================================================
// 内存布局约定 (与当前 gpu_collision.cu 一致):
//   PDFs:     d_pdfs[parity * Q * N_stride + direction * N_stride + node_index]
//   Macro:    d_macro[component * N_stride + node_index]
//              component 0 = rho, 1..D = u[d]
//   Force:    d_force[direction * N_stride + node_index]
//   Indices:  全局索引 node_idx = d_indices[tid]
//
// 设计说明:
//   - 使用全局索引 node_idx 而非局部索引 local_idx (= tid)，因为物理场
//     按全局网格节点分配 (当前 gpu_collision.cu L125: idx = d_indices[tid])
//   - 使用 SoA 布局 (component * N_stride + idx) 而非 AoS (idx * D + d)，
//     匹配当前代码库的 FieldStorage 分配方式
//   - if constexpr (has_force) 在编译期消除 d_force 内存读取 (不影响碰撞调用签名)
// ============================================================================

template <typename Lattice, typename ComposedCollision>
__global__ void launch_composed_collision_kernel(
    core::real_t*       d_pdfs,
    core::real_t*       d_macro,
    const core::real_t* d_force,
    const void*         d_params,
    uint64_t*           d_global_err_mask,
    const core::Index*  d_indices,
    core::Index         N_nodes,
    core::Index         N_stride,
    int                 parity)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N_nodes) return;

    constexpr int Q = Lattice::Q;
    constexpr int D = Lattice::D;
    int next_parity = 1 - parity;

    // 全局节点索引 (匹配当前代码风格)
    core::Index idx = d_indices[tid];

    // ── GATHER (SoA: direction * N_stride + node_index) ──
    core::real_t f_in[Q];
    #pragma unroll
    for (int i = 0; i < Q; ++i) {
        core::Index nei = idx + d_gather_offset<Lattice>(i);
        f_in[i] = d_pdfs[parity * Q * N_stride + i * N_stride + nei];
    }

    // ── Macroscopic ──
    core::real_t rho = 0;
    core::Vector<core::real_t, D> u{};
    #pragma unroll
    for (int i = 0; i < Q; ++i) {
        core::real_t fi = f_in[i];
        rho += fi;
        #pragma unroll
        for (int d = 0; d < D; ++d)
            u[d] += fi * static_cast<core::real_t>(Lattice::c_at(i, d));
    }
    #pragma unroll
    for (int d = 0; d < D; ++d)
        u[d] /= rho;

    // ── Stability guard (warp-level reduction, unchanged) ──
    // (identical to current gpu_collision.cu L154-171)

    // ── Force: 从 SoA d_force 读取 per-node 力 ──
    core::real_t force[D] = {0};
    if constexpr (ComposedCollision::has_force) {
        if (d_force != nullptr) {
            #pragma unroll
            for (int d = 0; d < D; ++d)
                force[d] = d_force[d * N_stride + idx];  // SoA: component * stride + idx
        } else {
            auto bf = ComposedCollision::get_body_force(d_params);
            #pragma unroll
            for (int d = 0; d < D; ++d) force[d] = bf[d];
        }
    }

    // ── Collision: 统一 6 参数 — 组合子内部按 has_force 决定是否使用 force ──
    ComposedCollision collision{};
    core::real_t u_collide[D];
    #pragma unroll
    for (int d = 0; d < D; ++d) u_collide[d] = u[d];
    core::real_t f_out[Q];
    collision(f_in, rho, u_collide, force, d_params, f_out);

    // ── Write MacroView (SoA: component * N_stride + idx) ──
    d_macro[0 * N_stride + idx] = rho;
    #pragma unroll
    for (int d = 0; d < D; ++d)
        d_macro[(1 + d) * N_stride + idx] = u_collide[d];

    // ── SCATTER (SoA: direction * N_stride + node_index) ──
    #pragma unroll
    for (int i = 0; i < Q; ++i) {
        d_pdfs[next_parity * Q * N_stride + i * N_stride + idx] = f_out[i];
    }
}
```

**关键变化**：

| 维度 | 重构前 (当前代码) | 重构后 |
|------|-------------------|--------|
| Force 读取 | `d_force[d * N_stride + idx]` (SoA, 全局) | **同** `d_force[d * N_stride + idx]` |
| Macro 写入 | `d_macro[(1+d) * N_stride + idx]` (SoA) | **同** |
| PDF Gather | `d_pdfs[parity*Q*N_stride + i*N_stride + nei]` | **同** |
| PDF Scatter | `d_pdfs[next_parity*Q*N_stride + i*N_stride + idx]` | **同** |
| Guo 偏移 | kernel 硬编码 | 移入 `AddForce` 组合子 |
| SGS 涡粘 | `SmagorinskyRelaxOp` 内自包含 | 移入 `AddSGS` 组合子 |
| `CollisionParamExtractor` | 7 个特化的特征类 | 删除 — `get_tau/get_omega/get_body_force` 改为 RelaxOp 成员 |
| 碰撞算子类型 | 单个 `RelaxOp` | `ComposedCollision` (多层组合) |

### 5.3 显式模板实例化策略

```cpp
// 文件: src/backend/composed_collision_instantiations.cu
// 由 CMake 构建时通过代码生成或手动维护

// 为所有已注册的模型组合生成显式实例化
// 每个模型 = 一个 ComposedCollision 类型 → 三种格点

#define INSTANTIATE_COMPOSED(Model, Lat) \
    template __global__ void launch_composed_collision_kernel<Lat, Model>(...);

// 单一实现点 — 之前需要 21 个显式实例化 (7 RelaxOps × 3 lattices)
// 现在: N_models × 3 lattices，但每个模型类型由组合子生成

INSTANTIATE_COMPOSED(BgkGuoSmag<D3Q19>, D3Q19)
INSTANTIATE_COMPOSED(MrtGuo<D3Q19>, D3Q19)
// ... (由注册宏自动生成)
```

---

## 6. 注册与调度系统

### 6.1 统一注册宏

```cpp
// =============================================================
// 文件: core/combinator_registry.hpp
//
// OPENCAL_REGISTER_COLLISION 宏同时处理:
//   - CPU 注册 (通过 ComponentFactory<IDynamics>)
//   - GPU 注册 (通过 GpuCollisionRegistry)
// =============================================================

template <typename Lattice, typename ComposedCollision,
          typename MultiphaseInteraction = NoMultiphase>
class ComposedDynamics : public core::IDynamics
#ifdef OPENCAL_ENABLE_CUDA
                       , public backend::IDeviceSyncable
#endif
{
public:
    using CollisionType = ComposedCollision;
    using ParamType = typename ComposedCollision::param_type;

    ComposedDynamics(domain::PdfView<Lattice>& pdfs,
                     domain::MacroView& macro,
                     core::real_t omega,
                     MultiphaseInteraction interaction = {})
        : pdfs_(pdfs), macro_(macro), omega_(omega),
          collision_(omega),
          multiphase_(interaction)
    {}

    // ---- IDynamics 接口 ----
    void collide_and_stream_batch(
        core::span<const core::Index> indices, int current_parity) override
    {
        uint64_t err_mask = 0;
        for (auto idx : indices) {
            gather_then_apply<Lattice>(pdfs_, macro_, idx, current_parity,
                offsets_, collision_, force_view_, body_force_, err_mask);
        }
        err_mask_ = err_mask;
    }

    // Pre-collision hook: 多相流相互作用力计算
    // 由 MultiphaseInteraction 策略处理 (非 CollisionOp 层)
    bool needs_pre_collision_hook() const override {
        return !std::is_same_v<MultiphaseInteraction, NoMultiphase>;
    }
    void pre_collision_hook(span<const Index> indices, int /*parity*/) override {
        if constexpr (!std::is_same_v<MultiphaseInteraction, NoMultiphase>) {
            for (auto idx : indices) {
                multiphase_.compute_node_force(pdfs_, *force_view_, idx);
            }
        }
    }

#ifdef OPENCAL_ENABLE_CUDA
    ParamType device_params() const {
        return collision_.make_device_params();
    }
    bool device_params_dirty() const override { return params_dirty_; }
    void clear_device_params_dirty() override { params_dirty_ = false; }
#endif

private:
    domain::PdfView<Lattice>& pdfs_;
    domain::MacroView& macro_;
    core::real_t omega_;
    ComposedCollision collision_;
    MultiphaseInteraction multiphase_;
    const domain::NeighborOffsets<Lattice>* offsets_ = nullptr;
    domain::ForceView* force_view_ = nullptr;
    core::Vector<core::real_t, Lattice::D> body_force_{};
    uint64_t err_mask_ = 0;
    bool params_dirty_ = true;
};

// ---- 统一注册宏 ----
#define OPENCAL_REGISTER_COLLISION(Name, Lattice, ComposedType)             \
    /* CPU 注册 */                                                           \
    static const ::opencal::core::ComponentRegistrar<                        \
        ::opencal::core::IDynamics,                                         \
        ::opencal::dynamics::ComposedDynamics<Lattice, ComposedType>,       \
        ::opencal::domain::PdfView<Lattice>&,                               \
        ::opencal::domain::MacroView&,                                      \
        ::opencal::core::real_t>                                            \
        _cpu_reg_##Name##_##Lattice##__{ Name };                            \
                                                                             \
    /* GPU 注册 */                                                           \
    static const auto _gpu_reg_##Name##_##Lattice##__ = [] {                \
        ::opencal::backend::GpuCollisionRegistry::instance()                 \
            .regist(Name, ::opencal::core::LatticeTag::Lattice,             \
                ::opencal::backend::launch_composed_collision_entry<         \
                    Lattice, ComposedType>);                                 \
        return 0;                                                            \
    }();
```

### 6.2 模型注册文件

```cpp
// =============================================================
// 文件: dynamics/combinator/registered_models.hpp
// 集中管理所有已注册的模型组合
// =============================================================

// ---- D2Q9 基础模型 ----
OPENCAL_REGISTER_COLLISION("BGK", D2Q9, BgkCollision<D2Q9>)
OPENCAL_REGISTER_COLLISION("TRT", D2Q9, TrtCollision<D2Q9>)
OPENCAL_REGISTER_COLLISION("MRT", D2Q9, MrtCollision<D2Q9>)

// ---- D2Q9 力模型 ----
OPENCAL_REGISTER_COLLISION("BGK_Guo", D2Q9,
    AddForce<BgkCollision<D2Q9>, GuoForce<D2Q9>, D2Q9>)
OPENCAL_REGISTER_COLLISION("BGK_EDM", D2Q9,
    AddForce<BgkCollision<D2Q9>, EdmForce<D2Q9>, D2Q9>)
OPENCAL_REGISTER_COLLISION("MRT_Guo", D2Q9,
    AddForce<MrtCollision<D2Q9>, GuoForce<D2Q9>, D2Q9>)

// ---- D2Q9 SGS 模型 ----
OPENCAL_REGISTER_COLLISION("BGK_Smagorinsky", D2Q9,
    AddSGS<BgkCollision<D2Q9>, SmagorinskySgs, D2Q9>)
OPENCAL_REGISTER_COLLISION("BGK_Wale", D2Q9,
    AddSGS<BgkCollision<D2Q9>, WaleSgs, D2Q9>)
OPENCAL_REGISTER_COLLISION("MRT_Smagorinsky", D2Q9,
    AddSGS<MrtCollision<D2Q9>, SmagorinskySgs, D2Q9>)

// ---- D2Q9 全组合 (含多相) ----
OPENCAL_REGISTER_COLLISION("BGK_Guo_Smagorinsky", D2Q9,
    ComposedDynamics<D2Q9,
        AddSGS<AddForce<BgkCollision<D2Q9>, GuoForce<D2Q9>, D2Q9>,
               SmagorinskySgs, D2Q9>,
        NoMultiphase>)
OPENCAL_REGISTER_COLLISION("MRT_EDM_Wale", D2Q9,
    ComposedDynamics<D2Q9,
        AddSGS<AddForce<MrtCollision<D2Q9>, EdmForce<D2Q9>, D2Q9>,
               WaleSgs, D2Q9>,
        NoMultiphase>)
OPENCAL_REGISTER_COLLISION("ShanChen_BGK_Guo", D2Q9,
    ComposedDynamics<D2Q9,
        AddForce<BgkCollision<D2Q9>, GuoForce<D2Q9>, D2Q9>,
        ShanChenInteraction<D2Q9, CarnahanStarlingEOS>>)
OPENCAL_REGISTER_COLLISION("ShanChen_BGK_Guo_Smag", D2Q9,
    ComposedDynamics<D2Q9,
        AddSGS<AddForce<BgkCollision<D2Q9>, GuoForce<D2Q9>, D2Q9>,
               SmagorinskySgs, D2Q9>,
        ShanChenInteraction<D2Q9, CarnahanStarlingEOS>>)

// ... D3Q19 和 D3Q27 同理
// 约 40-60 个注册行覆盖所有有物理意义的组合
```

---

## 7. 性能分析

### 7.1 编译期零开销论证

```cpp
// 用户代码:
using Model = AddSGS<AddForce<BgkCollision<D3Q19>, GuoForce<D3Q19>, D3Q19>,
                     SmagorinskySgs, D3Q19>;
Model collision{omega, SmagorinskySgs{0.1}};
collision(f_in, rho, u, force, d_params, f_out);

// 经过模板展开和内联后，编译器看到的是 (伪代码):
//
// Step 1 (AddSGS): 计算 Pi_neq, S, nu_t, tau_eff
// Step 2 (AddForce): u_eff[d] = u[d] + tau_eff * force[d] / rho
// Step 3 (BgkCollision): f_out[i] = f_in[i] - 1/tau_eff * (f_in[i] - feq[i])
// Step 4 (GuoForce source_term): f_out[i] += S_i
//
// 所有函数调用通过 OPENCAL_HOST_DEVICE + 模板内联消除
// → 生成与手写融合循环等价的机器码
```

**验证方法**: 编译后对比 `objdump -d` 输出，确认无 `call` 指令（全部内联）。

### 7.2 编译时间影响

| 场景 | 实例化数量 | 说明 |
|------|-----------|------|
| 当前手写 (7 RelaxOp × 3 格点) | 21 | 基准 |
| 组合子完整注册 (~20 模型 × 5 格点) | ~100 | 每个组合体是 1 个模板实例化 |

**缓解措施**：
- 使用显式实例化（`.cu` 文件）而非头文件内隐式实例化
- 按需注册模型（用户可通过 CMake 选项 `-DOPENCAL_COLLISION_MODELS=Bgk,MRT_Guo` 缩减）
- 使用预编译头减少重复解析

### 7.3 寄存器压力分析

每个组合子的 `operator()` 引入少量临时变量：

| 组合子 | 额外寄存器估计 |
|--------|---------------|
| BgkCollision | ~8 (基准) |
| +AddForce | +2 (u_eff[]) |
| +AddSGS | +8 (Pi_neq, S, nu_t, tau_eff) |
| +LiftToMomentSpace | +Q (m[], m_eq[]) |

最差情况 (Cumulant+Guo+Smag): ~Q+18 = 45 个寄存器（D3Q19: Q=19），仍在 CUDA 255 寄存器限制内，256 线程/block 的占用率不受影响。

---

## 8. 示例：模型定义 Before/After

### 8.1 BGK + Guo 力

**Before** (`bgk.hpp`):
```cpp
template <typename Lattice>
class BgkDynamics : public core::IDynamics {
    // ... 150 行代码，力硬编码在 relax() 中
    std::array<core::real_t, Lattice::Q> relax(/* ... */) const {
        // Guo 速度偏移 — 硬编码
        core::Vector<core::real_t, Lattice::D> u_eq = u;
        for (int d = 0; d < Lattice::D; ++d)
            u_eq[d] += (1.0 / omega_) * force[d] / rho;
        // BGK 碰撞
        DeviceBgkParams params{omega_};
        BgkRelaxOp<Lattice>{}(f_in.data(), rho, u_eq.data_ptr(), &params, f_out.data());
        return f_out;
    }
};
```

**After** (combinator):
```cpp
// 模型定义 — 1 行类型别名
using BgkGuoD3Q19 = AddForce<BgkCollision<D3Q19>, GuoForce<D3Q19>, D3Q19>;

// 运行时代码 — 零包装，直接使用组合子
BgkGuoD3Q19 collision{omega};
collision(f_in, rho, u, force, d_params, f_out);
// 等价于: Guo 速度偏移 → BGK 碰撞 → Guo 源项
// 全部内联，与手写代码性能相同
```

### 8.2 MRT + Smagorinsky (新能力)

**Before**: **此组合不存在**。`SgsDecorator` 硬编码 BGK。

**After** (combinator):
```cpp
using MrtSmag = AddSGS<
    LiftToMomentSpace<BgkCollision<D3Q19>, MrtTransform<D3Q19>>,
    SmagorinskySgs, D3Q19>;

// 6 行类型别名创造了一个之前需要全新手写的模型
```

### 8.3 累积量 + Guo力 + WALE 湍流 (新能力)

**Before**: **此组合不存在**。需要手写 `CumulantGuoWaleRelaxOp` (~200 行) + `CumulantGuoWaleDynamics` (~200 行)。

**After** (combinator):
```cpp
using CumulantGuoWale = AddSGS<
    AddForce<
        LiftToMomentSpace<BgkCollision<D3Q19>, CumulantTransform<D3Q19>>,
        GuoForce<D3Q19>, D3Q19>,
    WaleSgs, D3Q19>;

// 3 行类型别名，零手写数学公式
```

### 8.4 代码量对比

| 模型 | Before (行) | After (行) | 减少 |
|------|------------|-----------|------|
| BGK | 150 | 50 (BgkCollision) | -67% |
| TRT | 180 | 30 (LiftToMoment) | -83% |
| MRT | 200 | 30 | -85% |
| Cumulant | 250 | 50 (Transform) | -80% |
| Regularized | 120 | 30 | -75% |
| Smagorinsky | 130 | 60 (AddSGS+SmagSgs) | -54% |
| WALE | 160 | 60 (AddSGS+WaleSgs) | -62% |
| **Total (7 models)** | **~1190** | **~310** | **-74%** |
| 每新增模型 (Before) | ~200 | — | — |
| 每新增模型 (After) | — | **1-3 行类型别名** | -99% |

---

## 9. 已知限制与待解决问题

### 9.1 AddSGS 的剪切感知设计

`AddSGS` 通过 `ShearAwareCollisionOp` 概念要求的 `get_shear_tau` / `modify_shear_params` 接口，对任意松弛基通用：

| Base | `get_shear_tau` 返回 | `modify_shear_params` 修改 | 体粘度影响？ |
|------|---------------------|---------------------------|:---:|
| BgkCollision | `p.tau` | `p.omega`, `p.tau` | 是 (BGK 固有限制) |
| MrtTransform<D2Q9> | `1.0 / p.s[7]` | `p.s[7]=p.s[8]=1/tau_eff` | **否** |
| MrtTransform<D3Q19> | `1.0 / p.s[9]` | `p.s[9..13]=1/tau_eff` | **否** |
| MrtTransform<D3Q27> | `1.0 / p.s[shear]` | `p.s[shear_indices]=1/tau_eff` | **否** |
| CumulantTransform | `1.0 / p.omega_nu` | `p.omega_nu=1/tau_eff` | **否** |
| TrtTransform | `1.0 / p.omega_minus` | `p.omega_minus=1/tau_eff` | **否** |

每个 Transform 封装自身剪切参数的物理知识。组合子框架无法验证 `modify_shear_params` 的正确性 — 如果 Transform 错误地修改了非剪切松弛率，SGS 效果将不正确。推荐在 Transform 单元测试中验证。

### 9.2 组合子嵌套深度限制

**现状**: 组合子通过模板继承嵌套 (`AddSGS<AddForce<BgkCollision<...>>>`)，每层增加一个模板实例化深度。

**影响**: 
- 当前设计最深嵌套为 3 层 (SGS + Force + Base)，模板实例化深度为 3
- 如果未来引入 `AddMultiphase` 和 `LiftToMomentSpace`，最深可达 5 层
- C++ 标准的模板递归深度下限为 1024 (C++11)，典型编译器默认 256-512

**结论**: 在当前和可预见的未来，嵌套深度远未触及编译器限制。此问题在 10+ 层嵌套之前无需关注。

### 9.3 格点覆盖范围

**当前支持**: D2Q5, D2Q9, D3Q7, D3Q19, D3Q27 — 所有格点的 `Lattice::c_at`, `Lattice::w_at`, `Lattice::opp_at` 已标记 `OPENCAL_HOST_DEVICE`。

**文档覆盖**: 设计文档中的示例代码使用了 D2Q9, D3Q19, D3Q27 作为代表。D2Q5 和 D3Q7 同样适用于组合子模式，只需在注册文件中增加相应的注册行：

```cpp
OPENCAL_REGISTER_COLLISION("BGK", D2Q5, BgkCollision<D2Q5>)
OPENCAL_REGISTER_COLLISION("BGK", D3Q7, BgkCollision<D3Q7>)
// ... 以及其他组合
```

### 9.4 运行时模型切换的开销

**现状**: 组合发生在编译期，所有模型类型在编译时确定。用户通过 YAML 中的 `collision_type` 字符串在运行时选择模型。

**影响**: 运行时切换模型需要 `if/else` 链或注册表查找 → 虚函数调用 `IDynamics::collide_and_stream_batch()`。虚函数调度的开销 (~1-2ns) 相对于碰撞计算 (~100ns+) 可忽略。

**但**: 无法在运行时动态组合新的模型（如 `"BGK" + "Guo" + "Smagorinsky"`）。所有需要的组合必须预先注册。这是编译期组合模式的固有限制。

**替代方案**: 如果需要运行时组合，可以使用 `std::function` 或类型擦除，但会牺牲编译期零开销保证。当前设计优先选择编译期组合。

### 9.5 C++20 概念的工具链要求

**现状**: 设计文档中的 `concept` 定义是**文档性伪代码**，用于精确描述类型约束。实际实现阶段有两个选择：

| 方案 | 编译器要求 | 优点 | 缺点 |
|------|-----------|------|------|
| C++20 concepts | GCC 10+, Clang 10+, MSVC 19.30+, nvcc 12.0+ | 编译期报错清晰 | 需要确认 CUDA 工具链版本 |
| SFINAE / `static_assert` | 任意 C++17 编译器 | 兼容性最大 | 错误信息较差 |

**建议**: 初期使用 `static_assert` + SFINAE (兼容 CUDA 11.x)，在 nvcc 12 普及后迁移到 C++20 concepts。

### 9.6 多相流模型与组合子设计的适用边界

**核心问题**: 组合子设计（以 `CollisionOp` 统一签名为核心）能否覆盖四种主流多相流模型？

#### 9.6.1 四种模型的数学结构分解

将每种多相流模型的碰撞步骤拆解为"计算什么 + 在哪里执行"：

| 模型 | 碰撞修改方式 | 计算位置 | 跨分布？ | 非局部？ |
|------|------------|----------|:---:|:---:|
| **Shan-Chen (伪势)** | `f_out = collide(f_in, f_eq) + S(F_int)` | pre_collision 计算 F_int → ForceView → AddForce 应用 | ✗ | ✓ (邻居 ψ) |
| **Free Energy (力形式)** | 同上: `F = -ρ∇μ` | pre_collision 计算 μ → ForceView → AddForce 应用 | ✗ | ✓ (∇ρ, ∇²ρ) |
| **Free Energy (压力张量形式)** | `f_eq` **本身被修改**: 嵌入非理想压力张量 P^{nonideal} | 碰撞内部: 修改后的 f_eq | ✗ | ✓ (需要 ∇ρ) |
| **Color Gradient** | `f_out = collide + perturbation + recolor` | perturbation 是力, **recolor 跨两个 PDF 重新分配质量** | **✓** | ✓ |
| **Phase Field (HCZ)** | 双分布: 动量分布 + 序参数分布, 通过力耦合 | pre_collision 计算 F_φ → ForceView → AddForce 应用 | ✓ (两分布, 但碰撞各自独立) | ✓ |

#### 9.6.2 组合子设计的适用范围

```
                    ┌─────────────────────────────────────────┐
                    │   组合子设计适用 (per-distribution)      │
                    │                                         │
                    │   collide(f_in, f_eq) + S(force)         │
                    │                                         │
                    │   ✅ Shan-Chen                           │
                    │   ✅ Free Energy (力形式)                  │
                    │   ✅ Phase Field (动量分布的碰撞部分)      │
                    │   ✅ 所有模型的力 + SGS 组合              │
                    │     (如 AddSGS<AddForce<Bgk, Guo>, Smag>) │
                    └─────────────────────────────────────────┘
                                        │
                    ┌───────────────────┴───────────────────────┐
                    │   需要其他机制 (scheduler / sweep)         │
                    │                                          │
                    │   ❌ 跨分布操作 — Color Gradient recolor  │
                    │   ❌ 修改 f_eq 本身 — Free Energy 压力张量 │
                    │   ❌ 非局部计算 — 所有模型的邻居依赖        │
                    │                                          │
                    │   这些由 ISweep (pre/post_collision) 处理  │
                    └──────────────────────────────────────────┘
```

#### 9.6.3 正确的架构：组合子 + Scheduler 分工

多相流的完整架构不是在组合子里实现一切，而是**组合子负责碰撞内部的力修正，Scheduler 负责碰撞外的耦合编排**：

```
时间步:
  Phase A (Pre-collision sweeps):
    ├── ShanChenInteractionSweep:   遍历所有节点, 计算 F_int = -G ψ ∇ψ
    │   → 写入 ForceView (per-node force)
    ├── ChemicalPotentialSweep:     计算 μ = f(ρ, ∇ρ, ∇²ρ)
    │   → 写入 ScalarView
    └── BoussinesqForceSweep:       计算 F_buoy = ρ₀ g β (T - T_ref)
        → 累加到 ForceView

  Phase B (Collision — 组合子负责):
    └── ComposedCollision(f_in, rho, u, force, d_params → f_out)
        其中 force 已经包含了所有 sweep 写入了 ForceView 的贡献:
          force = F_int + F_gravity + F_buoy + F_IBM + ...

  Phase C (Post-collision sweeps):
    ├── ColorGradientRecolorSweep:  跨两个 PDF 的 recoloring (跨分布)
    └── IBMFeedbackSweep:           浸入边界反馈力
```

**关键洞察**：多相模型之间的差异主要在 **Phase A 的 sweep 实现**（如何计算相互作用力/化学势），而非 Phase B 的碰撞算子。碰撞算子始终是同一个 `force → f_out` 模式。

#### 9.6.4 各种模型的实现路径

**Shan-Chen**: ✅ 完全适用。
```
Phase A: ShanChenSweep → ForceView
Phase B: AddForce<BgkCollision, GuoForce>
```

**Free Energy (力形式)**: ✅ 完全适用。
```
Phase A: ChemicalPotentialSweep → ForceView
Phase B: AddForce<BgkCollision, GuoForce>
```

**Free Energy (压力张量形式)**: ⚠️ 需要一个新的**叶节点碰撞算子**，而非组合子。
```cpp
struct FreeEnergyPressureCollision<Lattice> {
    // 在 operator() 内部计算修改后的 f_eq (含非理想压力张量)
    // 这需要读取 ScalarView 中的 κ, μ — 但 operator() 没有访问权限
    // → 需要在 GATHER 阶段额外读取 ScalarView
};
```
这个模型对组合子设计提出了本质挑战：**它的修改不是"叠加力"，而是"修改平衡态本身"**。这不是组合子能优雅处理的。需要一个不同的实现方式。

**Color Gradient**: ⚠️ 跨分布操作不适合组合子。
```
Phase B: 每个分布独立碰撞 (组合子适用)
Phase C: ColorGradientRecolorSweep 跨两个 PDF 操作 (组合子不适用)
```

**Phase Field**: ✅ 动量分布适用，序参数分布独立演化。
```
Distribution 1 (动量):  AddForce<BgkCollision, GuoForce>  ← 组合子
Distribution 2 (序参数): BgkCollision (独立的分布函数)
Coupling: Scheduler 管理两个分布的同步
```

#### 9.6.5 终态架构

组合子设计已经完整覆盖了多相流的需求。总结：

```
┌─ CollisionOp 组合子 (局部, 逐点, GPU 兼容) ─────────────────────┐
│                                                                  │
│  BgkCollision  →  LiftToMomentSpace  →  AddForce  →  AddSGS     │
│  (叶节点)          (矩空间提升)          (力方案)      (湍流)     │
│                                                                  │
│  统一 6 参数签名: (f_in, rho, u, force, d_params, f_out)        │
│  所有组合子满足 CollisionOp 概念                                  │
└──────────────────────────────┬───────────────────────────────────┘
                               │
                               │ ComposedDynamics 持有
                               ▼
┌─ MultiphaseInteraction 策略 (非局部, 拥有 PdfView 访问) ─────────┐
│                                                                  │
│  NoMultiphase           — 单相流 (默认)                           │
│  ShanChenInteraction<EOS>  — 伪势模型                             │
│  FreeEnergyInteraction<EOS> — 自由能模型 (力形式)                  │
│                                                                  │
│  在 pre_collision_hook 中执行 → 写入 ForceView                   │
│  → 下一次碰撞由 AddForce 消费                                     │
└──────────────────────────────────────────────────────────────────┘
```

多相流 = `ComposedDynamics<Lattice, CollisionOp, MultiphaseInteraction>`。CollisionOp 和 MultiphaseInteraction 正交组合。每个多相模型的新增工作仅为实现一个 `MultiphaseInteraction` 策略类（~50 行代码），无需重复实现碰撞逻辑。

---

## 附录 A: 文件组织

```
include/OpenCAL/dynamics/combinator/
    ├── concepts.hpp              # CollisionOp / ForceScheme / SgsModel 概念
    ├── collision_op.hpp          # CollisionOp 统一 6 参数签名定义
    ├── base/
    │   └── bgk_collision.hpp     # BgkCollision<Lattice> (叶节点)
    ├── lift/
    │   ├── lift_to_moment_space.hpp  # LiftToMomentSpace<Base, Transform>
    │   ├── mrt_transform.hpp     # MrtTransform<D2Q9>, <D3Q19>, <D3Q27>
    │   ├── trt_transform.hpp     # TrtTransform<L>
    │   └── cumulant_transform.hpp # CumulantTransform<D3Q19>
    ├── force/
    │   ├── add_force.hpp         # AddForce<Base, ForceScheme, L>
    │   ├── guo_force.hpp         # GuoForce<Lattice>
    │   ├── edm_force.hpp         # EdmForce<Lattice>
    │   └── velocity_shift.hpp    # VelocityShiftForce<Lattice>
    ├── sgs/
    │   ├── add_sgs.hpp           # AddSGS<Base, SgsModel, L>
    │   ├── smagorinsky_sgs.hpp   # SmagorinskySgs
    │   └── wale_sgs.hpp          # WaleSgs
    ├── multiphase/               # 多相流策略 (ComposedDynamics 层)
    │   ├── multiphase_concept.hpp      # MultiphaseInteraction 概念
    │   ├── no_multiphase.hpp           # NoMultiphase (默认单相)
    │   ├── shan_chen_interaction.hpp   # ShanChenInteraction<EOS>
    │   ├── free_energy_interaction.hpp # FreeEnergyInteraction<EOS>
    │   └── eos/                        # 状态方程库
    │       ├── ideal_gas.hpp
    │       ├── carnahan_starling.hpp
    │       ├── van_der_waals.hpp
    │       └── peng_robinson.hpp
    ├── composed_dynamics.hpp     # ComposedDynamics<L, Collision, Interaction>
    ├── registered_models.hpp     # OPENCAL_REGISTER_COLLISION 调用
    └── model_aliases.hpp         # 用户友好的类型别名

src/backend/
    ├── gpu_composed_collision.cu # GPU kernel + 显式实例化
    └── gpu_composed_collision.cuh# kernel 声明

# 跨分布操作 (Color Gradient recoloring 等) 保留在 scheduler 层:
include/OpenCAL/dynamics/multiphase/sweeps/
    └── color_recoloring.hpp      # ISweep, 非 CollisionOp
```

---

## 附录 B: 对其他模块的影响分析

### B.1 影响总览

```
                    ┌──────────────────────────────────────┐
                    │          改动规模                     │
                    │                                      │
    零改动          │  domain/  boundaries/  observers/    │
                    │  communication/  io/  preprocessing/ │
                    │                                      │
    极小改动        │  physics/  core/                     │
    (字符串替换)    │                                      │
                    │                                      │
    中等改动        │  pipeline/                          │
    (CollisionType  │                                      │
     → Composed-    │                                      │
     Dynamics)      │                                      │
                    │                                      │
    核心改动        │  dynamics/  backend/                │
    (已在设计文档   │                                      │
     范围内)       │                                      │
                    └──────────────────────────────────────┘
```

### B.2 逐模块分析

#### ✅ 零改动模块

| 模块 | 原因 |
|------|------|
| **domain/** | `PdfView`、`MacroView`、`ForceView`、`FieldStorage`、`NeighborOffsets` — 全部接口不变。组合子的 `operator()` 接受 `f_in[]` 和 `u[]` 裸数组，与 View 无关。 |
| **boundaries/** | 边界条件作用于 PDF 和宏场，不依赖碰撞模型类型。边界注册和调度不受影响。 |
| **observers/** | 从 `MacroView` 读取 ρ、u，与碰撞模型无关。 |
| **communication/** | MPI halo 交换传输 PDF 裸数据，不关心碰撞类型。 |
| **io/** | VTK 导出、checkpoint 读写 FieldStorage，不变。 |
| **preprocessing/** | STL 体素化、SDF 计算、BVH 与碰撞模型完全解耦。 |

#### ⚡ 极小改动 (字符串替换级别)

**core/** —

| 文件 | 改动 |
|------|------|
| `component_factory.hpp` | 不变 — 工厂模式签名 `create(name, args...) → unique_ptr<AbstractType>` 无需修改 |
| `model_registry.hpp` | 不变 — 物理模型注册与碰撞类型无关 |
| `lattice_defs.hpp` | `LatticeFactory::create_fluid_dynamics()` — 增加一个重载接受 `CollisionType` + `InteractionType` 两个字符串，或改为直接从 `ComposedDynamics` 模板实例化 |

**physics/** —

`IPhysicsModel` 接口不变。`assemble()` 方法中碰撞类型指定从单一字符串改为两个字符串：

```cpp
// 重构前
void IsothermalFlowModel::assemble(SimulationAssembly& sim, ...) {
    sim.set_collision_type("BGK");
    sim.set_omega(1.0 / tau);
}

// 重构后
void IsothermalFlowModel::assemble(SimulationAssembly& sim, ...) {
    sim.set_collision_type("BGK_Guo_Smagorinsky");  // 字符串变化
    sim.set_omega(1.0 / tau);
    // 单相流: interaction 默认为 NoMultiphase, 无需显式设置
}

// 多相流
void PseudopotentialModel::assemble(SimulationAssembly& sim, ...) {
    sim.set_collision_type("BGK_Guo");
    sim.set_interaction("ShanChen", G, "CarnahanStarling");  // 新增行
    sim.set_omega(1.0 / tau);
}
```

**改动量**: 每个物理模型 ~3 行。

#### 🔧 中等改动

**pipeline/** —

| 文件 | 改动 | 说明 |
|------|------|------|
| `simulation_assembly.hpp` | `Distribution` 结构体增加字段 | `string collision_type` → `string collision_type` + `string interaction_type` + `any interaction_params` |
| `simulation.cpp` | `compile_collision_sweeps()` | 在 `ComponentFactory` 查找后，根据 `interaction_type` 创建对应的 `ComposedDynamics` 实例。`NoMultiphase` 为默认值 |
| `simulation.cpp` | `compile_gpu_setup()` | 参数上传逻辑需适配 `ComposedDynamics::device_params()` 的调用 |
| `scheduler.hpp` | **不变** | 调度器只看 `ISweep` 接口，`ComposedDynamics` 仍实现 `IDynamics` → `ISweep` |

核心改动在 `compile_collision_sweeps()` 中的一段 ~30 行代码：
```cpp
// 重构前
auto dyn = LatticeFactory::create_fluid_dynamics(
    lattice_tag, d.collision_type, pdf_any, macro, omega);

// 重构后
auto dyn = LatticeFactory::create_composed_dynamics(
    lattice_tag, d.collision_type, d.interaction_type,
    pdf_any, macro, force_any, omega, d.interaction_params);
```

**改动量**: `simulation.cpp` 中 ~50 行。

#### 🔴 核心改动 (已在设计文档范围内)

**dynamics/** — 整个模块重写：

| 删除 | 新增 |
|------|------|
| `BgkDynamics`, `TrtDynamics`, `MrtDynamics`, `CumulantDynamics`, `RegularizedDynamics` | `ComposedDynamics<L, Collision, Interaction>` 一个统一壳 |
| `SmagorinskyDynamics`, `WaleDynamics` | `AddSGS` + `SmagorinskySgs` / `WaleSgs` |
| `SgsDecorator` | `AddSGS` 继承链 |
| `BgkRelaxOp`, `TrtRelaxOp`, `MrtRelaxOp`, ... `WaleRelaxOp` (7 个 RelaxOp 文件) | `BgkCollision` + `RegularizedCollision` (2 个叶节点) + `LiftToMomentSpace` + `AddForce` + `AddSGS` (4 个组合子) |

**backend/** — GPU kernel 重构：

| 删除 | 新增 |
|------|------|
| `CollisionParamExtractor` 特征类 (7 个特化) | 组合子自身的 `get_tau` / `get_omega` 静态方法 |
| Guo 偏移硬编码在 kernel 中 | 移入 `AddForce` 组合子 |
| 21 个显式模板实例化 `launch_generic_collision_kernel<L, RelaxOp>` | ~100 个 `launch_composed_collision_kernel<L, ComposedCollision>` 实例化 |

### B.3 改动热力图

```
模块              改动量      风险
─────────────────────────────────────
dynamics/         ██████████  高  (设计文档核心范围)
backend/          ████████    高  (设计文档核心范围)
pipeline/         ███         中  (simulation.cpp 局部)
core/             █           低  (添加工厂重载)
physics/          █           低  (字符串变更)
domain/           ·           零
boundaries/       ·           零
observers/        ·           零
communication/    ·           零
io/               ·           零
preprocessing/    ·           零
```

### B.4 关键接口不变

以下接口在重构前后**签名完全不变**，保证了其他模块的零改动：

| 接口 | 签名 |
|------|------|
| `IDynamics::collide_and_stream_batch()` | `(span<const Index>, int parity) → void` |
| `IDynamics::needs_pre_collision_hook()` | `() → bool` |
| `IDynamics::pre_collision_hook()` | `(span<const Index>, int parity) → void` |
| `IDeviceSyncable::device_params_dirty()` | `() → bool` |
| `ISweep::execute()` | `(int parity, Index step) → void` |
| `PdfView::operator[]` | `(Index) → PdfArray` |
| `MacroView::rho/u` | `(Index) → real_t / Vector` |
| `ForceView::force` | `(Index) → Vector` |
| GPU kernel 调用签名 | `launch_*(d_pdfs, d_macro, d_force, d_params, ...)` |

---

## 附录 C: 关键决策记录

| ID | 决策 | 理由 |
|----|------|------|
| D1 | 使用模板嵌套而非虚函数 | 编译器可完全内联，GPU 兼容 |
| D2 | AddSGS 通过覆写 Base::param_type 栈副本来传递有效参数 | void* 往返类型一致，无 UB |
| D3 | 统一 6 参数 `operator()` 签名 | 消除 C++ 名称隐藏和 `if constexpr(has_force)` kernel 分派 |
| D4 | 删除 CollisionParamExtractor | get_tau/get_omega 成为 RelaxOp 成员，减少特征类 |
| D5 | 保持 SoA 内存布局和全局索引寻址 | 与 `gpu_collision.cu` 的 `FieldStorage` 分配方式一致 |
| D6 | 显式实例化在 `.cu` 文件中 | 控制编译时间，避免头文件膨胀 |
| D7 | Concepts 使用值语义 `std::same_as<bool>` 而非 `const bool&` | `static constexpr bool` 是 prvalue，不可绑定到引用 |
| D8 | 统一 6 参数签名，`force` 作为始终存在但可被忽略的形参 | 不使用 force 的叶节点用 `[[maybe_unused]]` 标记，零开销 |
| D9 | AddSGS 通过 `get_shear_tau` / `modify_shear_params` 剪切感知接口支持任意松弛基 | MRT/Cumulant/TRT 各封装自身剪切参数索引，AddSGS 不硬编码参数布局 |
| D10 | 剪切感知接口的责任由 Transform 作者承担 | Transform 必须正确定义剪切松弛率索引；组合子框架无法验证其正确性 |
| D11 | 组合子使用模板继承 (is-a) 而非组合持有 (has-a) | 继承带来名称隐藏和静态方法转发开销；但避免了对 Base 的显式 `get_tau`/`get_omega` 等转发样板。长期可考虑改为使用 containment + 宏转发 |
| D12 | `AddSGS` 在力之后运行（使用 u_eff 计算应变率） | 这是物理近似 (|F|/|u| ≪ 1)；高外力场景通过嵌套顺序缓解 |
| D13 | Cumulant / CentralMoment 实现为叶节点 → Transform | 首次实现为独立叶节点以快速验证；P2 已迁移至 `LiftToMomentSpace<Bgk, *Transform>` 架构 |
| D14 | SFINAE 替代 C++20 concepts | 兼容 CUDA 11.x (nvcc 不支持 concepts)；提供 `is_collision_op_v` / `is_shear_aware_collision_op_v` traits |
| D15 | CPU + GPU 注册分两个独立文件 | CUDA `<<<...>>>` 语法限制无法在 MSVC 编译的头文件中使用；`registered_models.hpp` (CPU) + `gpu_combinator_collision.hpp` (GPU) 分工明确 |

---

## 附录 D: 实现现状与设计差异

> 最后更新: 2026-06-19

### D.1 已完全对齐设计的部分

| 设计章节 | 实现 |
|---------|------|
| §3.1 CollisionOp 概念 | 6 参数签名、能力标志、静态参数访问全部就绪 |
| §3.2 ForceScheme | Guo + EDM + VelocityShift 三种方案 |
| §3.3 SgsModel | SmagorinskySgs + WaleSgs |
| §4.1-4.5 组合子库 | Layer 0 (Bgk, Regularized) + Layer 1 (LiftToMomentSpace + MRT/TRT/Cumulant/CM) + Layer 2 (AddForce, AddSGS) |
| §4.8 MultiphaseInteraction | NoMultiphase + ShanChenInteraction + FreeEnergyInteraction (见 P4) |
| §5 GPU Kernel | launch_composed_collision_kernel + entry + registry |
| §6 注册系统 | CPU (ComponentFactory) + GPU (GpuCollisionRegistry) 双注册 |
| §8 Before/After | 所有类型别名均可表达 |

### D.2 有意识的设计差异

| 差异 | 原因 |
|------|------|
| C++20 concepts → SFINAE | CUDA 11.x 工具链限制 (nvcc 12 普及后可迁移) |
| `OPENCAL_REGISTER_COLLISION` 统一宏 → 分离的 CPU/GPU 注册 | CUDA `<<<...>>>` 语法仅 nvcc 可编译 |
| Cumulant / CentralMoment 首次实现为叶节点 | 快速功能验证; P2 已迁移至 Transform 架构 |
| `ComposedDynamics` 使用 `gather_then_collapse` + `relax()` 桥接 | 重用现有 collapse 基础设施; 组合子的 `operator()` 通过 `relax()` 间接调用 |

### D.3 待完成项

| 优先级 | 项 | 状态 |
|:------:|----|:----:|
| P0 | 编译 + 腔流回归测试 | 待运行 |
| P1 | 旧文件物理删除 (`.hpp` 文件已全部注释) | 待编译验证后 |
| P6 | 渠道流湍流验证 + GPU vs CPU 对比 | 待运行 |

