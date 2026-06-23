# 统一碰撞接口扩展 + ZCS 相容守恒流体求解器

## Context

当前代码库已有组合子框架（[combinator_collision_design.md](doc/combinator_collision_design.md)），实现了：
- `BgkCollision` / `RegularizedCollision`（叶节点）
- `AddForce<Base, ForceScheme>` / `AddSGS<Base, SgsModel>`（组合子）
- `LiftToMomentSpace<Base, Transform>`（矩空间提升）
- 统一 6 参数签名 `operator()(f_in, rho, u, force, d_params, f_out)`

但该签名缺少 **节点索引 `idx`** 和 **逐节点额外数据通道**，导致两个问题：
1. **`PhaseFieldDynamics`** 无法用组合子表达——它需要读流体速度（跨分布）和写 ScalarView
2. **ZCS 相容守恒流体**无法用组合子表达——它需要逐节点的 `m^(φC)` 和 `∇ρ` 来构造不同的平衡态和力分布

## 设计目标

1. **CollisionOp 签名扩展**：6 参数 → 7 参数（+`idx`），所有组合子可访问逐节点额外数据
2. **ExtraDataView**：统一的逐节点额外数据通道，替代各动力学类的手动数据搬运
3. **PhaseFieldDynamics 退役**：用标准 ComposedDynamics + ChemicalPotentialSource 替代
4. **ZCS 求解器**：仅需新增两个策略类（ZcsEquilibrium、ZcsForce），其余复用组合子框架

## 统一架构

```
ExtraDataView (逐节点数据总线)
  ├── scalar_views:   { "m_phi_c_x", "m_phi_c_y", "grad_rho_x", "grad_rho_y", ... }
  ├── macro_views:    { "fluid_velocity" → MacroView* }  // 跨分布引用
  └── read/write by idx

CollisionOp (统一 7 参数, OPENCAL_HOST_DEVICE)
  operator()(f_in, rho, u, force, d_params, f_out, idx)
                                                    ↑ 新增

gather_then_collapse 扩展:
  + ExtraDataView*       // 透传给 CollisionOp
  + velocity_override    // 标量分布用流体速度替代 (1/ρ)Σ c_i f_i
```

三种动力学统一为：

```
标准流体:    ComposedDynamics<D2Q9, AddForce<BgkCollision, GuoForce>>
相场标量:    ComposedDynamics<D2Q5, AddSource<BgkCollision, ChemicalPotentialSource>>
ZCS 相容流体: ComposedDynamics<D2Q9, AddForce<ZcsBgkCollision, ZcsForce>>
```

其中 `ZcsBgkCollision` = `BgkCollision` 的参数化变体，使用 `compute_zcs_feq` 替代 `compute_feq`。

## 修改清单

### Step 1: CollisionOp 签名扩展（核心框架改动）

**1a. `collision_concepts.hpp`** — CollisionOp 概念定义
- 统一签名增加 `core::Index idx` 参数

**1b. 所有叶节点和组合子的 `operator()`** — 增加 `[[maybe_unused]] core::Index idx`
| 文件 | 改动 |
|------|------|
| `bgk_collision.hpp` | `operator()` 加 `idx` 参数 |
| `regularized_collision.hpp` | 同上 |
| `add_source.hpp` | 同上，透传给 Base 和 SourceScheme |
| `add_sgs.hpp` | 同上，透传给 Base |
| `lift_to_moment_space.hpp` | 同上 |
| `guo_force.hpp` | 静态方法不需要 idx（力只依赖 force[] 和 u[]） |
| `chemical_potential_source.hpp` | `apply_source_term` 加 `idx` 参数 |

**1c. `relaxation_kernel.hpp`** — `gather_then_collapse` 两个重载
- 签名增加 `const ExtraDataView* extra = nullptr` 和 `const core::real_t* velocity_override = nullptr`
- 当 `velocity_override != nullptr`：用提供的速度替代 `compute_velocity()` 结果
- 透传 `idx` 和 `extra` 给 `relax_op.relax()`

**1d. `composed_dynamics.hpp`** — `relax()` 方法
- 签名增加 `core::Index idx` 和 `const ExtraDataView* extra`
- 透传给 `collision_(f_in, rho, u, force, d_params, f_out, idx)`

**1e. GPU kernel** — `gpu_composed_collision.cu`
- `launch_composed_collision_kernel` 增加 `extra_data` 参数和 `idx` 透传

### Step 2: ExtraDataView — 统一逐节点数据总线

#### 2a. 需求分析

通过调研所有相场/多相流模型，逐节点额外数据可归为三类：

| 类别 | 分量数 | 示例 |
|------|--------|------|
| **标量 Scalar** | 1 | `φ`, `μ`, `T`, `p`, `∇²φ`, `∇²ρ` |
| **矢量 Vector** | D | `λn`, `m^(φC)`, `∇ρ`, `∇φ`, `F_s` |
| **跨分布宏场 Macro** | 1+D | 流体速度（供标量平流用）、流体密度 |

张量（如 `M_2F`、`S`）通过对称性可分解为 D(D+1)/2 个标量，或直接由 `u` 和 `F` 在碰撞内部实时计算（`M_2F ≈ uF + Fu`），无需持久存储。因此 ExtraDataView 只需支持标量、矢量、宏场三类。

#### 2b. 存储基元：复用 ScalarView

矢量 = D 个命名 ScalarView 的逻辑组合。例如 `m^(φC)` 存储为 `"m_phi_c_0"`、`"m_phi_c_1"` 两个 ScalarView。ExtraDataView 在上层提供矢量读写 API，底层通过 `DistributionSpec::scalar_fields` 分配。

这样设计的优点：
- 复用现有 FieldStorage / ScalarView，无需新增存储类型
- IO/checkpoint 自动支持（scalar_fields 已集成）
- GPU 端只需传递 `real_t*` 数组

#### 2c. API 设计

**CPU 注册阶段**（字符串 → 整数句柄）：

```cpp
struct ExtraDataView {
    static constexpr int MAX_SCALARS = 32;
    static constexpr int MAX_VECTORS = 8;
    static constexpr int MAX_MACROS  = 4;

    // ── 注册（setup 阶段，CPU only）──

    /// 注册只读标量通道，返回句柄
    int reg_scalar_in(const std::string& name, const ScalarView* view);

    /// 注册读写标量通道
    int reg_scalar_out(const std::string& name, ScalarView* view);

    /// 注册只读矢量通道（D 个连续 ScalarView），返回基句柄
    int reg_vector_in(const std::string& name, const ScalarView* comps[D]);

    /// 注册跨分布宏场引用
    int reg_macro(const std::string& name, const MacroView* view);

    // ── 热路径访问（CPU + GPU, 内联）──

    inline real_t read_scalar(int handle, Index idx) const {
        return scalars_in_[handle]->operator()(idx);
    }
    inline void write_scalar(int handle, Index idx, real_t val) {
        scalars_out_[handle]->operator()(idx) = val;
    }
    inline void read_vector(int handle, Index idx, real_t out[D]) const {
        for (int d = 0; d < D; ++d)
            out[d] = scalars_in_[handle + d]->operator()(idx);
    }
    inline real_t read_macro_ux(int handle, Index idx) const {
        return macros_[handle]->ux(idx);
    }
    // ... read_macro_rho, read_macro_uy, read_macro_uz

private:
    // 热路径数据（平坦数组，GPU 可访问）
    const ScalarView* scalars_in_[MAX_SCALARS];
    ScalarView*       scalars_out_[MAX_SCALARS];
    const MacroView*  macros_[MAX_MACROS];

    // 注册映射（CPU only, 不在热路径）
    std::unordered_map<std::string, int> name_to_handle_;
    int next_scalar_ = 0, next_vector_ = 0, next_macro_ = 0;
};
```

**GPU 端**：ExtraDataView 的 GPU 等价结构体使用 `const real_t*` 和 `real_t*` 指针数组（GPU 不支持 ScalarView 的成员函数，展开为直接指针）：

```cpp
struct DeviceExtraData {
    const real_t* scalars_in[MAX_SCALARS];
    real_t*       scalars_out[MAX_SCALARS];
    const real_t* macros_rho[MAX_MACROS];
    const real_t* macros_ux[MAX_MACROS];
    const real_t* macros_uy[MAX_MACROS];
    const real_t* macros_uz[MAX_MACROS];
    int num_scalars, num_vectors, num_macros;
};
```

#### 2d. 各模型使用的 ExtraData 通道

| 模型 | 标量 in | 矢量 in | 宏场 in | 标量 out |
|------|---------|---------|---------|----------|
| **标准流体** | — | — | — | — |
| **相场标量** | — | `λn`（从 pf_force, D 分量） | `fluid`（速度） | `phi` |
| **ZCS 流体** | `p`? | `m^(φC)`（D 分量）, `∇ρ`（D 分量） | — | `p`? |
| **Boussinesq** | `T` | — | — | — |
| **Shan-Chen** | — | — | — | — |
| **Free Energy** | — | — | — | — |

注：`p`（压力）在 ZCS 碰撞内部由 `g_i` 计算，可能不需要持久存储。`∇ρ` 可由耦合扫掠写入，或在碰撞内部由 `dρ/dφ · ∇φ` 实时计算。

#### 2e. 配置方式

ExtraDataView 在 `ComposedDynamics` 构造时建立。通过扩展 `DistributionSpec` 或 `IPhysicsModel::assemble()` 绑定：

```cpp
// 在 PhaseFieldModel::assemble() 或 init_fields() 中:
auto& extra = sim.distributions[1].extra_data;
extra.reg_vector_in("lambda_n", lambda_n_comps);    // pf_force 的分量
extra.reg_macro("fluid", &sim.distributions[0].macro_view.value());
extra.reg_scalar_out("order_parameter", &phi_view);
```

`scalar_fields` 中声明的基础标量场（如 `"order_parameter"`）自动注册到 ExtraDataView。

#### 2f. 设计原则与可扩展性

ExtraDataView 遵循三条核心原则，确保持久可扩展：

1. **基元即标量**：所有复杂类型（矢量、张量）由 ScalarView 组合而成。新增通道只需在 `DistributionSpec::scalar_fields` 中加一行声明，IO/checkpoint/GPU 传输自动继承。不需要新增 View 类型。

2. **名字 → 句柄 → 平坦数组**：CPU 侧用字符串注册，setup 阶段映射为整数句柄；GPU 侧直接用句柄索引指针数组。新增模型只需定义新的句柄 ID，不需要修改 ExtraDataView 类本身。

3. **非侵入式、非拥有**：ExtraDataView 只是指向已有存储的指针集合。预碰撞扫掠正常写入 ScalarView/ForceView/MacroView；碰撞步骤通过 ExtraDataView 句柄读取同一块内存。现有代码零破坏。

新增一个相场模型（如 Cahn-Hilliard、蒸发相变、电润湿）只需：
- 在 `scalar_fields` 声明新标量（如 `"chem_potential"`, `"temperature"`）
- 在预碰撞扫掠中写入这些标量场
- 在碰撞算子中通过 `extra->read_scalar(handle, idx)` 读取
- 不修改 ExtraDataView、ComposedDynamics、gather_then_collapse 的代码

### Step 3: ZCS 平衡态和力方案

**新文件 `include/OpenCAL/dynamics/multiphase/phase_field/zcs_equilibrium.hpp`**

ZCS 平衡态与标准 `compute_feq` 的区别：

| | 标准 BGK | ZCS |
|---|---|---|
| 压力项 | `w_i * ρ` | `α_i(p)` — 解耦的独立压力 |
| 二阶矩 | `ρuu` | `ρuu + m^(φC)u` |
| i=0 项 | `w_0*ρ*(1 - u²/2cs²)` | `(w_0-1)p/cs² + ρ_0 - w_0/(2cs²)(ρu² + m^(φC)·u)` |

两种平衡态共享相同的函数签名结构，因此 `BgkCollision` 通过模板参数 `EquilibriumFunc` 切换：

```cpp
// 现有定义
template <typename Lattice>
struct BgkCollision { ... };  // 硬编码 compute_feq

// 扩展后
template <typename Lattice,
          typename EquilibriumFunc = DefaultEquilibrium<Lattice>>
struct BgkCollision {
    void operator()(f_in, rho, u, force, d_params, f_out, idx) const {
        for (int i = 0; i < Q; ++i) {
            feq = EquilibriumFunc::compute(i, rho, u, force, idx, extra);
            f_out[i] = f_in[i] - omega * (f_in[i] - feq);
        }
    }
};

// ZCS 变体
template <typename Lattice>
struct ZcsEquilibrium {
    static real_t compute(int i, real_t rho, const real_t u[],
                          const real_t force[], Index idx,
                          const ExtraDataView* extra) {
        // 从 extra 读取 m^(φC), p
        // 返回 g_i^eq = α_i(p) + s_i(φ, u)
    }
};

using ZcsBgkCollision = BgkCollision<D2Q9, ZcsEquilibrium<D2Q9>>;
```

**`DefaultEquilibrium<L>::compute()`** 就是当前 `compute_feq` 的包装，`force` 和 `extra` 参数标记为 `[[maybe_unused]]`。向后完全兼容。

**新文件 `include/OpenCAL/dynamics/multiphase/phase_field/zcs_force.hpp`**

```cpp
template <typename Lattice>
struct ZcsForce {
    static constexpr ForceMode mode = ForceMode::VelocityShift;
    static constexpr ForceVariant variant = ForceVariant::Zcs;
    static constexpr bool has_post_collision_source_term = true;

    // 速度偏移: 与 Guo 相同（论文笔记 1 简化 M_2F ≈ uF+Fu）
    static void compute_effective_velocity(u, force, rho, tau, u_eff);

    // ZCS 力源项: 比 Guo 多了 u·∇ρ 项
    // F_i = w_i·[u·∇ρ + c_i·F/cs² + (uF+Fu-cs²·u·∇ρ·I):(c_i c_i-cs²·I)/(2cs⁴)]
    static void compute_source_term(f_in, rho, u, force, omega,
                                    f_out, idx, extra);
};
```

与 `GuoForce` 的差异仅在于 `compute_source_term` 多了一项 `u·∇ρ`，该项从 `extra->read_vector("grad_rho", idx, grad_rho)` 读取。

### Step 4: PhaseFieldDynamics 退役

**修改 `include/OpenCAL/physics/phasefield.hpp`**
- `init_fields()` 不再手动创建 `PhaseFieldDynamics`
- 改为配置 ExtraDataView（绑定 fluid_macro → "fluid_velocity"）
- 标量分布使用标准 `ComposedDynamics<D2Q5, AddSource<BgkCollision, ChemicalPotentialSource>>`
- 通过 `velocity_override` 机制让 gather_then_collapse 使用流体速度

**修改 `include/OpenCAL/dynamics/multiphase/phase_field/chemical_potential_source.hpp`**
- `apply_source_term` 增加 `idx` 参数
- 从 `ExtraDataView` 读取 `λ n`（由耦合扫掠写入 pf_force）

**删除 `include/OpenCAL/dynamics/multiphase/phase_field/phase_field_dynamics.hpp`**

### Step 5: ZCS 流体求解器集成

**修改 `include/OpenCAL/physics/phasefield.hpp`**
- 流体分布使用 `ComposedDynamics<D2Q9, AddForce<ZcsBgkCollision, ZcsForce>>`
- 配置 ExtraDataView（绑定 m_phi_c_* 和 grad_rho_* 标量场）
- 新增 ZCS 专用的 `distribution_specs()` 配置或新的碰撞类型名

**修改 `src/dynamics/multiphase/phase_field/phase_field_coupling.cpp`**
- 扩展耦合扫掠，将 `m^(φC)` 和 `∇ρ` 写入流体分布的额外标量场
- 通过 ExtraDataView 的 ScalarView 写入

**修改 `include/OpenCAL/pipeline/simulation_assembly.hpp`**
- Distribution 结构体增加 `extra_data_views` 成员

**修改 `registered_models.hpp`**
- 注册新的碰撞类型 "ZCS_Guo" = `ComposedDynamics<D2Q9, AddForce<ZcsBgkCollision, ZcsForce>>`

### Step 6: GPU 路径

- 扩展 GPU kernel 支持 `ExtraDataView` 的 GPU 端实现（设备指针数组）
- `ZcsBgkCollision` 和 `ZcsForce` 标记 `OPENCAL_HOST_DEVICE`

## 优先级与分期

| 阶段 | 内容 | 效果 |
|------|------|------|
| **Phase 1** | CollisionOp 加 `idx` + ExtraDataView + gather_then_collapse 扩展 | 框架就绪，现有功能不受影响 |
| **Phase 2** | PhaseFieldDynamics 退役，用 ComposedDynamics 替代 | 减少重复代码，验证统一框架 |
| **Phase 3** | ZcsEquilibrium + ZcsForce + 耦合扩展 | 1000:1 密度比可用 |
| **Phase 4** | GPU 路径适配 | GPU 加速 |

## 验证

1. 现有腔流/渠道流测试回归通过（确保签名扩展不破坏现有功能）
2. 2D 方形液滴 2:1 密度比：方形变形为圆形，φ 守恒
3. 2D 方形液滴 1000:1 密度比：稳定运行不崩溃
4. PhaseFieldDynamics 删除后，相场模拟结果一致
