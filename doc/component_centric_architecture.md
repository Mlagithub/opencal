# 分布中心化多相流架构设计

> 状态：已实现（v4 方案 B）— 2026-06-13 与 `dev/multiphase` 分支同步
> 原则：不考虑向后兼容；所有 Spec 遵循"单一真相源"原则；核心类型去模板化

---

## 1. 设计目标

将 OpenCAL 从"一主多辅"的非对称分布架构演变为**以 LBM 分布函数为第一等公民**的对称架构，原生支持：

- 多组分多相流（油-水、气-液）
- 多物理场耦合（热对流、浓度扩散、化学反应、MHD）
- 模型组合——声明分布与耦合，框架自动装配（消除阶乘爆炸）
- 格子类型由 YAML 配置决定，C++ 侧去模板化

---

## 2. 核心概念

### 2.1 Distribution — 一个演化方程的完整描述

每个 `Distribution` 封装**一组 PDF、关联的宏观量、碰撞算子、力场**。分布之间地位平等，无主次之分。

```
┌──────────────────────────────────────────────────┐
│                  Distribution                     │
│  name: "fluid" | "temperature" | "oil" | …       │
│  lattice_tag: D2Q9 | D3Q19 | D2Q5 | D3Q7 | …    │
│  has_macro_fields: true → MacroView (ρ,ux,uy,uz) │
│  has_force_field:  true → ForceView (Fx,Fy,Fz)   │
│  scalar_views: {"temperature"→ScalarView, …}     │
│  pdf_view_any: std::any (PdfView<L>, guarded)    │
│  dynamics: shared_ptr<IDynamics>                  │
│  tau: 0.8   omega() = 1/tau                       │
└──────────────────────────────────────────────────┘
```

**不设 ComponentKind 枚举。** 能力由字段声明：

| 字段 | 含义 |
|---|---|
| `has_macro_fields` | 需要 MacroView（ρ + 速度） |
| `has_force_field` | 需要 ForceView（体积力） |
| `scalar_views` | 标量视图字典；**key 即字段名，是唯一真相源** |

**组合示例**：

| 物理场景 | has_macro_fields | has_force_field | scalar_views |
|---|---|---|---|
| 等温流体 | ✅ | — | `{}` |
| 多相流体 | ✅ | ✅ | `{}` |
| 温度场 | — | — | `{"temperature"}` |
| MHD 磁场 | — | ✅ | `{"Bx","By","Bz"}` |

**实现文件**：[simulation_assembly.hpp](../include/OpenCAL/pipeline/simulation_assembly.hpp) — `SimulationAssembly::Distribution`。

---

### 2.2 CouplingSpec — 分布间的耦合

```cpp
struct CouplingSpec {
    std::string type;                // "Pseudopotential" | "Boussinesq" | "DragForce" | …
    std::vector<int> sources;        // 力来源分布索引
    std::vector<int> targets;        // 力目标分布索引
    std::map<std::string, ParamValue> params;
};
```

| 类型 | 来源 | 目标 | 语义 | 关键参数 |
|---|---|---|---|---|
| `Pseudopotential` | k 个 fluid 分布 | 相同的 k 个分布 | 组分间/内伪势力 | `G`, `EOS`, `wall_psi` |
| `Boussinesq` | 1 个标量分布 | 1 个 fluid 分布 | 热浮力 | `g_beta`, `T_ref`, `gravity_dir` |
| `DragForce` | 2 个 fluid 分布 | 2 个 fluid 分布 | 组分间拖曳 | `K_drag` |

EOS 类型属于耦合参数，不属于分布。例如 `{"type": "Pseudopotential", "params": {"G": -5.0, "EOS": "CarnahanStarling"}}`。

**实现文件**：[distribution_spec.hpp](../include/OpenCAL/pipeline/distribution_spec.hpp)。

---

### 2.3 声明式模型 — 从"怎么写"到"声明什么"

```cpp
// ThermalConvectionModel 声明：
std::vector<DistributionSpec> distribution_specs() const override {
    return {
        {"fluid",       LatticeTag::D2Q9, true, true,  {},      "BGK",        tau_,  1.0},
        {"temperature", LatticeTag::D2Q5, false, false, {"temperature"},  "ThermalBGK", tau_T_, 0.0},
    };
}
std::vector<CouplingSpec> coupling_specs() const override {
    return {{"Boussinesq", {1}, {0}, {{"g_beta", g_beta_}, {"T_ref", T_ref_}}}};
}
```

**`assemble()` 无需覆盖** — `compile()` 和 `InteractionRegistry` 自动完成全部装配。

**实现文件**：[ThermalConvectionModel](../include/OpenCAL/physics/thermal_convection.hpp)（示例）。

---

## 3. 格子系统：X-macro + 集中分发

### 3.1 格子定义（唯一定义点）

```cpp
// lattice_defs.hpp

#define OPENCAL_FOR_EACH_LATTICE(X)  \
    X(D2Q5,   5,  2)                 \
    X(D2Q9,   9,  2)                 \
    X(D3Q7,   7,  3)                 \
    X(D3Q19, 19,  3)                 \
    X(D3Q27, 27,  3)
```

新增格子类型（如 D3Q15）只需在此加一行。

**实现文件**：[lattice_defs.hpp](../include/OpenCAL/core/lattice_defs.hpp)。✅ 已实现。

---

### 3.2 自动生成

```cpp
// ── LatticeTag enum ──
enum class LatticeTag {
#define LATTICE_ENUM(name, q, d) name,
    OPENCAL_FOR_EACH_LATTICE(LATTICE_ENUM)
#undef LATTICE_ENUM
};

// ── lattice_tag_of ──
template <typename Lattice>
inline constexpr LatticeTag lattice_tag_of = /* specialized per lattice */;

// ── lattice_q, lattice_d ──
inline int lattice_q(LatticeTag tag) { /* switch over OPENCAL_FOR_EACH_LATTICE */ }
inline int lattice_d(LatticeTag tag) { /* switch over OPENCAL_FOR_EACH_LATTICE */ }
```

✅ 已实现。额外提供 `lattice_name(tag)` → `std::string_view` 用于诊断输出。

---

### 3.3 dispatch_by_lattice — 唯一需要 switch 的地方

```cpp
#define DISPATCH_CASE(name, q, d) \
    case LatticeTag::name: f(std::type_identity<core::lattice::name>{}); break;

template <typename F>
void dispatch_by_lattice(LatticeTag tag, F&& f) {
    switch (tag) { OPENCAL_FOR_EACH_LATTICE(DISPATCH_CASE) }
}
#undef DISPATCH_CASE
```

`std::type_identity<L>` 是零开销类型标签。每次调用 `dispatch_by_lattice`，编译器为 5 个 case 各生成一份代码，每份完全内联。

✅ 已实现。

---

### 3.4 LatticeFactory — 集中化的类型创建

```cpp
class LatticeFactory {
public:
    /// 创建 PdfView（需要 dispatch_by_lattice）
    static std::any create_pdf_view(
        LatticeTag tag, FieldStorage& storage,
        Index Nx, Index Ny, Index Nz,
        bool px, bool py, bool pz);

    /// 创建 fluid dynamics（PdfView + MacroView）
    static std::unique_ptr<core::IDynamics> create_fluid_dynamics(
        LatticeTag tag, const std::string& collision_type,
        const std::any& pdf_any, MacroView& macro, core::real_t omega);

    /// 创建 scalar dynamics（PdfView + ScalarView + fluid MacroView）
    static std::unique_ptr<core::IDynamics> create_scalar_dynamics(
        LatticeTag tag, const std::string& collision_type,
        const std::any& pdf_any, ScalarView& scalar,
        const MacroView& fluid_macro, core::real_t omega);
};
```

`compile()` 中的使用缩减为一行：

```cpp
d.pdf_view_any = LatticeFactory::create_pdf_view(ds.lattice, *d.pdf_storage, …);
d.dynamics     = LatticeFactory::create_fluid_dynamics(ds.lattice, …);
```

✅ 已实现。`LatticeFactory` 位于 [lattice_defs.hpp](../include/OpenCAL/core/lattice_defs.hpp) 中（而非独立文件），作为 `opencal::core::LatticeFactory`。

---

## 4. 核心数据结构

### 4.1 DistributionSpec — 纯数据声明

```cpp
struct DistributionSpec {
    std::string name;
    LatticeTag lattice;
    bool has_macro_fields = false;
    bool has_force_field  = false;
    std::vector<std::string> scalar_fields;
    std::string collision_type = "BGK";
    double tau   = 0.8;
    double rho_init = 1.0;
};
```

模型只返回数据，不写工厂函数。PdfView/dynamics 的创建由 `LatticeFactory` 统一处理。

✅ 已实现。位于 [distribution_spec.hpp](../include/OpenCAL/pipeline/distribution_spec.hpp)。

---

### 4.2 SimulationAssembly::Distribution — 运行时状态

```cpp
struct Distribution {
    std::string name;
    LatticeTag lattice_tag;

    // ── 能力 ──────────────────────────────────────────
    bool has_macro_fields;
    bool has_force_field;

    // ── 派生属性（不独立存储）─────────────────────────
    int q() const { return lattice_q(lattice_tag); }
    int d() const { return lattice_d(lattice_tag); }

    // ── 物理参数（tau 是唯一真相源）───────────────────
    core::real_t tau = 0.8;
    core::real_t omega() const { return 1.0 / tau; }
    core::real_t rho_init = 1.0;

    // ── PDF：唯一需要类型擦除的字段 ───────────────────
    std::shared_ptr<FieldStorage> pdf_storage;
    std::any pdf_view_any;                  // PdfView<L>

    template <typename L>
    domain::PdfView<L>& pdf_view() {        // lattice_tag 守卫
        ASSERT(lattice_tag == lattice_tag_of<L>);
        return std::any_cast<domain::PdfView<L>&>(pdf_view_any);
    }

    // ── 宏观量（直接存储，非模板）─────────────────────
    std::shared_ptr<FieldStorage> macro_storage;
    std::optional<MacroView> macro_view;

    // ── 力场（直接存储）───────────────────────────────
    std::shared_ptr<FieldStorage> force_storage;
    std::optional<ForceView> force_view;

    // ── 标量场（key 即字段名，是唯一真相源）──────────
    std::unordered_map<std::string, ScalarView> scalar_views;
    std::vector<std::shared_ptr<FieldStorage>> scalar_storages;  // owning storage

    // ── 碰撞 ──────────────────────────────────────────
    std::shared_ptr<core::IDynamics> dynamics;
};
```

> `MacroView`、`ForceView`、`ScalarView` 不依赖格子模板参数，**不需要 `std::any`**，直接存储。

✅ 已实现。位于 [simulation_assembly.hpp](../include/OpenCAL/pipeline/simulation_assembly.hpp)。实现细节差异：
- `pdf_view<L>()` 使用 `ASSERT_ENSURE`（而不是 bare `ASSERT`）以确保类型安全
- 新增 `scalar_storages` 向量保持 `FieldStorage` 所有权

---

### 4.3 SimulationAssembly — 编译结果

```cpp
struct SimulationAssembly {
    std::vector<Distribution> distributions;  // 平等，无主次

    Distribution* find(std::string_view name);

    // 全局共用
    std::shared_ptr<FlagField> flag_field;
    std::shared_ptr<IndexLists> index_lists;
    std::unique_ptr<Scheduler> scheduler;

    // 混合速度（惰性分配，仅多流体组分时启用）
    std::shared_ptr<FieldStorage> mixture_velocity_storage;
    std::optional<MacroView> mixture_velocity;

    // Material, timer, convergence
    std::vector<int16_t> material_ids;
    MaterialTable material_table;
    SimulationTimer timer;
    std::shared_ptr<ConvergenceMonitor> conv_monitor_;
    std::shared_ptr<StatisticsConvergenceMonitor> stats_conv_monitor_;

    // 便利查询
    bool has_converged() const;
    bool has_diverged() const;
    core::real_t residual() const;
    core::real_t stats_relative_std() const;
    int fluid_count() const;
};
```

✅ 已实现。

---

### 4.4 Scheduler 多力场

```cpp
class Scheduler {
    std::vector<ForceView> force_fields_;
public:
    void add_force_field(ForceView ff) { force_fields_.push_back(ff); }
    // execute_step(): 先遍历清空所有 ForceView，再执行 Phase A/B/C
};
```

✅ 已实现。

---

### 4.5 InteractionRegistry — 耦合装配

```cpp
class InteractionRegistry {
public:
    void apply(SimulationAssembly& sim,
               const std::vector<CouplingSpec>& couplings);

private:
    void register_pseudopotential(SimulationAssembly&, const CouplingSpec&);
    void register_boussinesq      (SimulationAssembly&, const CouplingSpec&);
};
```

未来新增耦合类型只需扩展此类，不碰 `compile()`。

✅ 已实现。位于 [interaction_registry.hpp](../include/OpenCAL/pipeline/interaction_registry.hpp) + [interaction_registry.cpp](../src/pipeline/interaction_registry.cpp)。

---

## 5. IPhysicsModel 接口（去模板化）

```cpp
class IPhysicsModel {
public:
    virtual ~IPhysicsModel() = default;

    // ── 元数据 ──────────────────────────────────────────
    virtual std::string_view name() const = 0;
    virtual std::string_view description() const = 0;
    virtual std::vector<int> supported_dimensions() const { return {2, 3}; }

    // ── 配置 ────────────────────────────────────────────
    virtual void configure(cfg::View full_config) = 0;
    virtual PhysicsSpec derive_physics(const GridSpec& grid) const = 0;

    // ── 声明 ────────────────────────────────────────────
    virtual std::vector<DistributionSpec> distribution_specs() const = 0;
    virtual std::vector<CouplingSpec> coupling_specs() const { return {}; }

    // ── 初始化 ──────────────────────────────────────────
    virtual void init_fields(
        SimulationAssembly& sim,
        const SimulationSpec& spec,
        const std::vector<ZoneDescriptor>& zones,
        const DistanceField* sdf = nullptr) const = 0;

    // ── 逃生舱 ──────────────────────────────────────────
    virtual void assemble(
        SimulationAssembly& sim,
        const SimulationSpec& spec) const {}
};
```

无模板参数。模型通过 `DistributionSpec` 声明自己需要什么格子类型。编译期格子知识在**具体模型实现类内部**（仍为模板化），通过 `LatticeFactory` 和 `dispatch_by_lattice` 在运行时恢复。

✅ 已实现。位于 [physics/IPhysicsModel.hpp](../include/OpenCAL/physics/IPhysicsModel.hpp)。与原始设计的差异：
- 新增 `set_L0(double)` 方法（允许框架在自动检测特征长度后通知模型）
- `configure()` 接收完整的 `cfg::View`（含 Physics 和 Materials section），而非仅限于 Physics

---

## 6. ModelRegistry — 模型工厂

```cpp
class ModelRegistry {
public:
    using Creator = std::function<std::unique_ptr<IPhysicsModel>(cfg::View)>;

    static ModelRegistry& instance();

    void regist(const std::string& model_name, LatticeTag tag, Creator creator);

    std::unique_ptr<IPhysicsModel> create(
        const std::string& model_name, cfg::View full_config) const;

    std::vector<std::string> model_names() const;

private:
    std::unordered_map<std::string,
        std::unordered_map<LatticeTag, Creator>> registry_;
};
```

✅ 已实现。位于 [model_registry.hpp](../include/OpenCAL/core/model_registry.hpp) + [model_registry.cpp](../src/core/model_registry.cpp)。

### detect_lattice

```cpp
LatticeTag detect_lattice(cfg::View root_view);
```

1. 显式指定 `Physics.Lattice`（如 "D3Q19"）
2. 从 Zones AABB 推断维数，选默认格子（3D → D3Q19，2D → D2Q9）

✅ 已实现。

### 模型注册

```cpp
// isothermal_flow.hpp
static const ModelRegistrar<IsothermalFlowModel<core::lattice::D2Q9>>
    _reg_iso_d2q9{ "IsothermalFlow", LatticeTag::D2Q9 };
static const ModelRegistrar<IsothermalFlowModel<core::lattice::D3Q19>>
    _reg_iso_d3q19{ "IsothermalFlow", LatticeTag::D3Q19 };
```

✅ 已实现。`ModelRegistrar<ImplType>` 位于 [model_registry.hpp](../include/OpenCAL/core/model_registry.hpp)。与原始设计差异：使用独立的 `ModelRegistrar` 模板类（而非内联 lambda 静态变量模式），`configure()` 在构造函数 lambda 中调用（而非显式模板实例化）。

---

## 7. Simulation 与 compile()

### 7.1 Simulation（去模板化）

```cpp
class Simulation {
public:
    static Simulation from_yaml(cfg::View root_view,
                                 const std::string& name,
                                 const std::string& output_dir = ".");

    SimulationSpec& spec();
    const SimulationSpec& spec() const;
    void run();

private:
    SimulationAssembly compile();
    SimulationSpec spec_;
    std::string output_dir_;
    std::optional<cfg::View> root_view_;
    std::unique_ptr<IPhysicsModel> model_;
};
```

用户侧：

```cpp
auto sim = Simulation::from_yaml(params.view(), "bubble_rise", args.output_dir());
sim.run();
```

格子类型完全由 YAML 配置决定。用户不需要在 C++ 中声明格子类型。

✅ 已实现。位于 [simulation.hpp](../include/OpenCAL/pipeline/simulation.hpp) + [simulation.cpp](../src/pipeline/simulation.cpp)。

---

### 7.2 compile() 流程

```cpp
SimulationAssembly Simulation::compile() {
    // 1. 几何预处理（PreprocessingPipeline）
    //    └─ Voxelizer → FlagField + IndexLists

    // 2. 材料系统（MaterialTable + material_ids）

    // 3. 按 DistributionSpec 分配存储
    //    └─ LatticeFactory::create_pdf_view / create_fluid_dynamics / create_scalar_dynamics

    // 4. 模型初始化 PDF 场
    //    └─ model_->init_fields(sim, spec, prep.zones)

    // 5. 构建 inner/outer 节点列表（按首分布格子类型）

    // 6. 创建碰撞 Sweep
    //    └─ BackendDynamicsSweep<CpuSerial|CpuOmp> + inner/outer 分离

    // 7. 注入全局体力

    // 8. 应用耦合（InteractionRegistry）
    //    └─ ir.apply(sim, model_->coupling_specs())

    // 9. 混合速度（惰性分配，≥2 流体分布时）

    // 10. 创建边界 Sweep（ComponentFactory<IBoundaryProcessor>）

    // 11. 创建 Observer（ComponentFactory<IObserver>）

    // 12. 收敛检测（Absolute / Trend / Statistics）

    // 13. 诊断面板输出

    // 14. 逃生舱：model_->assemble(sim, spec)
}
```

✅ 已实现，流程与设计一致。位于 [simulation.cpp](../src/pipeline/simulation.cpp) 的 `Simulation::compile()`。

---

### 7.3 热路径：完全等同原始实现

```
Scheduler::execute_step()
  → BackendDynamicsSweep<CpuOmp>::execute()
    → dynamics_.collide_one(idx, parity)     // virtual call
      → BgkDynamics<D3Q19>::collide_one()    // 编译期内联：Q, c[i][d], w[i] 是常量
```

**零额外开销。** 碰撞核与模板化方案完全一致。方案 B 的额外工作（`any_cast`、`dispatch_by_lattice`）只在 `compile()` 的冷路径上（< 5 次/分布）。

---

## 8. 模型清单

### 8.1 已实现模型

| 模型名 | 类 | 文件 | 格子 | 分布数 |
|--------|-----|------|------|--------|
| **IsothermalFlow** | `IsothermalFlowModel<L>` | [isothermal_flow.hpp](../include/OpenCAL/physics/isothermal_flow.hpp) | D2Q9, D3Q19 | 1 (fluid) |
| **Pseudopotential** | `PseudopotentialModel<L>` | [pseudopotential.hpp](../include/OpenCAL/physics/pseudopotential.hpp) | D2Q9, D3Q19, D3Q27 | 1 (fluid, 自耦合) |
| **ThermalConvection** | `ThermalConvectionModel<FL,TL>` | [thermal_convection.hpp](../include/OpenCAL/physics/thermal_convection.hpp) | D2Q9+D2Q5 | 2 (fluid+temp) |

### 8.2 PseudopotentialModel

- 分布声明：1 个 fluid（`has_macro_fields=true`, `has_force_field=true`）
- 耦合：Pseudopotential 自耦合（source={0}, target={0}）
- EOS：`eos.hpp` 提供 4 种（ShanChen、CarnahanStarling、VanDerWaals、PengRobinson）
- 密度初始化：支持 Materials section 自动检测密度范围，Laplacian 平滑界面
- wall_psi：Physics 显式值 > 自动从密度极值计算
- 动力学：`PseudopotentialDynamics<L, EOS>` 包装 BGK，通过 pre_collision_hook 施加伪势力

### 8.3 ThermalConvectionModel

- 分布声明：2 个（fluid D2Q9 + temperature D2Q5）
- 耦合：Boussinesq（source={1}, target={0}）
- 温度壁面：通过 `assemble()` 逃生舱注册 `MaterialTemperatureWallSweep` 到 Phase C
- 热参数自动推导：从 Ra, Pr, H_lb 计算 g_beta

---

## 9. 类型擦除决策

采用 `std::any` + `LatticeTag` 守卫（方案 B）：

```cpp
template <typename L>
domain::PdfView<L>& Distribution::pdf_view() {
    ASSERT_ENSURE(lattice_tag == lattice_tag_of<L>, InvalidArgument, "lattice",
        "Distribution '" + name + "': lattice mismatch");
    return std::any_cast<domain::PdfView<L>&>(pdf_view_any);
}
```

| 考量 | 结论 |
|---|---|
| `PdfView<L>` 是唯一需要擦除的类型 | `MacroView`、`ForceView`、`ScalarView` 与格子类型无关 |
| any_cast 开销 | 仅在 `init_fields()`/`assemble()` 冷路径调用，< 5 次/分布 |
| 热路径 | `BgkDynamics<L>::collide_one()` — 完全编译期内联，零开销 |
| `static_cast<void*>`（旧方案） | UB 风险，已弃用 |
| `std::variant<5 types>` | 栈占用大，需 visit，已弃用 |

✅ 已实施。

---

## 10. 混合速度

仅当存在 ≥2 个 `has_macro_fields` 分布时分配 `mixture_velocity`。单流体时标量分布直接引用 `distributions[0].macro_view`。

✅ 已实现（`SimulationAssembly::fluid_count() >= 2` 判定）。

---

## 11. 模板参数决策

核心类型全部去模板化——`IPhysicsModel`、`Simulation`、`SimulationAssembly` 均无模板参数。

| 类型 | 模板参数 | 理由 |
|---|---|---|
| `IPhysicsModel` | 无 | 模型声明所有分布，格子类型多样性由 `DistributionSpec` 承载 |
| `Simulation` | 无 | 格子类型由 YAML 配置决定，非 C++ 编译期决定 |
| `SimulationAssembly` | 无 | 所有分布平等，无 "primary" 概念 |
| 具体模型类 (内部) | 仍模板化 | 编译期格子知识完整保留，用于 `init_fields()` 和热路径 |

✅ 已实施。

---

## 12. 支撑基础设施

以下基础设施在方案 B 的实施过程中新增，超出原始设计文档范围：

### 12.1 ComponentFactory + ComponentRegistrar

[component_factory.hpp](../include/OpenCAL/core/component_factory.hpp)：泛型组件注册基础设施。

- `ComponentFactory<AbstractType, Args...>`：单例工厂，`regist(name, creator)` + `create(name, args...)`
- `ComponentRegistrar<AbstractType, ImplType, Args...>`：静态注册器，构造即注册
- `OPENCAL_REGISTER(Base, Impl, Lat, ArgsTuple, RegName, suffix)`：消除多格子变体的样板代码
- `OPENCAL_REGISTER_PLAIN(Base, Impl, ArgsTuple, RegName, suffix)`：非模板类型注册

所有 IDynamics、IBoundaryProcessor、IObserver 的子类型通过此设施自动注册。

### 12.2 ConfigWeave 工具层

[config_utils.hpp](../include/OpenCAL/core/config_utils.hpp)：泛型配置值提取。

- `get_val_or<T>(view, path, default)`：类型安全提取 + 默认值
- `get_opt<T>(view, path)`：可选值提取
- `get_vec_or<T,N>(view, path, default)`：数组提取
- 自动处理 yaml-cpp 中 `1.0` 被解析为 int64 的歧义（double/float 提取时先尝试 double，其次 int64 提升）

### 12.3 预处理提取

| 文件 | 原位置 | 说明 |
|------|--------|------|
| `grid_from_zones.hpp/cpp` | `simulation.hpp` | `compute_grid()` + `detect_L0_from_zones()` |
| `zone_flag_mapping.hpp` | `simulation.hpp` | `boundary_kind` → `NodeFlag` 单一映射表 |

### 12.4 数据结构拆分

`simulation.hpp` 中的数据结构已拆分为独立头文件：

| 文件 | 内容 |
|------|------|
| `grid_spec.hpp` | GridSpec（Nx/Ny/Nz、domain_min、dx、周期标志） |
| `physics_spec.hpp` | PhysicsSpec（tau、omega、body_force、need_force_field） |
| `material_spec.hpp` | Material + MaterialTable（命名物性包） |
| `distribution_spec.hpp` | DistributionSpec + CouplingSpec + ParamValue |
| `simulation_assembly.hpp` | SimulationAssembly + Distribution |

### 12.5 StatisticsConvergenceMonitor

[statistics_convergence_monitor.hpp](../include/OpenCAL/pipeline/statistics_convergence_monitor.hpp)：基于统计平稳性的收敛检测器（OpenLB ValueTracer 模式）。

- 滑动窗口内追踪总动能 E 的相对标准差 σ(E)/Ē
- 收敛准则：σ/Ē < tolerance
- 天然区分平稳信号和振荡信号，优于逐点比较

---

## 13. 实施状态总结

| 设计元素 | 状态 | 备注 |
|----------|------|------|
| `OPENCAL_FOR_EACH_LATTICE` X-macro | ✅ | [lattice_defs.hpp](../include/OpenCAL/core/lattice_defs.hpp) |
| `LatticeTag` 枚举 | ✅ | 同上 |
| `dispatch_by_lattice` | ✅ | 同上 |
| `LatticeFactory` | ✅ | 同上（作为 `opencal::core::LatticeFactory`） |
| `DistributionSpec` / `CouplingSpec` | ✅ | [distribution_spec.hpp](../include/OpenCAL/pipeline/distribution_spec.hpp) |
| `SimulationAssembly::Distribution` | ✅ | [simulation_assembly.hpp](../include/OpenCAL/pipeline/simulation_assembly.hpp) |
| `SimulationAssembly` | ✅ | 同上 |
| `IPhysicsModel`（去模板化） | ✅ | [physics/IPhysicsModel.hpp](../include/OpenCAL/physics/IPhysicsModel.hpp) |
| `ModelRegistry` + `ModelRegistrar` | ✅ | [model_registry.hpp](../include/OpenCAL/core/model_registry.hpp) |
| `InteractionRegistry` | ✅ | [interaction_registry.hpp](../include/OpenCAL/pipeline/interaction_registry.hpp) |
| `Simulation`（去模板化） | ✅ | [simulation.hpp](../include/OpenCAL/pipeline/simulation.hpp) |
| `compile()` | ✅ | [simulation.cpp](../src/pipeline/simulation.cpp) |
| IsothermalFlowModel | ✅ | `D2Q9`, `D3Q19` |
| PseudopotentialModel | ✅ | `D2Q9`, `D3Q19`, `D3Q27` |
| ThermalConvectionModel | ✅ | `D2Q9+D2Q5` |
| Scheduler 多力场 | ✅ | `std::vector<ForceView>` |
| 混合速度（惰性分配） | ✅ | `SimulationAssembly::fluid_count() >= 2` |
| YAML 驱动示例 | ✅ | 9 个案例共用一个 `main.cpp` |
| TwoComponentModel | ❌ 待实现 | 设计见第 8.5 节原始设计 |
| DragForce 耦合 | ❌ 待实现 | `InteractionRegistry` 预留 |
| Free Energy 多相流 | ❌ 待实现 | `dynamics/multiphase/free_energy/` 预留 |
| Color-Gradient 多相流 | ❌ 待实现 | `dynamics/multiphase/color_gradient/` 预留 |
| Species 传输 | ❌ 待实现 | `dynamics/multi_distribution/species/` 预留 |
| Passive Scalar | ❌ 待实现 | `dynamics/multi_distribution/passive_scalar/` 预留 |

---

## 14. 与原始设计的关键差异

| 方面 | 原始设计 | 实际实现 | 原因 |
|------|----------|----------|------|
| `configure()` 参数 | `cfg::View physics_view` | `cfg::View full_config` | 模型需要读取 Materials section 做密度/温度自动检测 |
| LatticeFactory 位置 | 独立文件 | 内嵌于 `lattice_defs.hpp` | 避免额外文件；与 X-macro 系统紧密耦合 |
| 模型注册 | 内联 lambda + 显式模板实例化 | `ModelRegistrar<ImplType>` 模板类 | 更简洁的一行注册；统一模式 |
| pdf_view 守卫 | `ASSERT(...)` | `ASSERT_ENSURE(...)` | 与 assertor 框架一致的类型化异常 |
| DragForce / TwoComponent | 设计中 | 未实现 | 优先实现单组分模型 |
| `init_fields` 签名 | `const SimulationSpec&` | `const SimulationSpec&` + `const vector<ZoneDescriptor>&` | 模型需要 Zone 元数据做初始化 |
| Material 系统 | 未在原始设计中 | [material_spec.hpp](../include/OpenCAL/pipeline/material_spec.hpp) | 物性按材料组织，支持多物理场 |
| StatisticsConvergenceMonitor | 未在原始设计中 | 独立实现 | 比逐点比较更适合湍流和周期流 |
| `grid_from_zones` | 在 simulation.hpp | 独立模块 | 关注点分离 |
| `zone_flag_mapping` | 在 simulation.hpp | 独立模块 | 单一映射表，多处复用 |

---

*（本文档描述分布中心化架构的设计与实施状态。未实现的功能保留原始设计方案，待后续迭代。）*
