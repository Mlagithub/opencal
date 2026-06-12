# 分布中心化多相流架构设计

> 状态：草案 v4 — 方案 B 终稿
> 原则：不考虑向后兼容；所有 Spec 遵循"单一真相源"原则；所有核心类型去模板化

---

## 1. 设计目标

将 OpenCAL++ 从"一主多辅"的非对称分布架构演变为**以 LBM 分布函数为第一等公民**的对称架构，原生支持：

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
│  scalar_views: {"T"→ScalarView, …}               │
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

### 2.3 声明式模型 — 从"怎么写"到"声明什么"

```cpp
// ThermalConvectionModel 声明：
std::vector<DistributionSpec> distribution_specs() const override {
    return {
        {"fluid",       LatticeTag::D2Q9, true, true,  {},      "BGK",        tau_,  1.0},
        {"temperature", LatticeTag::D2Q5, false, false, {"T"},  "ThermalBGK", tau_T_, 0.0},
    };
}
std::vector<CouplingSpec> coupling_specs() const override {
    return {{"Boussinesq", {1}, {0}, {{"g_beta", g_beta_}, {"T_ref", T_ref_}}}};
}
```

**`assemble()` 无需覆盖** — `compile()` 和 `InteractionRegistry` 自动完成全部装配。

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

### 3.2 自动生成

```cpp
// ── LatticeTag enum ──
enum class LatticeTag {
#define LATTICE_ENUM(name, q, d) name,
    OPENCAL_FOR_EACH_LATTICE(LATTICE_ENUM)
#undef LATTICE_ENUM
};

// ── lattice_tag_of ──
#define LATTICE_TAG_OF(name, q, d)              \
    template <> inline constexpr LatticeTag     \
    lattice_tag_of<core::lattice::name> = LatticeTag::name;
OPENCAL_FOR_EACH_LATTICE(LATTICE_TAG_OF)
#undef LATTICE_TAG_OF

// ── lattice_q, lattice_d ──
#define LATTICE_Q(name, q, d) case LatticeTag::name: return q;
#define LATTICE_D(name, q, d) case LatticeTag::name: return d;

inline int lattice_q(LatticeTag tag) {
    switch (tag) { OPENCAL_FOR_EACH_LATTICE(LATTICE_Q) }
    return 0;
}
inline int lattice_d(LatticeTag tag) {
    switch (tag) { OPENCAL_FOR_EACH_LATTICE(LATTICE_D) }
    return 0;
}
```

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

### 3.4 LatticeFactory — 集中化的类型创建

```cpp
class LatticeFactory {
public:
    /// 创建 PdfView（需要 dispatch_by_lattice）
    static std::any create_pdf_view(
        LatticeTag tag, FieldStorage& storage,
        Index Nx, Index Ny, Index Nz,
        bool px, bool py, bool pz)
    {
        std::any result;
        dispatch_by_lattice(tag, [&](auto lat) {
            using L = typename decltype(lat)::type;
            result = std::make_any<PdfView<L>>(storage, Nx, Ny, Nz, px, py, pz);
        });
        return result;
    }

    /// 创建 fluid dynamics（PdfView + MacroView）
    static std::unique_ptr<core::IDynamics> create_fluid_dynamics(
        LatticeTag tag, const std::string& collision_type,
        const std::any& pdf_any, MacroView& macro,
        core::real_t omega)
    {
        std::unique_ptr<core::IDynamics> result;
        dispatch_by_lattice(tag, [&](auto lat) {
            using L = typename decltype(lat)::type;
            auto& pdf = std::any_cast<PdfView<L>&>(pdf_any);
            result = ComponentFactory<IDynamics, PdfView<L>&, MacroView&, real_t>
                ::instance().create(collision_type, pdf, macro, omega);
        });
        return result;
    }

    /// 创建 scalar dynamics（PdfView + ScalarView + fluid MacroView）
    static std::unique_ptr<core::IDynamics> create_scalar_dynamics(
        LatticeTag tag, const std::string& collision_type,
        const std::any& pdf_any, ScalarView& scalar,
        const MacroView& fluid_macro, core::real_t omega)
    {
        std::unique_ptr<core::IDynamics> result;
        dispatch_by_lattice(tag, [&](auto lat) {
            using L = typename decltype(lat)::type;
            auto& pdf = std::any_cast<PdfView<L>&>(pdf_any);
            result = ComponentFactory<IDynamics, PdfView<L>&, ScalarView&,
                                      const MacroView&, real_t>
                ::instance().create(collision_type, pdf, scalar, fluid_macro, omega);
        });
        return result;
    }
};
```

`compile()` 中的使用缩减为一行：

```cpp
d.pdf_view_any = LatticeFactory::create_pdf_view(ds.lattice, *d.pdf_storage, …);
d.dynamics     = LatticeFactory::create_fluid_dynamics(ds.lattice, …);
```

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

### 4.2 UntypedSimulationAssembly::Distribution — 运行时状态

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

    // ── 碰撞 ──────────────────────────────────────────
    std::shared_ptr<core::IDynamics> dynamics;
};
```

> `MacroView`、`ForceView`、`ScalarView` 不依赖格子模板参数，**不需要 `std::any`**，直接存储。

### 4.3 UntypedSimulationAssembly — 编译结果

```cpp
struct UntypedSimulationAssembly {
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
};
```

### 4.4 Scheduler 多力场

```cpp
class Scheduler {
    std::vector<ForceView> force_fields_;
public:
    void add_force_field(ForceView ff) { force_fields_.push_back(ff); }
    // execute_step(): 先遍历清空所有 ForceView，再执行 Phase A/B/C
};
```

### 4.5 InteractionRegistry — 耦合装配

```cpp
class InteractionRegistry {
public:
    void apply(UntypedSimulationAssembly& sim,
               const std::vector<CouplingSpec>& couplings);

private:
    void register_pseudopotential(UntypedSimulationAssembly&, const CouplingSpec&);
    void register_boussinesq      (UntypedSimulationAssembly&, const CouplingSpec&);
};
```

未来新增耦合类型只需扩展此类，不碰 `compile()`。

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
    virtual void configure(cfg::View physics_view) = 0;
    virtual PhysicsSpec derive_physics(const GridSpec& grid) const = 0;

    // ── 声明 ────────────────────────────────────────────
    virtual std::vector<DistributionSpec> distribution_specs() const = 0;
    virtual std::vector<CouplingSpec> coupling_specs() const { return {}; }

    // ── 初始化 ──────────────────────────────────────────
    virtual void init_fields(
        UntypedSimulationAssembly& sim,
        const SimulationSpec& spec,
        const std::vector<ZoneDescriptor>& zones,
        const DistanceField* sdf = nullptr) const = 0;

    // ── 逃生舱 ──────────────────────────────────────────
    virtual void assemble(
        UntypedSimulationAssembly& sim,
        const SimulationSpec& spec) const {}
};
```

无模板参数。模型通过 `DistributionSpec` 声明自己需要什么格子类型。编译期格子知识在**具体模型实现类内部**（仍为模板化），通过 `LatticeFactory` 和 `dispatch_by_lattice` 在运行时恢复。

---

## 6. ModelRegistry — 模型工厂

```cpp
class ModelRegistry {
public:
    using Creator = std::function<std::unique_ptr<IPhysicsModel>(cfg::View)>;

    static ModelRegistry& instance() {
        static ModelRegistry reg;
        return reg;
    }

    void regist(const std::string& model_name, LatticeTag tag, Creator creator) {
        registry_[model_name][tag] = std::move(creator);
    }

    std::unique_ptr<IPhysicsModel> create(
        const std::string& model_name, cfg::View config) const
    {
        LatticeTag tag = detect_lattice(config);  // YAML → LatticeTag
        auto it_model = registry_.find(model_name);
        if (it_model == registry_.end()) return nullptr;
        auto it_lat = it_model->second.find(tag);
        if (it_lat == it_model->second.end()) return nullptr;
        return it_lat->second(config);
    }

private:
    std::unordered_map<std::string,
        std::unordered_map<LatticeTag, Creator>> registry_;
};

// ── detect_lattice ──
inline LatticeTag detect_lattice(cfg::View root_view) {
    // 1. 显式指定
    if (auto* lt = root_view.lookup("Physics.Lattice")) {
        std::string s = lt->as_string();
        if (s == "D2Q9")  return LatticeTag::D2Q9;
        if (s == "D3Q19") return LatticeTag::D3Q19;
        if (s == "D3Q27") return LatticeTag::D3Q27;
    }
    // 2. 从 Zones AABB 推断维数，选默认格子
    auto zones = root_view.subobj("Zones");
    if (zones) {
        auto [vmin, vmax] = compute_aabb(*zones);
        if ((vmax[2] - vmin[2]) > 1e-6f)
            return LatticeTag::D3Q19;   // 3D 默认
    }
    return LatticeTag::D2Q9;            // 2D 默认
}
```

### 模型注册

```cpp
// pseudopotential_model.cpp
template <typename L>
inline static const bool _reg = [] {
    if constexpr (L::D >= 2 && L::D <= 3 && L::Q >= 9) {
        ModelRegistry::instance().regist("Pseudopotential",
            lattice_tag_of<L>,
            [](cfg::View v) -> std::unique_ptr<IPhysicsModel> {
                auto m = std::make_unique<PseudopotentialModel<L>>();
                m->configure(v);
                return m;
            });
    }
    return true;
}();

template const bool _reg<D2Q9>;    // 2D
template const bool _reg<D3Q19>;   // 3D 标准
template const bool _reg<D3Q27>;   // 3D 高精度
```

双格子模型（如 `ThermalConvectionModel<FL, TL>`）：

```cpp
template const bool _reg<D2Q9, D2Q5>;  // 2D: 流体 D2Q9 + 温度 D2Q5
```

---

## 7. Simulation 与 compile()

### 7.1 Simulation（去模板化）

```cpp
class Simulation {
public:
    static Simulation from_yaml(cfg::View root_view,
                                 const std::string& name,
                                 const std::string& output_dir = ".");

    SimulationSpec& spec() { return spec_; }
    const SimulationSpec& spec() const { return spec_; }
    void run();

private:
    UntypedSimulationAssembly compile();
    SimulationSpec spec_;
    std::string output_dir_;
    cfg::View root_view_;
    std::unique_ptr<IPhysicsModel> model_;
};
```

用户侧：

```cpp
auto sim = Simulation::from_yaml(params.view(), "bubble_rise", args.output_dir());
sim.run();
```

格子类型完全由 YAML 配置决定。用户不需要在 C++ 中声明格子类型。

### 7.2 compile() 流程

```cpp
UntypedSimulationAssembly Simulation::compile() {
    auto& s = spec_;
    auto num_nodes = s.grid.num_nodes();

    // … preprocessing, zones, materials (unchanged) …

    UntypedSimulationAssembly sim;
    // set up flag_field, index_lists, scheduler, material…

    // ═══ 1. 根据模型声明分配存储 ═══
    auto dist_specs = model_->distribution_specs();
    for (auto& ds : dist_specs) {
        auto& d = sim.distributions.emplace_back();
        d.name             = ds.name;
        d.lattice_tag      = ds.lattice;
        d.has_macro_fields = ds.has_macro_fields;
        d.has_force_field  = ds.has_force_field;
        d.tau   = ds.tau;
        d.rho_init = ds.rho_init;

        d.pdf_storage = std::make_shared<FieldStorage>(num_nodes, 2 * d.q());

        // 集中工厂 — 一行
        d.pdf_view_any = LatticeFactory::create_pdf_view(
            ds.lattice, *d.pdf_storage,
            s.grid.Nx, s.grid.Ny, s.grid.Nz,
            s.grid.per_x, s.grid.per_y, s.grid.per_z);

        if (ds.has_macro_fields) {
            d.macro_storage = std::make_shared<FieldStorage>(num_nodes, 4);
            d.macro_view.emplace(*d.macro_storage,
                s.grid.Nx, s.grid.Ny, s.grid.Nz,
                s.grid.per_x, s.grid.per_y, s.grid.per_z);
        }
        if (ds.has_force_field) {
            d.force_storage = std::make_shared<FieldStorage>(num_nodes, 3);
            d.force_view.emplace(*d.force_storage, …);
            sim.scheduler->add_force_field(*d.force_view);
        }
        for (auto& sf : ds.scalar_fields) {
            auto st = std::make_shared<FieldStorage>(num_nodes, 1);
            d.scalar_views.emplace(sf, ScalarView(*st, …));
        }
    }

    // ═══ 2. 模型初始化 PDF ═══
    model_->init_fields(sim, s, prep.zones, nullptr);
    // 模型内部通过 d.pdf_view<L>() 恢复 typed view（冷路径，< 5 次）

    // ═══ 3. 创建碰撞扫描 ═══
    for (int i = 0; i < sim.distributions.size(); ++i) {
        auto& d = sim.distributions[i];
        if (!d.has_macro_fields) continue;

        if (!d.dynamics)
            d.dynamics = LatticeFactory::create_fluid_dynamics(
                d.lattice_tag, dist_specs[i].collision_type,
                d.pdf_view_any, *d.macro_view, d.omega());

        dispatch_by_lattice(d.lattice_tag, [&](auto lat) {
            using L = typename decltype(lat)::type;
            auto make_sw = [&](auto& dyn, auto span) {
                if (s.execution.backend == Backend::CpuOmp)
                    return std::make_shared<BackendDynamicsSweep<CpuOmp>>(dyn, span);
                return std::make_shared<BackendDynamicsSweep<CpuSerial>>(dyn, span);
            };
            auto inner = idx_lists.inner_nodes();
            auto outer = idx_lists.outer_nodes();
            if (!inner.empty())
                sim.scheduler->add_inner_collision(make_sw(*d.dynamics, inner));
            if (!outer.empty())
                sim.scheduler->add_outer_collision(make_sw(*d.dynamics, outer));
        });
    }

    // ═══ 4. 交互 ═══
    InteractionRegistry ir;
    ir.apply(sim, model_->coupling_specs());

    // ═══ 5. 混合速度（≥2 个 has_macro_fields 分布时启用）═══
    int n_fluid = std::count_if(sim.distributions.begin(),
        sim.distributions.end(),
        [](auto& d) { return d.has_macro_fields; });
    if (n_fluid >= 2) {
        sim.mixture_velocity_storage = std::make_shared<FieldStorage>(num_nodes, 4);
        sim.mixture_velocity.emplace(*sim.mixture_velocity_storage, …);
        // 注册 MixtureVelocitySweep 到 Phase A 最前面
    }

    // 6. 边界、observers（不变）
    // 7. 逃生舱
    model_->assemble(sim, s);

    return sim;
}
```

### 7.3 热路径：完全等同当前代码

```
Scheduler::execute_step()
  → BackendDynamicsSweep<CpuOmp>::execute()
    → dynamics_.collide_one(idx, parity)     // virtual call
      → BgkDynamics<D3Q19>::collide_one()    // 编译期内联：Q, c[i][d], w[i] 是常量
```

**零额外开销。** 碰撞核与方案 A 完全一致。方案 B 的额外工作只在 `compile()` 的冷路径上。

---

## 8. 模型迁移

### 8.1 命名对照

| 旧名 | 新名 |
|---|---|
| `ShanChenMultiphaseModel` | `PseudopotentialModel` |
| `ShanChenDynamics` | `PseudopotentialDynamics` |
| `BoussinesqThermalModel` | `ThermalConvectionModel` |
| `IsothermalFlowModel` | 暂保留 |

### 8.2 PseudopotentialModel

```cpp
template <typename Lattice>
class PseudopotentialModel : public IPhysicsModel {
public:
    std::string_view name() const override { return "Pseudopotential"; }
    std::string_view description() const override { return "Pseudopotential multiphase flow"; }

    std::vector<DistributionSpec> distribution_specs() const override {
        return {{"fluid", lattice_tag_of<Lattice>, true, true, {}, "BGK", tau_, rho_vapor_}};
    }
    std::vector<CouplingSpec> coupling_specs() const override {
        return {{"Pseudopotential", {0}, {0}, {
            {"G", G_}, {"gravity", gravity_}, {"wall_psi", wall_psi_},
            {"EOS", eos_type_}, {"rho_l", rho_liquid_}, {"rho_v", rho_vapor_}
        }}};
    }

    void init_fields(UntypedSimulationAssembly& sim, …) const override {
        auto& d = sim.distributions[0];
        auto& pdf = d.pdf_view<Lattice>();     // any_cast + ASSERT, 冷路径
        auto& macro = *d.macro_view;            // 直接访问
        // … 标准初始化循环 …
    }
    // assemble() — 无需覆盖
};
```

### 8.3 ThermalConvectionModel

```cpp
template <typename FL, typename TL>
class ThermalConvectionModel : public IPhysicsModel {
public:
    std::string_view name() const override { return "ThermalConvection"; }

    std::vector<DistributionSpec> distribution_specs() const override {
        return {
            {"fluid",       lattice_tag_of<FL>, true, true,  {},      "BGK",        tau_,  1.0},
            {"temperature", lattice_tag_of<TL>, false, false, {"T"},  "ThermalBGK", tau_T_, 0.0},
        };
    }
    std::vector<CouplingSpec> coupling_specs() const override {
        return {{"Boussinesq", {1}, {0}, {{"g_beta", g_beta_}, {"T_ref", T_ref_}}}};
    }

    void init_fields(UntypedSimulationAssembly& sim, …) const override {
        auto& fluid   = sim.distributions[0];
        auto& thermal = sim.distributions[1];
        auto& pdf_f = fluid.pdf_view<FL>();
        auto& pdf_t = thermal.pdf_view<TL>();
        // … 双分布初始化 …
    }
};
```

### 8.4 新模型：PseudopotentialThermalModel

声明 2 分布 + 2 耦合，**零装配代码**：

```cpp
distribution_specs() → [
    {"fluid",       D2Q9, true, true,  {},   "BGK"},
    {"temperature", D2Q5, false, false, {"T"}, "ThermalBGK"},
]
coupling_specs() → [
    {"Pseudopotential", {0}, {0}, {…}},
    {"Boussinesq",      {1}, {0}, {…}},
]
```

### 8.5 新模型：TwoComponentModel

```cpp
distribution_specs() → [
    {"oil",   D3Q19, true, true, {}, "BGK"},
    {"water", D3Q19, true, true, {}, "BGK"},
]
coupling_specs() → [
    {"Pseudopotential", {0,1}, {0,1}, {{"G_oo", …}, {"G_ww", …}, {"G_ow", …}}},
]
```

---

## 9. 类型擦除决策

采用 `std::any` + `LatticeTag` 守卫（方案 B）：

```cpp
template <typename L>
domain::PdfView<L>& Distribution::pdf_view() {
    ASSERT(lattice_tag == lattice_tag_of<L>,
           "Distribution '", name, "': lattice mismatch");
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

---

## 10. 混合速度

仅当存在 ≥2 个 `has_macro_fields` 分布时分配 `mixture_velocity`。单流体时标量分布直接引用 `distributions[0].macro_view`。

---

## 11. 模板参数决策

核心类型全部去模板化——`IPhysicsModel`、`Simulation`、`SimulationAssembly` 均无模板参数。

| 类型 | 模板参数 | 理由 |
|---|---|---|
| `IPhysicsModel` | 无 | 模型声明所有分布，格子类型多样性由 `DistributionSpec` 承载 |
| `Simulation` | 无 | 格子类型由 YAML 配置决定，非 C++ 编译期决定 |
| `SimulationAssembly` | 无 | 所有分布平等，无 "primary" 概念 |
| 具体模型类 (内部) | 仍模板化 | 编译期格子知识完整保留，用于 `init_fields()` 和热路径 |

---

## 12. 实施步骤

1. **新增** `lattice_defs.hpp`：X-macro + `dispatch_by_lattice` + `LatticeFactory`
2. **新增** `ModelRegistry`：运行时模型工厂
3. **定义** `DistributionSpec`、`CouplingSpec`（纯数据）
4. **定义** `UntypedSimulationAssembly::Distribution`（运行时状态）
5. **定义** `UntypedSimulationAssembly`（对称容器）
6. **重写** `IPhysicsModel`（去模板化）
7. **重写** `Simulation`（去模板化）和 `compile()`
8. **实现** `InteractionRegistry`
9. **迁移** 现有模型：`PseudopotentialModel`、`ThermalConvectionModel`、`IsothermalFlowModel`
10. **删除** 旧接口和数据成员（`additional_pdf_holders`、`additional_dynamics` 等）
11. **实现** 新模型验证声明式架构
