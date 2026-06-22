# 工业级 LBM 求解器框架设计文档

**最后同步代码日期：** 2026-06-13（与 `dev/multiphase` 分支同步）

本文档从软件工程和架构设计的角度，对重构后的工业级 LBM 求解器进行模块化拆解。
设计原则：**目标驱动**，而非对齐任何单一开源框架。四条核心结构约束贯穿所有决策：

- **约束 A（冷热隔离）**：运行时热路径（碰撞、迁移、边界）的头文件，不得传递依赖任何初始化冷路径（STL 解析、体素化）的代码。
- **约束 B（管道单向性）**：几何预处理主要作为单向数据管道（STL → Flag Field → `core/geometry_data/`），预处理工具不得与运行时数据结构平级摆放。（注：针对运动几何或流固耦合，预留受控的运行时重构建钩子，但不破坏主体的单向性）。
- **约束 C（扩展点稳定）**：所有扩展点接口必须在 `core/interfaces/` 中集中稳定暴露，打破模块间的物理循环依赖，用户可在不修改框架核心的前提下注册自定义实现。
- **约束 D（断言与安全守卫分层）**：
  - **Debug 断言**：`assertor` 在冷路径默认开启，但在热路径中受 `OPENCAL_ENABLE_HOT_ASSERTIONS` 控制，Release 模式下被纯宏彻底消除，保障零开销。
  - **物理安全守卫（Safety Guards）**：针对发散（如负密度、NaN）引入 `OPENCAL_ENABLE_HOT_SAFETY_GUARDS`。为避免破坏 CPU SIMD 或 GPU 向量化掩码，底层**禁止逐元素分支**，要求采用**向量化归约掩码**（如 `err_mask |= (rho <= 0)`），并在 Block 计算结束后统一处理异常。

---

## 一、框架模块组成与功能描述

整个框架按**层次**而非简单按功能划分，共 12 个模块（含新增的 `physics/` 独立子系统）：

---

### 1. `core` — 编译期基础底座与核心契约

**功能**：提供整个求解器最底层的物理常量、数值类型、共享数据契约、运行时安全守卫、组件注册基础设施以及所有顶层扩展点接口。集中暴露 5 个接口 + 2 个数据契约 + 8 组基础工具 + 2 个注册基础设施，打破其余模块间的循环依赖。

**内部分层**：core 的内容按使用频率和依赖方向分为四层：

```
core/
│
├── ── 最底层：类型 & 常量 & 断言（被所有模块包含）──
│   ├── types.hpp              全局类型别名
│   ├── constants.hpp          LBM 物理常量（ρ₀, τ_min, c_s 等）✅
│   ├── safety_guards.hpp      运行时安全守卫宏 ✅
│   ├── assert_policy.hpp      assertor 适配层（ASSERT_REQUIRE 等）✅
│   └── timer.hpp              通用高精度计时器 ✅
│
├── ── 工具层：纯函数 & 编译期数据（被多模块使用）──
│   ├── math/vector.hpp        固定维度数值向量（含 cross, normalize）✅
│   ├── math/tensor.hpp        张量运算辅助 ✅
│   ├── lattice/               离散速度模型描述符（D2Q5/9, D3Q7/19/27）✅
│   ├── lattice_defs.hpp       X-macro 格子系统 + LatticeTag + dispatch_by_lattice + LatticeFactory ✅
│   ├── unit_conversion.hpp    物理↔格子单位转换 ✅
│   └── geometry_data/         冷热共享数据契约 ✅
│
├── ── 配置工具层：ConfigWeave 视图提取 ──
│   └── config_utils.hpp       泛型配置值提取器（get_val_or/get_opt/get_vec_or）✅
│
└── ── 接口层 & 注册基础设施：所有扩展点（约束 C）──
    ├── interfaces/             ISweep, IDynamics, IBoundaryProcessor, IObserver,
    │                           ContextTypes, ObserverConfig ✅
    ├── component_factory.hpp   ComponentFactory 模板 + ComponentRegistrar ✅
    └── model_registry.hpp      ModelRegistry + ModelRegistrar ✅
```

最底层可被所有模块零代价包含，工具层引入轻量依赖，接口层依赖最底层和工具层但不依赖任何运行时模块。四层之间严格单向依赖。

---

**子模块**：

- **`types.hpp`**：全局基础类型定义。`real_t`（默认 `double`）、`Index`（`std::size_t`）。✅ 已实现。

- **`constants.hpp`**：LBM 物理常量集中定义。✅ 已实现。

  | 常量 | 值 | 含义 |
  |------|---|------|
  | `RHO_0` | `1.0` | LBM 不可压缩流参考密度 |
  | `TAU_MIN` | `0.5` | τ 的数值稳定性下界（τ > 0.5 保证正粘度） |
  | `DEFAULT_U_LBM` | `0.05` | 推荐格子特征速度（Ma < 0.1 保证不可压缩性） |
  | `MAX_U_LBM` | `0.577…` (= `1/√3`) | 声速 c_s，马赫数不可逾越的上界 |

  `cs_sq = 1/3` 已正确地位于每个 lattice 描述符中，不在此处重复。

- **`safety_guards.hpp`**：运行时安全守卫宏。✅ 已实现（已从 `io/logger.hpp` 提取至 `core/`）。

  明确区分三类断言——这是约束 D 的核心体现：

  | 断言类型 | 定义位置 | 控制开关 | 适用场景 |
  |---------|---------|---------|---------|
  | **冷路径断言** | `assertor::ASSERT_REQUIRE`（始终启用） | 无 | 初始化、配置加载、单位转换 |
  | **热路径断言** | `LBM_HOT_ASSERT`（core/safety_guards.hpp） | `OPENCAL_ENABLE_HOT_ASSERTIONS` | 碰撞、边界、迁移——Release 模式纯宏消除，零开销 |
  | **物理安全守卫** | `ASSERT_LBM_STABLE_MASK`（core/safety_guards.hpp） | `OPENCAL_ENABLE_HOT_SAFETY_GUARDS` | NaN、负密度检测——返回位掩码供 OR 累加，禁止逐元素分支 |

  注：实际宏名使用 `_MASK` 后缀以强调其返回位掩码的语义（而非独立分支/abort）。

- **`assert_policy.hpp`**：assertor 库的适配层。✅ 已实现。

  提供 `ASSERT_REQUIRE`、`ASSERT_INDEX_IN`、`ASSERT_CONFIG_VALID` 等宏，封装 `kp::Assertor` 调用。冷路径断言始终启用，无需编译开关。

- **`timer.hpp`**：通用高精度单调计时器。✅ 已实现。

  基于 `std::chrono::steady_clock`，提供 `elapsed_seconds()` 和 `elapsed_ns()`。纯计时——MLUPS 计算、日志格式化等高层逻辑由 `pipeline::SimulationTimer` 和 `pipeline::PerformanceRegistry` 负责。

- **`math/`**：小型向量/矩阵运算工具。`Vector<T,D>` 提供 dot、norm、scale、sadd、operator overloads 等完整的固定维度数值向量运算。✅ 已实现。

  | 方法 | 状态 | 说明 |
  |------|------|------|
  | `dot()`, `norm()`, `scale()`, `sadd()` 等 | ✅ | 完整线性代数接口 |
  | **`cross(const Vector&)`** (3D 特化) | ✅ | 已从 `preprocessing::Voxelizer` 中提取至 `core/math/vector.hpp` |
  | **`normalize()`** | ✅ | SDF 梯度方向、壁面法向量计算 |

- **`math/tensor.hpp`**：对称张量运算辅助。✅ 已实现。

- **`lattice/`**：模板化的离散速度模型描述符。✅ 已实现。

  支持 D2Q5、D2Q9、D3Q7、D3Q19、D3Q27。每个描述符以 `static constexpr` 结构体提供：维度 D、方向数 Q、声速平方 `cs_sq`、离散速度 `cx/cy/cz`、平衡态权重 `w`、反方向索引 `opp`。

  **已优化**：`make_opp.hpp` 提供 `constexpr` 函数从 cx/cy/cz 自动生成 opp 数组，内含编译期完备性校验——若某方向找不到反方向则编译失败。

- **`lattice_defs.hpp`**：X-macro 格子系统 + 运行时类型分发 + 集中工厂。✅ 已实现。

  提供：
  - `OPENCAL_FOR_EACH_LATTICE(X)`：单一格子定义点，新增类型（如 D3Q15）只需加一行
  - `LatticeTag` 枚举：运行时刻画格子类型
  - `lattice_tag_of<L>`：编译期 → 运行时映射
  - `lattice_q(tag)` / `lattice_d(tag)`：从 tag 获取维数
  - `dispatch_by_lattice(tag, f)`：运行时 tag → 编译期类型（5-way switch，完全内联）
  - `LatticeFactory`：集中化的 PdfView 和 IDynamics 类型创建，消除各处重复的 `dispatch_by_lattice` 样板代码

  这是方案 B 类型擦除架构的核心基础设施——`std::any` 仅在冷路径使用（< 5 次/分布），热路径通过 `pdf_view<L>()` 恢复为完全编译期内联。

- **`unit_conversion.hpp`**：物理单位与格子单位转换映射。✅ 已实现。

  提供 `PhysicalParams` ↔ `LatticeParams` 的完整转换：dx、dt、τ、ω 均自动计算。使用冷路径断言验证 τ > 0.5 和 Ma < c_s。

- **`config_utils.hpp`**：泛型 ConfigWeave 视图提取工具。✅ 已实现。

  提供 `get_val_or<T>(view, path, default)`、`get_opt<T>(view, path)`、`get_vec_or<T,N>(view, path)` 等模板函数，统一处理 YAML 中 double/int64 的歧义提升（yaml-cpp 会将 `1.0` 解析为 int64）。

- **`interfaces/`**：**所有**顶层扩展点接口的集中枢纽（约束 C）。✅ 已实现。

  *执行单元与调度：*
  - `ISweep.hpp`：执行单元基类。✅
  - `IObserver.hpp`：只读观测器基类。接口为 `process(Index step, int parity) const`。✅
  - `ObserverConfig.hpp`：Observer 配置结构体体系（PointProbeConfig、ForceCoefficientsConfig 等）。✅

  *碰撞与边界：*
  - `IDynamics.hpp`：碰撞算子接口。采用**三层设计**：Level 1 核心融合接口 `collide_and_stream_batch` + `collide_one`；Level 2 可选碰撞前/后钩子；Level 3 SGS 装饰器（编译期模板组合）。新增 `last_error_mask()` 方法支持碰撞内核写入稳定性违规位掩码。✅
  - `IBoundaryProcessor.hpp`：边界处理器接口。✅

  *共享上下文：*
  - `ContextTypes.hpp`：纯粹的 POD 上下文结构（`TopologyQuery`、`NodeContext`）。✅

- **`component_factory.hpp`**：组件注册基础设施。✅ 已实现。

  提供 `ComponentFactory<AbstractType, Args...>`（单例工厂，string → 实例创建）和 `ComponentRegistrar<AbstractType, ImplType, Args...>`（静态注册器，构造即注册）。配套 `OPENCAL_REGISTER` 和 `OPENCAL_REGISTER_PLAIN` 宏简化多格子变体的注册样板代码。所有 IDynamics、IBoundaryProcessor、IObserver 的子类型通过此设施自动注册。

- **`model_registry.hpp`**：物理模型运行时工厂。✅ 已实现。

  提供 `ModelRegistry`（单例，映射 `(model_name, LatticeTag)` → 模型工厂）和 `ModelRegistrar<ImplType>`（静态注册器）。`detect_lattice()` 从 YAML 配置推断格子类型：优先使用 `Physics.Lattice` 显式字段，否则从 Zones AABB 维度推断（3D → D3Q19，2D → D2Q9）。

- **`geometry_data/`**：冷热共享的数据契约。✅ 已实现。
  - `node_flags.hpp`：定义 `NodeFlag` 枚举（9 种类型 + COUNT 哨兵）。✅
  - `surface_data.hpp`：统一的边界接口数据结构（q、法向、面积权重、Boundary ID）。✅

---

### 2. `domain` — 运行时空间表示与数据容器

**功能**：管理 LBM 计算域的空间离散、场数据存储、以及热路径的数据遍历元数据。

**内部分层**：本模块包含三种不同职责，在文档和代码注释中按三个子层组织：

```
domain/
│
├── ── 场数据（Field Data）────── "格子上存了什么"
│   ├── field_storage.hpp      统一 SoA 存储容器（替代原 field.hpp）✅
│   ├── field_view.hpp         PdfView + MacroView + ScalarView（非拥有型视图）✅
│   ├── any_field_view.hpp     类型擦除的场视图（供 IObserver 等使用）✅
│   ├── flag_field.hpp         FlagField：每个节点的 NodeFlag 分类标签 ✅
│   └── force_field.hpp        ForceField + ForceView：可选的体力场存储 ✅
│
├── ── 网格拓扑（Grid Topology）── "格子在空间中如何分布"
│   ├── block.hpp              单块网格 + Ghost Layer 管理 ✅
│   ├── block_forest.hpp       多块/八叉树管理器（含邻接表 + 父子关系）✅
│   ├── neighbor_index.hpp     统一的邻居索引（安全路径：坐标运算 + optional）✅
│   ├── neighbor_offsets.hpp   预计算邻居偏移数组（快速路径：纯加法）✅
│   └── indexing.hpp           (x,y,z) ↔ 1D flat_index 映射 ✅
│
└── ── 执行元数据（Execution Metadata）── "热路径如何遍历格子"
    ├── index_lists.hpp        按 NodeFlag 分组节点索引（std::array + COUNT 哨兵）✅
    └── cache_blocking.hpp     Cache blocking 遍历序（Morton Z-order 分块）✅
```

---

#### 2.1 场数据（Field Data）

- **`field_storage.hpp`** — 统一的 SoA 存储容器。✅ 已实现。

  所有场类型（PDF、宏观量、力）共享同一个存储后端。Layout: component-major SoA——分量 c 占据 `data[c * num_nodes] .. data[(c+1) * num_nodes - 1]`。这是场系统中**唯一的拥有型类**。

- **`field_view.hpp`** — 非拥有型场视图。✅ 已实现。

  | 视图 | 存储内容 | 说明 |
  |------|---------|------|
  | `PdfView<Lattice>` | 分布函数 $f_i$ | Ping-Pong 双缓冲（parity: 0/1），`f(idx, q, parity)` 访问 |
  | `MacroView` | 宏观量 $\rho, u_x, u_y, u_z$ | 单缓冲，`rho(idx)`, `ux(idx)` 等访问器；携带网格尺寸和周期标志 |
  | `ScalarView` | 单个标量场（如温度 T） | 用于双分布热模型 |

  注意：`MacroView`、`ForceView`、`ScalarView` 不依赖格子模板参数，可直接存储，无需类型擦除。`PdfView<L>` 是唯一需要 `std::any` 类型擦除的场类型。

- **`any_field_view.hpp`** — 类型擦除的场视图。✅ 已实现。

  提供 `AnyPdfView` 和 `AnyMacroView`，供 `IObserver` 等需要通用场访问的接口使用，避免模板污染接口层。

- **`flag_field.hpp`** — 节点分类标签场。✅ 已实现。

  每个网格节点对应一个 `uint8_t`，存储 `core::geometry_data::NodeFlag` 枚举值。

- **`force_field.hpp`** — 可选的体力场存储。✅ 已实现。

  `ForceField`（拥有型存储，SoA: Fx/Fy/Fz）+ `ForceView`（非拥有型视图）。仅在多相流/IBM/显式体力场景分配，无体力场景不分配内存。

---

#### 2.2 网格拓扑（Grid Topology）

- **`block.hpp`** — 单个均匀网格块。✅ 已实现。

  提供 `BlockDomain` 类：block_id、nx/ny/nz、halo_radius、inner/outer 范围查询、ghost layer 管理。非占位——已实现完整功能。

- **`block_forest.hpp`** — 多块/八叉树管理器。✅ 已实现。

  提供 `BlockForest` 类：块集合管理、方向→邻居块映射（`set_neighbor`/`get_neighbor_block`）、八叉树父子关系（`set_parent`/`add_child`）。

- **`neighbor_index.hpp`** — 统一的邻居索引工具。✅ 已实现。

  两路径设计：
  - **内部节点快速路径**：`NeighborOffsets::gather_offset[Q]` 预计算偏移数组，热路径纯加法 `nei_idx = idx + offset[i]`
  - **外部/边界节点安全路径**：`neighbor_index()` 坐标运算 + `std::optional<Index>` 返回

  越界处理策略由调用方决定，`neighbor_index` 仅做拓扑查询。

- **`neighbor_offsets.hpp`** — 预计算邻居偏移数组。✅ 已实现。

  在冷路径一次性计算，热路径纯查表。

- **`indexing.hpp`** — 多维坐标与一维索引的映射。✅ 已实现。

  统一的 `coord_to_index()` / `index_to_coord()` 工具。

---

#### 2.3 执行元数据（Execution Metadata）

- **`index_lists.hpp`** — 数据驱动执行的核心。✅ 已实现。

  使用 `std::array<vector<Index>, NodeFlag::COUNT>` 替代旧版硬编码 material_id。`NodeFlag::COUNT` 哨兵值 + `std::array` 保证编译期确定数组大小。FLUID 节点进一步分为 inner（所有 Q 个邻居均在域内）和 outer（部分邻居越界）列表。

- **`cache_blocking.hpp`** — Cache blocking 遍历序。✅ 已实现。

  提供 `BlockShape` 结构体和 `CacheBlockMapper` 类，支持 Morton (Z-order) 空间填充曲线排列遍历序。预留 Hilbert 扩展点。

---

### 3. `dynamics` — 流体动力学内核（热路径）

**功能**：纯粹的物理碰撞计算，依赖 `core/interfaces/IDynamics.hpp` 实现。

**设计原则**：本模块涉及 LBM 碰撞步骤中的 **5 个可替换点**。按「碰撞的哪个阶段被替换」组织子模块，而非平铺所有物理模型。

---

#### 3.0 碰撞步骤的可替换点模型

```
f_i(t) ──→ [① 宏观量计算] ──→ [② 求 f_eq] ──→ [③ 松弛 Ω] ──→ [④ 加力 F] ──→ f_i(t+Δt)
              ↑                  ↑               ↑              ↑
         macroscopic.hpp    equilibrium.hpp  relaxation/     force/
         (不可替换,         (不可替换,        (可替换:        (可替换:
          纯函数)            纯函数)         BGK→MRT→…)    Guo→EDM→…)

包裹整个碰撞步骤的修饰器：
  SGS 湍流:   修改 [③] 中的 τ → τ_eff(|S|)          （sgs/，装饰器模式）
  多相流:     修改 [④] 中的力 (Shan-Chen)           （multiphase/shan_chen/）
  热/标量:    引入第二套分布函数 g_i                 （multi_distribution/thermal/）
```

---

#### 3.1 基础工具函数（纯函数，无状态）

- **`equilibrium.hpp`**：离散平衡态分布函数 $f_i^{eq}$ 的计算。✅ 已实现。
- **`macroscopic.hpp`**：从 $f_i$ 积分还原宏观密度 $\rho$ 和速度 $\vec{u}$。✅ 已实现。
- **`moment_transform.hpp`**：矩变换矩阵 $M$ 及其逆 $M^{-1}$。✅ 已实现。

---

#### 3.2 碰撞松弛算子 (`relaxation/`) — 可替换点 ③

| 算子 | 文件 | 状态 |
|------|------|------|
| **BGK / SRT** | `relaxation/bgk.hpp` | ✅ 已实现 |
| **TRT** | `relaxation/trt.hpp` | ✅ 已实现 |
| **MRT (Raw Moments)** | `relaxation/mrt.hpp` | ✅ 已实现 |
| **Central Moment (Cascaded)** | `relaxation/central_moment.hpp` | ✅ 已实现 |
| **Cumulant** | `relaxation/cumulant.hpp` | ✅ 已实现 |
| **Regularized** | `relaxation/regularized.hpp` | ✅ 已实现 |
| **Entropic** | `relaxation/entropic.hpp` | ❌ 待实现 |

**关键设计决策**：所有碰撞松弛算子共享 `relaxation/relaxation_kernel.hpp` 提供的 **Gather-then-Collapse 两阶段模板**。✅ 已实现。

注意：`dynamics/collision/bgk.hpp` 向后兼容重定向已移除——现在通过 `ComponentFactory` + `LatticeFactory` 统一创建碰撞算子。

---

#### 3.3 体力施加方案 (`force/`) — 可替换点 ④

| 力方案 | 文件 | 状态 |
|--------|------|------|
| **Guo 格式** | `force/guo.hpp` | ✅ 已实现 |
| **EDM** | `force/edm.hpp` | ✅ 已实现 |
| **简单速度偏移** | `force/velocity_shift.hpp` | ✅ 已实现 |
| **Boussinesq 浮力** | `multi_distribution/thermal/boussinesq_coupling.hpp` | ✅ 已实现 |

---

#### 3.4 亚格子湍流模型 (`sgs/`) — τ 修饰器（装饰器模式）

| SGS 模型 | 文件 | 状态 |
|----------|------|------|
| **SGS 装饰器模板** | `sgs/sgs_decorator.hpp` | ✅ 已实现 |
| **Smagorinsky** | `sgs/smagorinsky.hpp` | ✅ 已实现 |
| **Smagorinsky Dynamics** | `sgs/smagorinsky_dynamics.hpp` | ✅ 已实现（SmagorinskyBgk 等特化） |
| **WALE** | `sgs/wale.hpp` | ✅ 已实现（纯模型：应变率张量不变量） |
| **WALE Dynamics** | `sgs/wale_dynamics.hpp` | ✅ 已实现（WaleBgk 等特化） |
| **动态 Smagorinsky** | `sgs/dynamic_smagorinsky.hpp` | ❌ 待实现 |
| **Vreman** | `sgs/vreman.hpp` | ❌ 待实现 |

---

#### 3.5 多相流扩展 (`multiphase/`) — 跨可替换点 ② + ④

| 范式 | 子目录 | 状态 |
|------|--------|------|
| **Shan-Chen (伪势)** | `multiphase/shan_chen/` | ✅ 已实现（eos + pseudopotential_dynamics） |
| **Free Energy** | `multiphase/free_energy/` | ❌ 待实现 |
| **Color-Gradient (R-K)** | `multiphase/color_gradient/` | ❌ 待实现 |

Shan-Chen 实现：
- `eos.hpp`：4 种 EOS — ShanChenEOS、CarnahanStarlingEOS、VanDerWaalsEOS、PengRobinsonEOS。提供 `pressure(ρ)`、`psi(ρ)`、`dp_drho(ρ)`。
- `pseudopotential_dynamics.hpp`：`PseudopotentialDynamics<Lattice, EOS>` 包装 BGK 碰撞算子，通过 `pre_collision_hook`（Phase A）施加组分间伪势力。壁面润湿通过 `wall_psi` 控制，重力作为均匀体力在 pre_collision_hook 中直接加入力场（绕过 Scheduler 每步清空）。

---

#### 3.6 多分布函数扩展 (`multi_distribution/`) — 独立的第二套系统

| 物理扩展 | 子目录 | 状态 |
|---------|--------|------|
| **热对流 (Thermal)** | `multi_distribution/thermal/` | ✅ 已实现（equilibrium, macroscopic, bgk, boundary） |
| **组分传输 (Species)** | `multi_distribution/species/` | ❌ 待实现 |
| **被动标量 (Passive Scalar)** | `multi_distribution/passive_scalar/` | ❌ 待实现 |

---

#### 3.7 IDynamics 接口的层次化设计

`core/interfaces/IDynamics.hpp` 提供**三层接口**。✅ 已实现（含 `collide_one()` 和 `last_error_mask()`）。

---

#### 3.8 Scheduler 的多阶段调度

详见 `pipeline/` 模块（第 6 节）。核心要点：Phase A (pre-collision) → B1 (boundaries) → B2 (inner collision) → B3 (outer collision) → C (post-collision)。稳定性守卫嵌入碰撞循环，收敛检测为周期性 Observer。

---

### 4. `boundaries` — 边界条件体系（热路径）

**功能**：处理跨越几何界面或位于网格边缘的粒子行为。

---

#### 4.1 壁面边界 (`boundaries/wall/`)

| 物理子类型 | 文件 | 状态 |
|-----------|------|------|
| **无滑移静止壁面** | `wall/bounce_back.hpp` | ✅ 已实现 |
| **无滑移运动壁面** | `wall/moving_wall.hpp` | ✅ 已实现 |
| **自由滑移 / 对称面** | `wall/specular_reflection.hpp` | ✅ 已实现 |
| **曲面静止壁面 (IBB)** | `wall/interpolated_bb.hpp` | ✅ 已实现 |
| **曲面壁面 (统一接口)** | `wall/curved_wall.hpp` | ✅ 已实现 |
| **微纳尺度部分滑移** | `wall/partial_bb.hpp` | ✅ 已实现 |

---

#### 4.2 流入流出边界 (`boundaries/inlet_outlet/`)

**4.2.1 速度入口 (`inlet_outlet/velocity_inlet/`)**

| 实现技术 | 文件 | 状态 |
|---------|------|------|
| Zou-He 速度边界 | `velocity_inlet/zou_he.hpp` | ✅ 已实现 |
| 非平衡外推 (NEE) | `velocity_inlet/nee.hpp` | ✅ 已实现 |
| 正则化边界 | `velocity_inlet/regularized.hpp` | ✅ 已实现 |
| 平衡态直接赋值 | `velocity_inlet/equilibrium_bc.hpp` | ✅ 已实现 |

**4.2.2 压力边界 (`inlet_outlet/pressure_bc/`)**

| 实现技术 | 文件 | 状态 |
|---------|------|------|
| Zou-He 压力边界 | `pressure_bc/zou_he.hpp` | ✅ 已实现 |
| 反向反弹 | `pressure_bc/anti_bounce_back.hpp` | ✅ 已实现 |
| NEE 压力边界 | `pressure_bc/nee.hpp` | ✅ 已实现 |

**4.2.3 出流边界 (`inlet_outlet/outflow/`)**

| 实现技术 | 文件 | 状态 |
|---------|------|------|
| 零梯度外推 | `outflow/zero_gradient.hpp` | ✅ 已实现 |
| 对流出口 | `outflow/convective_outflow.hpp` | ✅ 已实现 |

---

#### 4.3 周期性边界 (`boundaries/periodic/`)

| 文件 | 状态 |
|------|------|
| `periodic.hpp` | ✅ 已实现 |

---

#### 4.4 浸入边界法 (`boundaries/ibm/`)

| 文件 | 状态 |
|------|------|
| `ibm_lbm.hpp` | ✅ 已实现 |

---

#### 4.5 边界注册与生命周期管理

`boundary_registry.hpp`：统一管理所有边界子实例的注册。边界条件通过 `ComponentFactory<IBoundaryProcessor, ...>` 创建，不再需要手动注册表。

---

### 5. `communication` — MPI 域分解与 Halo 交换

**功能**：跨 MPI 进程的分布函数通信。

**子模块**：

- **`decomposition.hpp`**：三维笛卡尔 MPI 拓扑分解。⚠️ 占位。
- **`halo_exchange.hpp`**：非阻塞 Halo 层通信接口。⚠️ 占位。

---

### 6. `pipeline` — 时间步调度与 Sweep 编排

**功能**：统筹"通信-碰撞-迁移-边界-IO"的执行顺序，强制执行 LBM Pull 方案的物理约束，管理时间步状态与可靠性。

**核心设计约束**：Pull 方案下，边界处理**必须**在碰撞之前执行。

---

#### 6.1 时间步状态管理 (`time_step_manager.hpp`)

✅ 已实现。`TimeStepManager` 类：管理 `current_parity_`（0/1）和 `step_`（单调计数器），提供 `parity()`、`step()`、`advance()`。

---

#### 6.2 三阶段调度器 (`scheduler.hpp`)

✅ 已实现完整的三阶段调度模型：

- **Phase A**: Pre-collision sweeps
- **Phase B1**: Boundary sweeps（Pull 硬约束，在 Halo 通信前）
- **Phase B2**: Inner collision sweeps
- **Phase B3**: Outer collision sweeps
- **Phase C**: Post-collision sweeps

扩展功能：
- 多 ForceField 管理（`std::vector<ForceView>`，支持多分布多力场）
- Halo 交换回调（`set_halo_exchange`）
- 崩溃/回滚处理器（`set_crash_handler`、`set_rollback_handler`）
- 稳定性掩码聚合（从各 IDynamics 的 `last_error_mask()` 收集）
- 周期性 Observer 执行（每 N 步）
- 性能统计注册表（`PerformanceRegistry`）

---

#### 6.3 Sweep 适配器 (`sweeps.hpp`)

✅ 已实现全部 5 种 Sweep 类型：

| Sweep 类型 | 对应的调度阶段 | 状态 |
|-----------|-------------|------|
| `DynamicsSweep` | Phase B2/B3（单线程） | ✅ |
| `BackendDynamicsSweep<Backend>` | Phase B2/B3（并行后端） | ✅ |
| `BoundarySweep` | Phase B1 | ✅ |
| `PreCollisionSweep` | Phase A | ✅ |
| `PostCollisionSweep` | Phase C | ✅ |

每种 Sweep 提供两种构造形式：直接 `span<const Index>`（向后兼容）和 `shared_ptr<IndexLists> + NodeFlag`（安全所有权，执行时实时获取 span）。

---

#### 6.4 Simulation — 去模板化统一 API (`simulation.hpp` + `simulation.cpp`)

✅ 已实现。`Simulation` 类**无模板参数**——格子类型由 YAML 配置决定。

**公共 API**：
```cpp
auto sim = Simulation::from_yaml(params.view(), "cavity");
sim.run();
```

**内部流程**（`from_yaml` → `compile` → `run`）：
- `from_yaml()`：ModelRegistry 创建 IPhysicsModel → compute_grid → derive_physics → ExecutionSpec
- `compile()`：几何预处理 → 按 DistributionSpec 分配存储 → LatticeFactory 创建 PdfView/dynamics → 碰撞扫描 → InteractionRegistry 应用耦合 → 边界 → Observers → 收敛检测
- `run()`：主时间循环（含收敛/发散检查 + 日志 + VTI 快照）

**支撑类型**：
- `SimulationSpec`：聚合 GridSpec + PhysicsSpec + ExecutionSpec + 边界 + 初始条件
- `ExecutionSpec`：max_steps、log_interval、Backend 枚举（CpuSerial/CpuOmp）、ConvergenceConfig（variant：Absolute/Trend/Statistics/monostate）、Observers
- `GridSpec`：Nx/Ny/Nz、domain_min、dx、周期标志
- `PhysicsSpec`：tau、omega、body_force、need_force_field、诊断值（L_lb/Re/u_lbm）
- `Material` + `MaterialTable`：命名物性包（viscosity、density、temperature、thermal_diffusivity、body_force），按 material_id 索引

---

#### 6.5 SimulationAssembly (`simulation_assembly.hpp`)

✅ 已实现。编译结果——所有分布的容器。

核心结构：
- `Distribution`：一个 LBM 演化方程的完整运行时状态
  - **PDF 类型擦除**：`std::any pdf_view_any` + `pdf_view<L>()` 守卫恢复（冷路径 < 5 次）
  - **直接存储字段**：`MacroView`、`ForceView`、`ScalarView` 不依赖格子模板，直接存储无需擦除
  - **tau 是唯一真相源**：`omega() = 1.0 / tau`
- `std::vector<Distribution> distributions`：所有分布平等，无主次之分
- 混合速度（惰性分配，仅 ≥2 个流体分布时启用）
- 材料系统（`material_ids` + `material_table`）
- 收敛状态查询（`has_converged()`、`has_diverged()`、`residual()`、`stats_relative_std()`）

---

#### 6.6 Distribution 声明与耦合 (`distribution_spec.hpp`)

✅ 已实现。纯数据声明类型：
- `DistributionSpec`：name、lattice、has_macro_fields、has_force_field、scalar_fields、collision_type、tau、rho_init
- `CouplingSpec`：type（"Pseudopotential" | "Boussinesq" | …）、sources、targets、params
- `ParamValue`：`std::variant<int64_t, double, std::string, bool>` + `param_get<T>()` 类型安全访问器

---

#### 6.7 InteractionRegistry (`interaction_registry.hpp` + `interaction_registry.cpp`)

✅ 已实现。将 CouplingSpec 声明翻译为实际的 Sweep 注册：
- `register_pseudopotential`：创建 PseudopotentialDynamics 包装器，将伪势力 Sweep 注入 Phase A
- `register_boussinesq`：将 Boussinesq 浮力注入目标分布的 Phase A

---

#### 6.8 收敛检测

✅ 已实现三种收敛模式：

| 模式 | 类 | 原理 |
|------|-----|------|
| **Absolute** | `ConvergenceMonitor` | max \|u^n - u^{n-1}\| < tol |
| **Trend** | `ConvergenceMonitor` (enable_trend_mode) | 残差衰减趋势检测 |
| **Statistics** | `StatisticsConvergenceMonitor` | σ(E)/Ē < tol（OpenLB ValueTracer 模式） |

稳定性守卫（NaN/负密度/马赫数检测）已嵌入碰撞 Collapse 阶段，通过 `ASSERT_LBM_STABLE_MASK` 宏实现。收敛检测作为周期性 Observer 独立运行，与稳定性守卫解耦。

---

#### 6.9 性能统计 (`performance_timer.hpp` + `simulation_timer.hpp`)

- **`performance_timer.hpp`**：✅ 已实现。`PerformanceRegistry` + `PerformanceObserver`：按 Sweep 分类统计时间、MLUPS 计算、CSV 导出。
- **`simulation_timer.hpp`**：✅ 已实现。`SimulationTimer`：总运行时间统计 + MLUPS 报告。

---

#### 6.10 与其余模块的交互矩阵

| pipeline 消费 | 依赖模块 | 接口 | 频率 |
|--------------|---------|------|------|
| Phase A | `dynamics/` | `IDynamics::pre_collision_hook` | 每步（若需要） |
| Phase B1 | `boundaries/` | `ISweep::execute` → 包装 `IBoundaryProcessor` | 每步 |
| Phase B2/B3 | `dynamics/` | `IDynamics::collide_and_stream_batch` / `collide_one` | 每步 |
| Phase C | `dynamics/` | `IDynamics::post_collision_hook` | 每步（若需要） |
| Halo 交换 | `communication/` | `beginExchange` / `endExchange` | 每步（MPI 模式） |
| Observers | `observers/` | `IObserver::process(step, parity)` | 每 N 步 / 事件触发 |
| 导出 | `io/` | `Exporter::write` | 每 N 步 |
| Checkpoint | `io/` | `CheckpointManager::save` | 每 `checkpoint_interval` 步 |
| 收敛 | `convergence_monitor.hpp` | `IObserver::process(step, parity)` | 每 N 步 |

---

### 7. `physics` — 物理模型抽象层（冷路径）

**功能**：提供物理模型的统一接口，将格子参数推导、分布声明、场初始化、耦合声明封装在独立模块中。**仅在初始化阶段调用，永不进入时间步循环。**

---

#### 7.1 IPhysicsModel 接口 (`physics/IPhysicsModel.hpp`)

✅ 已实现。去模板化接口——格子多样性由 `DistributionSpec` 承载，非 C++ 模板参数。

```cpp
class IPhysicsModel {
    // Metadata
    virtual std::string_view name() const = 0;
    virtual std::string_view description() const = 0;
    virtual std::vector<int> supported_dimensions() const;

    // Configuration
    virtual void configure(cfg::View full_config) = 0;
    virtual PhysicsSpec derive_physics(const GridSpec& grid) const = 0;
    virtual void set_L0(double L0) {}

    // Declarations
    virtual std::vector<DistributionSpec> distribution_specs() const = 0;
    virtual std::vector<CouplingSpec> coupling_specs() const { return {}; }

    // Initialization
    virtual void init_fields(SimulationAssembly&, const SimulationSpec&,
        const std::vector<ZoneDescriptor>&, const DistanceField* = nullptr) const = 0;

    // Escape hatch
    virtual void assemble(SimulationAssembly&, const SimulationSpec&) const {}
};
```

---

#### 7.2 已实现模型

| 模型 | 类 | 格子 | 分布数 | 耦合 |
|------|-----|------|--------|------|
| **等温流动** | `IsothermalFlowModel<L>` | D2Q9, D3Q19 | 1 (fluid) | 无 |
| **伪势多相** | `PseudopotentialModel<L>` | D2Q9, D3Q19, D3Q27 | 1 (fluid) | Pseudopotential (自耦合) |
| **热对流** | `ThermalConvectionModel<FL, TL>` | D2Q9+D2Q5 | 2 (fluid+temp) | Boussinesq |

所有模型通过 `ModelRegistrar<ImplType>` 在静态初始化时自动注册到 `ModelRegistry`。新增模型只需实现 `IPhysicsModel` 接口并添加一行 `ModelRegistrar` 声明。

---

### 8. `backend` — 纯并行执行器（对物理无知）

**功能**：抹平 CPU/GPU 差异，将 Lambda 应用到 IndexList 上。

**子模块**：

- **`policy.hpp`**：统一 Backend Policy 接口。✅ 已实现。
- **`cpu_serial.hpp`**：CPU 串行后端。✅ 已实现。
- **`cpu_omp.hpp`**：CPU OpenMP 并行后端。✅ 已实现。
- **`gpu_cuda.hpp`**：CUDA GPU 后端。⚠️ 占位。
- **`gpu_hip.hpp`**：HIP GPU 后端。⚠️ 占位。

---

### 9. `observers` — 原位分析与诊断探针

**功能**：在运行时非侵入地提取工程宏观量和诊断信号。

**设计原则**：
- **只读约束**（编译器强制）：`process(step, parity) const`
- **时间序列基类**：`CsvTimeSeriesObserver` 基类集中管理 interval + CSV 文件头 + 行格式化
- **公式可追溯**：涉及 LBM 特定算法的 Observer 标注文献引用和符号约定
- **组件注册**：所有 Observer 通过 `ComponentFactory<IObserver, const ObserverConfig&>` 创建，YAML 配置中按名称引用

---

#### 9.1 公共基类 (`csv_time_series.hpp`)

✅ 已实现。`CsvTimeSeriesObserver` 基类（原名 `observer_base.hpp`）。子类只需实现 `compute(step, parity) → vector<real_t>`，基类自动处理 interval 门控、CSV 文件头、行格式化。

---

#### 9.2 气动力观测器

| Observer | 文件 | 状态 |
|----------|------|------|
| **Momentum Exchange Force** | `momentum_exchange_force.hpp` | ✅ 已实现（MEM 总力计算） |
| **Force Coefficients (Cd/Cl/Cs)** | `force_coefficients.hpp` | ✅ 已实现 |
| **Strouhal Number** | `strouhal_number.hpp` | ✅ 已实现（滑动窗口 FFT，在线输出 St） |

注意：`drag_force.hpp` 已移除——其 MEM 总力功能整合至 `momentum_exchange_force.hpp`。

---

#### 9.3 守恒量监控（LBM 健康诊断）

| Observer | 文件 | 状态 |
|----------|------|------|
| **Mass Flow Rate** | `mass_flow_rate.hpp` | ✅ 已实现 |
| **Kinetic Energy** | `kinetic_energy.hpp` | ✅ 已实现 |
| **Enstrophy** | `enstrophy.hpp` | ✅ 已实现 |

---

#### 9.4 点采样与截面探针

| Observer | 文件 | 状态 |
|----------|------|------|
| **Point Probe** | `point_probe.hpp` | ✅ 已实现（支持多点批量采样） |
| **Flow Rate（截面流率）** | `flow_rate.hpp` | ✅ 已实现 |
| **Line Probe（线段采样）** | `line_probe.hpp` | ✅ 已实现 |
| **Cutting Plane（二维截面）** | `cutting_plane.hpp` | ✅ 已实现 |

---

#### 9.5 运行时统计

| Observer | 文件 | 状态 |
|----------|------|------|
| **Time Averaged Field** | `time_averaged_field.hpp` | ✅ 已实现（RANS 统计：⟨u⟩ + u_rms） |
| **Performance Observer** | `performance_observer.hpp` | ✅ 已实现 |

---

#### 9.6 Observer 输出的统一管理 (`observer_output.hpp`)

✅ 已实现。`ObserverOutput` 类：统一管理 CSV/VTI 输出目录，支持 VTI snapshot 注册和写入。

---

#### 9.7 Observer 配置结构体 (`core/interfaces/ObserverConfig.hpp`)

✅ 已实现。定义类型化配置结构体体系：
- `ObserverConfig`（基类：interval + output_path）
- `MacroObserverConfig`、`GridObserverConfig`
- `PointProbeConfig`、`EnstrophyConfig`、`TimeAveragedFieldConfig`、`CuttingPlaneConfig`
- `PdfObserverConfig`、`ForceCoefficientsConfig`、`MomentumExchangeConfig`
- `NodeListObserverConfig`、`MassFlowRateConfig`、`FlowRateConfig`
- `StrouhalNumberConfig`、`PerformanceObserverConfig`

各 Observer 通过 `ComponentFactory<IObserver, const ObserverConfig&>` 按名称创建，`simulation.cpp` 的 `compile()` 中根据类型名构造对应的配置子类并注入必要的运行时引用（MacroView 指针等）。

---

### 10. `preprocessing` — 离线几何预处理（冷路径）

**功能**：将外部 CAD 或内置几何描述转化为 LBM 运行时所需的全部数据契约。

**子模块**：

- **`stl_parser.hpp`**：二进制 STL 文件解析。✅ 已实现（含 src/ 实现文件）。
- **`indicators.hpp`**：几何指示器体系。✅ 已实现。支持的指示器：

  | 指示器 | 状态 |
  |--------|------|
  | `BoxIndicator` | ✅ |
  | `MeshIndicator` | ✅ |
  | `CylinderIndicator` | ✅ |
  | `SphereIndicator` | ✅ |
  | `PlaneIndicator` | ✅ |
  | `IndicatorUnion` | ✅ |
  | `IndicatorDifference` | ✅ |

- **`indicator_factory.hpp`**：从 YAML 创建指示器的工厂函数。✅ 已实现（含 src/ 实现文件）。
- **`bvh.hpp`**：三角面 BVH 加速结构。✅ 已实现（含 src/ 实现文件）。
- **`voxelizer.hpp`**：射线求交 + binary inside/outside 判定。✅ 已实现（含 src/ 实现文件）。
- **`link_detector.hpp`**：Cut-Link 检测 → `SurfaceData`。✅ 已实现（含 src/ 实现文件）。
- **`distance_field.hpp`**：全局 SDF 计算（可选，供 IBM 使用）。✅ 已实现。
- **`preprocessing_pipeline.hpp`**：Zones → FlagField + SurfaceData + IndexLists 统一封装。✅ 已实现（含 src/ 实现文件）。
- **`grid_from_zones.hpp`**：从 YAML Zones 计算 GridSpec（含 `compute_grid()` 和 `detect_L0_from_zones()`）。✅ 已实现（含 src/ 实现文件，从 `simulation.hpp` 提取）。
- **`zone_flag_mapping.hpp`**：YAML `boundary_kind` 字符串 → `NodeFlag` 枚举的单一映射表。✅ 已实现（从 `simulation.hpp` 提取）。

---

### 11. `io` — 流场序列化与诊断基础设施

**功能**：流场数据的序列化与反序列化（导出、重启、崩溃诊断）、配置参数管理、日志诊断、命令行参数解析。

---

#### 11.1 流场导出

| 格式 | 文件 | 状态 | 说明 |
|------|------|------|------|
| **VTK XML ImageData (.vti)** | `io/vtk_xml.hpp` | ✅ 已实现 | 无 2GB 限制，支持压缩 |
| **流场导出器** | `io/exporter.hpp` | ✅ 已实现 | 支持标量/矢量场注册、VTI 写出 |
| **异步导出** | `io/async_export.hpp` | ✅ 已实现 | 后台线程序列化，不阻塞时间步循环 |

---

#### 11.2 检查点与重启 (`checkpoint.hpp`)

✅ 已实现（含 src/ 实现文件）。

`CheckpointManager` 类：保存/恢复 PdfField（两个 parity）+ MacroField + FlagField + TimeStepManager。支持二进制格式读写、自动目录管理。

---

#### 11.3 崩溃诊断导出 (`crash_dump.hpp`)

✅ 已实现（含 src/ 实现文件）。

`CrashDump` 类：稳定性守卫触发后自动导出：
1. PdfField（两个 parity 的原始二进制）
2. MacroField + FlagField + ForceField（VTI 格式）
3. `metadata.txt`（人类可读崩溃报告：步数、时间戳、违规类型）

---

#### 11.4 配置管理 — ConfigWeave 直接集成

运行时参数配置与管理完全通过 **ConfigWeave**（原 ParamWeave）库实现。配置流程如下：

##### Schema 定义

所有运行时参数的单一定义源为 `schema/lbm_parameters.yaml`。该文件以声明式 schema 定义每个参数的：
- 类型（`bool`、`int64`、`number`、`string`、`view`、`vector_*`）
- 是否必需（`required: true/false`）
- 默认值（`default`）
- 数值范围约束（`min`/`max`）
- 枚举约束（`enum`，限 string 类型）
- 人类可读描述（`description`）

Section 结构示例：
```yaml
Domain:
  SizeX:    { type: int64,  required: false, min: 1 }
  Dx:       { type: number, required: false, default: 1.0, min: 0.000001 }
  Resolution: { type: int64, required: true, min: 2 }

Physics:
  Model:    { type: string, required: false, default: "IsothermalFlow" }
  Re:       { type: number, required: false, min: 0.0 }
  LatticeVelocity: { type: number, required: false, default: 0.05 }

Execution:
  MaxSteps: { type: int64,  required: false, default: 10000 }
  Backend:  { type: string, required: false, default: "CpuSerial",
              enum: ["CpuSerial", "CpuOmp"] }
```

`type: view` 标记的 section（如 `Zones`）是结构容器或动态数组，其内部 schema 在注释中说明而非作为扁平叶节点。

##### 编译期键生成

Schema 通过 ConfigWeave 工具链编译生成 `build/generated/include/OpenCAL/config/lbm_keys.hpp`。生成的键类型为编译期强类型。

##### 运行时使用

所有示例通过 `paramweave::Parameter`（底层使用 ConfigWeave）进行配置加载和访问：

```cpp
paramweave::Parameter params;
params.load(args.config_path());                                // 加载 YAML + 校验
auto sim = Simulation::from_yaml(params.view(), "cavity");     // 去模板化入口
```

`core/config_utils.hpp` 提供 `get_val_or<T>()`、`get_opt<T>()`、`get_vec_or<T,N>()` 等模板工具，统一处理 ConfigWeave View 的值提取与类型提升（如 yaml-cpp 中 `1.0` 被解析为 int64 的歧义）。

##### 与 `simulation.hpp` 的耦合

`Simulation::from_yaml()` 通过 `ModelRegistry::create()` 创建模型，`configure()` 和 `derive_physics()` 在 `physics/` 模块中实现，`simulation.hpp` 仅负责管线装配。

---

#### 11.5 命令行参数 (`cli_args.hpp`)

✅ 已实现（含 src/ 实现文件）。`CliArgs` 类：解析 `--config`、`--output`、`--help` 等标准参数。

---

#### 11.6 日志诊断 (`logger.hpp`)

✅ 已实现。`init_lbm_logger()` 配置 LogStream 异步文件写入 + 轮转。热路径安全守卫宏已提取至 `core/safety_guards.hpp`。

---

## 二、目录组织结构

以下反映当前 `dev/multiphase` 分支的实际文件布局（2026-06-13 同步）。

```text
opencal/
├── CMakeLists.txt
├── schema/
│   └── lbm_parameters.yaml        # ConfigWeave schema 定义（生成 lbm_keys.hpp）
│
├── include/
│   └── OpenCAL/
│       ├── OpenCAL.hpp              # 全局伞头文件（统一暴露所有模块）
│       │
│       ├── core/                    # 编译期底座与核心契约
│       │   ├── types.hpp            #   全局类型别名 (real_t, Index) ✅
│       │   ├── constants.hpp        #   LBM 物理常量 ✅
│       │   ├── safety_guards.hpp    #   运行时安全守卫宏 ✅
│       │   ├── assert_policy.hpp    #   assertor 适配层 ✅
│       │   ├── timer.hpp            #   通用高精度计时器 ✅
│       │   ├── config_utils.hpp     #   ConfigWeave 视图提取工具 ✅
│       │   ├── component_factory.hpp#   ComponentFactory + ComponentRegistrar ✅
│       │   ├── model_registry.hpp   #   ModelRegistry + ModelRegistrar ✅
│       │   ├── lattice_defs.hpp     #   X-macro 格子系统 + LatticeFactory ✅
│       │   ├── math/
│       │   │   ├── vector.hpp       #   固定维度数值向量（含 cross, normalize）✅
│       │   │   └── tensor.hpp       #   对称张量运算辅助 ✅
│       │   ├── lattice/
│       │   │   ├── D2Q5.hpp         #   ✅
│       │   │   ├── D2Q9.hpp         #   ✅
│       │   │   ├── D3Q7.hpp         #   ✅
│       │   │   ├── D3Q19.hpp        #   ✅
│       │   │   ├── D3Q27.hpp        #   ✅
│       │   │   └── make_opp.hpp     #   constexpr opp 数组生成 ✅
│       │   ├── unit_conversion.hpp  #   物理↔格子单位转换 ✅
│       │   ├── geometry_data/
│       │   │   ├── node_flags.hpp   #     NodeFlag 枚举（9 种 + COUNT）✅
│       │   │   └── surface_data.hpp #     SurfaceData 结构体 ✅
│       │   └── interfaces/          #   所有扩展点接口枢纽（约束 C）
│       │       ├── ISweep.hpp       #     ✅
│       │       ├── IObserver.hpp    #     ✅
│       │       ├── ObserverConfig.hpp#    Observer 配置结构体体系 ✅
│       │       ├── IDynamics.hpp    #     三层设计 + collide_one + last_error_mask ✅
│       │       ├── IBoundaryProcessor.hpp # ✅
│       │       └── ContextTypes.hpp #     TopologyQuery + NodeContext POD ✅
│       │
│       ├── domain/                  # 运行时空间表示与数据容器
│       │   ├── field_storage.hpp    #   统一 SoA 存储容器 ✅
│       │   ├── field_view.hpp       #   PdfView + MacroView + ScalarView ✅
│       │   ├── any_field_view.hpp   #   类型擦除场视图 ✅
│       │   ├── flag_field.hpp       #   FlagField ✅
│       │   ├── force_field.hpp      #   ForceField + ForceView ✅
│       │   ├── block.hpp            #   BlockDomain（含 halo_radius）✅
│       │   ├── block_forest.hpp     #   BlockForest（含邻接表 + 八叉树）✅
│       │   ├── neighbor_index.hpp   #   统一邻居索引（安全路径）✅
│       │   ├── neighbor_offsets.hpp #   预计算偏移数组（快速路径）✅
│       │   ├── indexing.hpp         #   (x,y,z) ↔ flat_index 映射 ✅
│       │   ├── index_lists.hpp      #   std::array + COUNT 哨兵 ✅
│       │   └── cache_blocking.hpp   #   Cache blocking 遍历序 ✅
│       │
│       ├── dynamics/                # 流体动力学内核
│       │   ├── equilibrium.hpp      #   ✅
│       │   ├── macroscopic.hpp      #   ✅
│       │   ├── moment_transform.hpp #   ✅
│       │   ├── relaxation/
│       │   │   ├── relaxation_kernel.hpp # Gather-then-Collapse 模板 ✅
│       │   │   ├── bgk.hpp          #     ✅
│       │   │   ├── trt.hpp          #     ✅
│       │   │   ├── mrt.hpp          #     ✅
│       │   │   ├── central_moment.hpp #   ✅
│       │   │   ├── cumulant.hpp     #     ✅
│       │   │   └── regularized.hpp  #     ✅
│       │   ├── force/
│       │   │   ├── guo.hpp          #     ✅
│       │   │   ├── edm.hpp          #     ✅
│       │   │   ├── velocity_shift.hpp #   ✅
│       │   ├── sgs/
│       │   │   ├── sgs_decorator.hpp #    ✅
│       │   │   ├── smagorinsky.hpp  #     纯模型 ✅
│       │   │   ├── smagorinsky_dynamics.hpp # 特化 ✅
│       │   │   ├── wale.hpp         #     纯模型 ✅
│       │   │   └── wale_dynamics.hpp #    特化 ✅
│       │   ├── multiphase/
│       │   │   └── shan_chen/
│       │   │       ├── eos.hpp      #     4 种 EOS ✅
│       │   │       └── pseudopotential_dynamics.hpp # ✅
│       │   └── multi_distribution/
│       │       └── thermal/
│       │           ├── thermal_equilibrium.hpp # ✅
│       │           ├── thermal_macroscopic.hpp # ✅
│       │           ├── thermal_bgk.hpp   # ✅
│       │           ├── thermal_boundary.hpp # ✅
│       │           └── boussinesq_coupling.hpp # ✅
│       │
│       ├── boundaries/              # 边界处理器
│       │   ├── boundary_registry.hpp #   聚合头文件 ✅
│       │   ├── wall/
│       │   │   ├── bounce_back.hpp   #     ✅
│       │   │   ├── moving_wall.hpp   #     ✅
│       │   │   ├── specular_reflection.hpp # ✅
│       │   │   ├── interpolated_bb.hpp #   ✅
│       │   │   ├── curved_wall.hpp   #     曲面壁面统一接口 ✅
│       │   │   └── partial_bb.hpp    #     ✅
│       │   ├── inlet_outlet/
│       │   │   ├── velocity_inlet/
│       │   │   │   ├── zou_he.hpp    #     ✅
│       │   │   │   ├── nee.hpp       #     ✅
│       │   │   │   ├── regularized.hpp #   ✅
│       │   │   │   └── equilibrium_bc.hpp # ✅
│       │   │   ├── pressure_bc/
│       │   │   │   ├── zou_he.hpp    #     ✅
│       │   │   │   ├── anti_bounce_back.hpp # ✅
│       │   │   │   └── nee.hpp       #     ✅
│       │   │   └── outflow/
│       │   │       ├── zero_gradient.hpp #  ✅
│       │   │       └── convective_outflow.hpp # ✅
│       │   ├── periodic/
│       │   │   └── periodic.hpp      #     ✅
│       │   └── ibm/
│       │       └── ibm_lbm.hpp       #     ✅
│       │
│       ├── communication/           # 域分解与 MPI
│       │   ├── decomposition.hpp    #     ⚠️ 占位
│       │   └── halo_exchange.hpp    #     ⚠️ 占位
│       │
│       ├── physics/                 # 物理模型抽象层
│       │   ├── IPhysicsModel.hpp    #     去模板化接口 ✅
│       │   ├── isothermal_flow.hpp  #     IsothermalFlowModel<L> ✅
│       │   ├── pseudopotential.hpp  #     PseudopotentialModel<L> ✅
│       │   └── thermal_convection.hpp #  ThermalConvectionModel<FL,TL> ✅
│       │
│       ├── pipeline/                # 时间步调度与 Sweep 编排
│       │   ├── time_step_manager.hpp #    ✅
│       │   ├── scheduler.hpp         #    三阶段调度器（多力场）✅
│       │   ├── sweeps.hpp            #    5 种 Sweep 适配器 ✅
│       │   ├── grid_spec.hpp         #    GridSpec 数据结构 ✅
│       │   ├── physics_spec.hpp      #    PhysicsSpec 数据结构 ✅
│       │   ├── material_spec.hpp     #    Material + MaterialTable ✅
│       │   ├── distribution_spec.hpp #    DistributionSpec + CouplingSpec ✅
│       │   ├── simulation_assembly.hpp #  SimulationAssembly ✅
│       │   ├── interaction_registry.hpp # 耦合装配器 ✅
│       │   ├── simulation.hpp        #    Simulation（去模板化）✅
│       │   ├── simulation_timer.hpp  #    总运行时间统计 ✅
│       │   ├── performance_timer.hpp #    性能统计注册表 ✅
│       │   ├── convergence_monitor.hpp #  收敛检测（Absolute + Trend）✅
│       │   └── statistics_convergence_monitor.hpp # 统计收敛检测 ✅
│       │
│       ├── backend/                 # 纯执行器
│       │   ├── policy.hpp           #     ✅
│       │   ├── cpu_serial.hpp       #     ✅
│       │   ├── cpu_omp.hpp          #     ✅
│       │   ├── gpu_cuda.hpp         #     ⚠️ 占位
│       │   └── gpu_hip.hpp          #     ⚠️ 占位
│       │
│       ├── observers/               # 原位分析与诊断探针
│       │   ├── csv_time_series.hpp   #   CsvTimeSeriesObserver 基类 ✅
│       │   ├── observer_output.hpp   #   统一输出管理 ✅
│       │   ├── point_probe.hpp       #   ✅（含 src/）
│       │   ├── momentum_exchange_force.hpp # ✅（MEM 总力计算）
│       │   ├── force_coefficients.hpp #   ✅（Cd, Cl, Cs）
│       │   ├── strouhal_number.hpp   #   ✅（含 src/）
│       │   ├── mass_flow_rate.hpp    #   ✅（含 src/）
│       │   ├── kinetic_energy.hpp    #   ✅（含 src/）
│       │   ├── enstrophy.hpp         #   ✅（含 src/）
│       │   ├── flow_rate.hpp         #   ✅（含 src/）
│       │   ├── time_averaged_field.hpp #  ✅（含 src/）
│       │   ├── line_probe.hpp        #   ✅（含 src/）
│       │   ├── cutting_plane.hpp     #   ✅（含 src/）
│       │   └── performance_observer.hpp #  ✅
│       │
│       ├── preprocessing/           # 离线几何预处理
│       │   ├── stl_parser.hpp        #   ✅（含 src/）
│       │   ├── indicators.hpp        #   6 种指示器 + CSG ✅
│       │   ├── indicator_factory.hpp #   YAML → 指示器工厂 ✅（含 src/）
│       │   ├── bvh.hpp               #   BVH 加速结构 ✅（含 src/）
│       │   ├── voxelizer.hpp         #   体素化 ✅（含 src/）
│       │   ├── link_detector.hpp     #   Cut-link 检测 ✅（含 src/）
│       │   ├── distance_field.hpp    #   全局 SDF ✅
│       │   ├── preprocessing_pipeline.hpp # Zones → 数据契约统一封装 ✅（含 src/）
│       │   ├── grid_from_zones.hpp   #   compute_grid + detect_L0 ✅（含 src/）
│       │   └── zone_flag_mapping.hpp #   boundary_kind → NodeFlag 映射 ✅
│       │
│       └── io/                      # 流场序列化与诊断
│           ├── cli_args.hpp          #   命令行参数解析 ✅（含 src/）
│           ├── logger.hpp            #   日志诊断入口 ✅
│           ├── exporter.hpp          #   流场导出器 ✅（含 src/）
│           ├── vtk_xml.hpp           #   VTK XML (.vti) 写入 ✅（含 src/）
│           ├── async_export.hpp      #   异步后台导出 ✅
│           ├── checkpoint.hpp        #   检查点管理 ✅（含 src/）
│           └── crash_dump.hpp        #   崩溃诊断导出 ✅（含 src/）
│
├── src/                             # 实现文件（.cpp）
│   ├── core/
│   │   └── model_registry.cpp       #   detect_lattice + ModelRegistry::create
│   ├── io/
│   │   ├── checkpoint.cpp
│   │   ├── cli_args.cpp
│   │   ├── crash_dump.cpp
│   │   ├── exporter.cpp
│   │   └── vtk_xml.cpp
│   ├── observers/
│   │   ├── cutting_plane.cpp
│   │   ├── enstrophy.cpp
│   │   ├── flow_rate.cpp
│   │   ├── kinetic_energy.cpp
│   │   ├── line_probe.cpp
│   │   ├── mass_flow_rate.cpp
│   │   ├── observer_output.cpp
│   │   ├── point_probe.cpp
│   │   ├── strouhal_number.cpp
│   │   └── time_averaged_field.cpp
│   ├── pipeline/
│   │   ├── convergence_monitor.cpp
│   │   ├── interaction_registry.cpp
│   │   ├── scheduler.cpp
│   │   ├── simulation.cpp
│   │   └── statistics_convergence_monitor.cpp
│   └── preprocessing/
│       ├── bvh.cpp
│       ├── grid_from_zones.cpp
│       ├── indicator_factory.cpp
│       ├── link_detector.cpp
│       ├── preprocessing_pipeline.cpp
│       ├── stl_parser.cpp
│       └── voxelizer.cpp
│
├── examples/                        # 验证案例（YAML 驱动 + 单入口）
│   ├── CMakeLists.txt
│   ├── main.cpp                     #   统一入口：Simulation::from_yaml() + sim.run()
│   └── configs/                     #   9 个 YAML 案例配置
│       ├── cavity_2d.yaml           #   顶盖驱动流（D2Q9 BGK）
│       ├── cylinder_2d.yaml         #   圆柱绕流（D2Q9 BGK）
│       ├── cylinder_2d_ibb.yaml     #   圆柱绕流 IBB（D2Q9 曲面边界）
│       ├── cylinder_3d_turb.yaml    #   三维湍流圆柱（D3Q19 LES）
│       ├── poiseuille_2d.yaml       #   泊肃叶流（D2Q9 体力驱动）
│       ├── taylor_green_2d.yaml     #   泰勒-格林涡（D2Q9 周期）
│       ├── rayleigh_benard_2d.yaml  #   瑞利-贝纳德对流（D2Q9+D2Q5 热）
│       ├── bubble_rise_2d.yaml      #   气泡上升（D2Q9 Shan-Chen）
│       └── dam_break_2d.yaml        #   溃坝（D2Q9 Shan-Chen）
│
├── tests/                           # 单元测试
│   ├── CMakeLists.txt
│   ├── dummy_test.cpp
│   ├── test_index_lists.cpp
│   ├── test_indexing.cpp
│   ├── test_moment_transform.cpp
│   └── test_neighbor_index.cpp
│
└── tools/
    └── OpenCAL-Studio/              # 交互式可视化应用
```

---

## 三、关键设计决策说明

| 决策 | 内容 | 理由 | 状态 |
|------|------|------|------|
| **提纯 `core/interfaces/`** | `ISweep` 等接口顶置，引入 `ContextTypes` + `ObserverConfig` | 打破双向依赖，POD 结构防范 `IDynamics` 成为上帝头文件 | ✅ |
| **统一共享数据契约** | `NodeFlag` 与 `SurfaceData` 移至 `core` | 冷热单向隔离，补全 `observers` 计算所需数据 | ✅ |
| **`domain/` 命名与三层组织** | 场数据 / 网格拓扑 / 执行元数据三层分离 | LBM 社区避免 "mesh" 一词；`field_storage.hpp` + `field_view.hpp` 替代原 `field.hpp` 单一文件 | ✅ |
| `preprocessing/` 而非 `geometry/` | 语义准确：体素化是离线工具 | 约束 A/B；规避 OpenLB `geometry/` 冷热混入 | ✅ |
| `communication/` 独立 | 负责物理分解 | 逻辑上解耦计算，物理上结合后端 | ⚠️ 占位 |
| `pipeline/` 独立 | 调度逻辑有专属位置 | 支持 LBM 特有的碰撞-迁移-通信复杂重叠时序控制 | ✅ |
| **显式单位转换** | `core/unit_conversion.hpp` | 避免 LBM 新手最常见的初始化错误 | ✅ |
| **强类型配置驱动** | ConfigWeave + `core/config_utils.hpp` | YAML schema 为单一定义源；编译期键值校验；`get_val_or<T>()` 类型安全访问 | ✅ |
| **统一异常与零开销断言** | `assert_policy.hpp` + `safety_guards.hpp` | Debug 断言 + Release 宏消除；热路径安全守卫采用位掩码归约 | ✅ |
| **边界条件的三维正交分类** | 按物理类型（WHAT）→ 实现技术（HOW）→ 几何精度（WHERE）三层组织 | 新物理类型或新实现技术可独立扩展 | ✅ |
| **碰撞步骤的 5 可替换点模型** | `dynamics/` 按碰撞步骤的注入点组织 | `relaxation/` 替代原 `collision/` 精确描述内容 | ✅ |
| **Gather-then-Collapse 两阶段模板** | 所有碰撞算子（BGK→Cumulant）共享统一的 Gather 阶段 | Pull 模式下 Gather 和 Collapse 的融合是物理必然 | ✅ |
| **碰撞前/后钩子** | `IDynamics` 提供 `pre_collision_hook` / `post_collision_hook` | Shan-Chen、IBM 等场景；默认空实现零开销 | ✅ |
| **SGS 装饰器模板** | `SgsDecorator<CollisionOp, SgsModel>` 编译期组合 | 消除 M×N 组合爆炸，编译器内联零虚函数开销 | ✅ |
| **Scheduler 三阶段调度** | Phase A → B1 → B2 → B3 → C，B1 在 Halo 通信前 | Pull 方案边界先于碰撞的物理硬约束；B2 与通信重叠 | ✅ |
| **稳定性守卫嵌入碰撞循环** | `ASSERT_LBM_STABLE_MASK` 宏在 Collapse 阶段寄存器内检查 | 零额外访存；`last_error_mask()` 汇总至 Scheduler | ✅ |
| **core 四层架构** | 最底层 → 工具层 → 配置工具层 → 接口层 & 注册基础设施 | 严格单向依赖，最底层零依赖 | ✅ |
| **安全守卫归 core 所有** | `LBM_HOT_ASSERT` / `ASSERT_LBM_STABLE_MASK` 从 `io/logger.hpp` 提取 | 消除热路径模块对 IO 的非必要依赖 | ✅ |
| **所有扩展点集中 `core/interfaces/`** | IObserver 从 `observers/interface.hpp` 迁移至 `core/interfaces/IObserver.hpp` | 满足约束 C；原 `observers/interface.hpp` 已移除 | ✅ |
| **neighbor_index 按使用场景分层** | 内部节点 `NeighborOffsets::gather_offset[Q]` 纯加法；外部节点 `neighbor_index()` 坐标运算 | > 90% 节点走快速路径，< 10% 支付坐标运算开销 | ✅ |
| **ForceField 多力场支持** | Scheduler 使用 `std::vector<ForceView>` 管理多个力场 | 支持多分布多力场（多相流+热对流等） | ✅ |
| **MacroField 单缓冲并发契约** | Phase B 中禁止跨节点读取 MacroField | 无重叠地址的并发写入安全；跨节点读会产生 Data Race | ✅ |
| **TimeStepManager 分离** | parity 翻转和 step 递增从 Scheduler 提取至独立类 | 时间状态管理不属于 Sweep 编排职责 | ✅ |
| **IObserver::process(step, parity)** | Observer 接口接收 `parity` 参数，const 修饰 | 消除子类自行猜测 parity 的隐式契约；编译器强制只读 | ✅ |
| **CsvTimeSeriesObserver 基类** | interval + CSV 文件头 + 行格式化公共逻辑（原名 observer_base.hpp） | 新增 Observer 从 ~45 行缩减到 ~15 行 | ✅ |
| **Observer 通过 ComponentFactory 注册** | `ComponentFactory<IObserver, const ObserverConfig&>` 按名称创建 | YAML 中声明 Observer，compile() 中根据类型名构造对应 Config 子类并注入运行时引用 | ✅ |
| **ObserverConfig 结构体体系** | 类型化配置结构体（PointProbeConfig 等），lambda downcast 还原 | Observer 构造参数类型安全；避免 `map<string, variant>` 的运行时类型擦除 | ✅ |
| **Lattice opp 编译期推导** | `make_opp.hpp` constexpr 函数从 cx/cy/cz 自动生成 | 消除手工编码的维护风险；编译期完备性断言 | ✅ |
| **NodeFlag COUNT 哨兵 + std::array** | `IndexLists` 使用 `std::array<vector<Index>, COUNT>` | 编译期数组大小确定；连续枚举值无空洞 | ✅ |
| **X-macro 格子系统** | `lattice_defs.hpp` 单一格子定义点 + `dispatch_by_lattice` | 新增格子只需加一行；运行时 tag → 编译期类型零开销分发 | ✅ |
| **LatticeFactory 集中工厂** | `create_pdf_view()` / `create_fluid_dynamics()` / `create_scalar_dynamics()` | 消除各处重复的 `dispatch_by_lattice` 样板 | ✅ |
| **ComponentFactory + ComponentRegistrar** | 静态注册器模式，头文件 include 即注册 | 零手动注册代码；新增组件只需加一行 `OPENCAL_REGISTER` 或 `ComponentRegistrar` | ✅ |
| **ModelRegistry + ModelRegistrar** | 双键 `(model_name, LatticeTag)` → 模型工厂 | 运行时按 YAML 创建模型；格子感知但接口去模板化 | ✅ |
| **Simulation 去模板化** | `Simulation` 无 `<Lattice>` 模板参数 | 格子类型完全由 YAML 配置决定；用户 C++ 侧无需声明格子类型 | ✅ |
| **SimulationAssembly** | 所有分布平等，无主次之分；PdfView<L> 通过 std::any 擦除 | 原生支持多分布多物理场；热路径零开销（碰撞核编译期内联） | ✅ |
| **IPhysicsModel 去模板化** | 接口无模板参数；格子多样性由 `DistributionSpec` 承载 | 模型可运行时选择和组合；格子知识在具体模板实现类内部保留 | ✅ |
| **InteractionRegistry** | 将 `CouplingSpec` 声明翻译为实际 Sweep | 新增耦合类型只需扩展此类，不碰 `compile()` | ✅ |
| **预处理 4 阶段管道** | Phase 1 解析 → Phase 2 BVH → Phase 3 体素化 → Phase 4 Link 检测 | BVH 是工业可用性的临界优化 | ✅ |
| **grid_from_zones 独立模块** | `compute_grid()` 和 `detect_L0_from_zones()` 从 simulation.hpp 提取 | L0 自动检测 + 分辨率驱动网格计算；独立的关注点 | ✅ |
| **Material 系统** | 命名物性包 `Material` + `MaterialTable`；每细胞携带 `material_id` | 物性按材料组织而非按区域；模型可查询局部属性（粘度、温度等） | ✅ |
| **架构扁平化重构** | 移除 `continuous/` 和 `discrete/` 模块，子模块提升至 `OpenCAL/` 顶层 | 消除冗余的 `lbm/` 层级 | ✅ |
| **ConfigWeave 直接集成** | 配置加载、校验、访问全部通过 ConfigWeave + `config_utils.hpp`；旧 `io/config.hpp`（LBMConfig/ZoneConfig）已弃用 | 消除中间包装层；schema → 代码生成 → 编译期校验，闭环 | ✅ |
| **Crash Dump + Checkpoint 完整实现** | `crash_dump.hpp` + `checkpoint.hpp` 均有完整实现和 src/ 文件 | 崩溃诊断和断点续跑是 HPC 的基本可靠性契约 | ✅ |
| **VTK legacy → VTK XML 迁移完成** | `vtk_xml.hpp` 实现 .vti 格式写入 | 无 2GB 上限，支持压缩 | ✅ |
| **YAML 驱动示例** | 9 个案例共用一个 `main.cpp`，各自有独立的 YAML 配置文件 | 去模板化 Simulation 使案例配置可脱离 C++ 编译 | ✅ |

---

## 四、框架数据流（程序启动到稳定运行）

### 4.1 初始化阶段（冷路径）

```
[examples/main.cpp]
       │
       ├─ io::CliArgs  解析 --config, --output 等命令行参数
       │
       ├─ paramweave::Parameter::load(config.yaml)  ← YAML 解析 + schema 校验
       │       └─ 内部依据 schema/lbm_parameters.yaml 校验类型/范围/枚举
       │
       ├─ Simulation::from_yaml(params.view(), "cavity")  ← 去模板化总入口
       │   │
       │   ├─ ── 模型选择 ──
       │   │   └─ ModelRegistry::create("IsothermalFlow", config)
       │   │       ├─ detect_lattice(config)  ← Physics.Lattice 或 Zones AABB 推断
       │   │       └─ model->configure(full_config)  ← 提取 Physics.* 和 Materials.* 参数
       │   │
       │   ├─ ── 网格计算 ──
       │   │   └─ compute_grid(zones, resolution, L0_phys)
       │   │       ├─ detect_L0_from_zones()  ← 从几何图元自动检测特征长度
       │   │       └─ Dx = L0 / resolution; N = round(extent / Dx) + 1
       │   │
       │   ├─ ── 物理推导 ──
       │   │   └─ model->derive_physics(grid)  ← τ = 3ν + 0.5; ν = u_lbm * L_lb / Re
       │   │
       │   └─ ── 执行配置 ──
       │       └─ ExecutionSpec::from_view(config)  ← Backend, Convergence, Observers
       │
       └─ Simulation::compile()  ← Simulation::run() 内部调用
           │
           ├─ ── 阶段 1: 几何预处理（PreprocessingPipeline）──
           │   ├─ add_zones_to_pipeline() → YAML zones → add_zone() → indicator
           │   └─ PreprocessingPipeline::execute()
           │       ├─ Voxelizer → FlagField
           │       ├─ LinkDetector → SurfaceData（若需要 IBB）
           │       └─ 构建 IndexLists（inner/outer 分离）
           │
           ├─ ── 阶段 2: 材料系统 ──
           │   └─ 解析 Materials → MaterialTable；映射 zone→material_id
           │
           └─ ── 阶段 3: 仿真装配（SimulationAssembly）──
               ├─ 按 DistributionSpec 分配 PdfView + MacroView + ForceView + ScalarView
               ├─ LatticeFactory::create_pdf_view / create_fluid_dynamics（集中工厂）
               ├─ model->init_fields() （恢复 typed PdfView，冷路径 < 5 次 any_cast）
               ├─ 创建碰撞 Sweep（BackendDynamicsSweep<CpuSerial|CpuOmp>）
               ├─ InteractionRegistry.apply(couplings) → 注册伪势力/Boussinesq Sweep
               ├─ 创建边界 Sweep（ComponentFactory<IBoundaryProcessor>）
               ├─ 创建 Observer（ComponentFactory<IObserver>）
               ├─ 收敛检测（Absolute / Trend / Statistics）
               └─ model->assemble() 逃生舱
```

### 4.2 时间推进阶段（热路径）

Scheduler 每个时间步按**三阶段调度模型**执行：

```
Scheduler::execute_step():
│
├─ 遍历清空所有 ForceView  ← 每步清零（支持多力场）
│
├─ Phase A: PRE-COLLISION   ← Shan-Chen 交互力、Boussinesq 浮力等
│   └─ PreCollisionSweep::execute()
│
├─ Phase B: COLLISION
│   ├─ B1: BOUNDARIES FIRST  ← Pull 硬约束，Halo 通信前
│   │   └─ BoundarySweep::execute()
│   ├─ beginHaloExchange()   ← B1 之后发起非阻塞通信
│   ├─ B2: INNER COLLISION   ← BackendDynamicsSweep（与通信重叠）
│   │   └─ 内嵌稳定性归约 (ASSERT_LBM_STABLE_MASK → last_error_mask)
│   ├─ endHaloExchange()
│   └─ B3: OUTER COLLISION   ← 依赖 Halo 数据
│
├─ Phase C: POST-COLLISION  ← IBM 体力修正、温度壁面边界等
│   └─ PostCollisionSweep::execute()
│
├─ 稳定性归约汇总  ← 收集各 Sweep 的 last_error_mask
│   └─ if (err_mask) → CrashDump + rollback / abort
│
├─ TimeStepManager::advance()  ← parity 翻转 + step 递增
│
└─ 周期性 Observers (每 N 步)
    ├─ ConvergenceMonitor / StatisticsConvergenceMonitor::process()
    ├─ ForceCoefficients::process()
    ├─ ObserverOutput::write_vti_snapshot()  (VTI 快照)
    └─ CheckpointManager::save()
```

---

## 五、开放设计问题与已知局限

以下问题已识别但尚无确定性的架构方案。

### Q1: 强 Scaling 下的 Halo 重叠效率退化

状态：开放。GPU 后端中 CUDA stream 管理的重叠语义待决策。

### Q2: 不可压缩 LBM 变体的架构位置

状态：开放。`IPhysicsModel` 可在 `derive_physics` 中切换密度定义。

### Q3: 对称性保持的 Cache Blocking 遍历序

状态：开放。当前实现默认 Morton 序，在每个物理 Block 内部独立生成遍历序。

### Q4: Observer `const` 正确性

状态：已解决。`IObserver::process(step, parity) const` + `mutable ofstream` 方案已采纳。

### Q5: 多 GPU 节点内的域分解策略

状态：开放。`gpu_cuda.hpp` 和 `gpu_hip.hpp` 仍为占位。

### Q6: 动态 AMR 与约束 B 的权衡

状态：开放。`block_forest.hpp` 已预留八叉树父子关系接口。约束 B 已注明"预留受控的运行时重构建钩子"。

### Q7: 边界条件与湍流模型的相互作用

状态：开放。当前通过 `NodeContext` 存储原始 τ 供边界处理器使用。

### Q8: 密度漂移 (Density Drift) 的框架级缓解

状态：开放。`mass_flow_rate.hpp` Observer 可检测质量不守恒，但暂无自动修正。

### Q9: 多组分多相流的完整实现

状态：部分实现。PseudopotentialModel 支持单组分多相流。双组分模型（TwoComponentModel）和多组分耦合（DragForce）已在 `component_centric_architecture.md` 中设计，待实现。

### Q10: 自由能 (Free Energy) 和 Color-Gradient 多相流模型

状态：开放。`dynamics/multiphase/` 中预留了 `free_energy/` 和 `color_gradient/` 子目录。

### Q11: Species 传输和 Passive Scalar 模型

状态：开放。`dynamics/multi_distribution/` 中预留了子目录。

### Q12: Entropic 碰撞算子

状态：开放。`dynamics/relaxation/entropic.hpp` 待实现。

---

*（本文档持续演进，上述问题的决策应记录在设计文档中，决议后移至对应章节并从此列表中移除。）*
