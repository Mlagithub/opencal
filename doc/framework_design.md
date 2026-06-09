# 工业级 LBM 求解器框架设计文档

**最后同步代码日期：** 2026-06-08（与 `dev/refactor` 分支同步）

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

整个框架按**层次**而非简单按功能划分，共 11 个模块（新增 `physics/` 独立子系统）：

---

### 1. `core` — 编译期基础底座与核心契约

**功能**：提供整个求解器最底层的物理常量、数值类型、共享数据契约、运行时安全守卫以及所有顶层扩展点接口。集中暴露 5 个接口 + 2 个数据契约 + 4 组基础工具，打破其余模块间的循环依赖。

**内部分层**：core 的内容按使用频率和依赖方向分为三层：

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
│   ├── unit_conversion.hpp    物理↔格子单位转换 ✅
│   └── geometry_data/         冷热共享数据契约 ✅
│
└── ── 接口层：所有扩展点（约束 C）──
    └── interfaces/             ISweep, IDynamics, IBoundaryProcessor, IObserver,
                                ContextTypes, ObserverConfig ✅
```

最底层可被所有模块零代价包含，工具层引入轻量依赖，接口层依赖最底层和工具层但不依赖任何运行时模块。三层之间严格单向依赖。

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

- **`unit_conversion.hpp`**：物理单位与格子单位转换映射。✅ 已实现。

  提供 `PhysicalParams` ↔ `LatticeParams` 的完整转换：dx、dt、τ、ω 均自动计算。使用冷路径断言验证 τ > 0.5 和 Ma < c_s。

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

**向后兼容**：`dynamics/collision/bgk.hpp` 保留为重定向头文件（`#include <OpenCAL/dynamics/relaxation/bgk.hpp>`），4 行。

---

#### 3.3 体力施加方案 (`force/`) — 可替换点 ④

| 力方案 | 文件 | 状态 |
|--------|------|------|
| **Guo 格式** | `force/guo.hpp` | ✅ 已实现 |
| **EDM** | `force/edm.hpp` | ✅ 已实现 |
| **简单速度偏移** | `force/velocity_shift.hpp` | ✅ 已实现 |
| **Boussinesq 浮力** | `force/boussinesq.hpp` | ✅ 已实现 |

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
| **Shan-Chen (伪势)** | `multiphase/shan_chen/` | ✅ 已实现（pseudopotential + interaction_force） |
| **Free Energy** | `multiphase/free_energy/` | ❌ 待实现 |
| **Color-Gradient (R-K)** | `multiphase/color_gradient/` | ❌ 待实现 |

Shan-Chen 实现包含 4 种 EOS：ShanChenEOS、CarnahanStarlingEOS、VanDerWaalsEOS、PengRobinsonEOS。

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

`boundary_registry.hpp`：统一管理所有边界子实例的注册。⚠️ 已存在但功能有限——当前仅做 include 聚合，尚未实现基于 `ComponentFactory` 的字符串→实例注册表模式（计划在后续重构中实现）。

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
- ForceField 引用管理（每步清零）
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

#### 6.4 SimulationBuilder（`simulation.hpp` 内部类）

✅ `SimulationBuilder` + `SimulationAssembly` + `Simulation` 均位于 `simulation.hpp`（~877 行），不拆分。重构后 `detail::make_*` 已删除，Physics 解析已移入 `physics/` 模块，组件创建统一走 `ComponentFactory::create()`。详见 `docs/design_analysis_simulation_hpp.md`。

---

#### 6.5 收敛与稳定性检测 (`convergence_monitor.hpp`)

✅ 已实现。`ConvergenceMonitor` 实现了 `IObserver` 接口，支持两种模式：
- **Absolute**：max |u^n - u^{n-1}| < tol
- **Trend**：残差衰减趋势检测

稳定性守卫（NaN/负密度/马赫数检测）已嵌入碰撞 Collapse 阶段，通过 `ASSERT_LBM_STABLE_MASK` 宏实现。收敛检测作为周期性 Observer 独立运行，与稳定性守卫解耦。

---

#### 6.6 性能统计 (`performance_timer.hpp` + `simulation_timer.hpp`)

- **`performance_timer.hpp`**：✅ 已实现。`PerformanceRegistry` + `PerformanceObserver`：按 Sweep 分类统计时间、MLUPS 计算、CSV 导出。
- **`simulation_timer.hpp`**：✅ 已实现。`SimulationTimer`：总运行时间统计 + MLUPS 报告。

---

#### 6.7 与其余模块的交互矩阵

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

### 7. `backend` — 纯并行执行器（对物理无知）

**功能**：抹平 CPU/GPU 差异，将 Lambda 应用到 IndexList 上。

**子模块**：

- **`policy.hpp`**：统一 Backend Policy 接口。✅ 已实现。
- **`cpu_serial.hpp`**：CPU 串行后端。✅ 已实现。
- **`cpu_omp.hpp`**：CPU OpenMP 并行后端。✅ 已实现。
- **`gpu_cuda.hpp`**：CUDA GPU 后端。⚠️ 占位。
- **`gpu_hip.hpp`**：HIP GPU 后端。⚠️ 占位。

---

### 8. `observers` — 原位分析与诊断探针

**功能**：在运行时非侵入地提取工程宏观量和诊断信号。

**设计原则**：
- **只读约束**（编译器强制）：`process(step, parity) const`
- **时间序列基类**：`CsvTimeSeriesObserver` 基类集中管理 interval + CSV 文件头 + 行格式化
- **公式可追溯**：涉及 LBM 特定算法的 Observer 标注文献引用和符号约定

---

#### 8.1 公共基类 (`observer_base.hpp`)

✅ 已实现。`CsvTimeSeriesObserver` 基类。

---

#### 8.2 气动力观测器

| Observer | 文件 | 状态 |
|----------|------|------|
| **Drag Force（总力）** | `drag_force.hpp` | ✅ 已实现（保留向后兼容，与 momentum_exchange_force 共存） |
| **Momentum Exchange Force** | `momentum_exchange_force.hpp` | ✅ 已实现（改名自 drag_force，MEM 总力计算） |
| **Force Coefficients (Cd/Cl/Cs)** | `force_coefficients.hpp` | ✅ 已实现 |
| **Strouhal Number** | `strouhal_number.hpp` | ✅ 已实现（滑动窗口 FFT，在线输出 St） |

---

#### 8.3 守恒量监控（LBM 健康诊断）

| Observer | 文件 | 状态 |
|----------|------|------|
| **Mass Flow Rate** | `mass_flow_rate.hpp` | ✅ 已实现 |
| **Kinetic Energy** | `kinetic_energy.hpp` | ✅ 已实现 |
| **Enstrophy** | `enstrophy.hpp` | ✅ 已实现 |

---

#### 8.4 点采样与截面探针

| Observer | 文件 | 状态 |
|----------|------|------|
| **Point Probe** | `point_probe.hpp` | ✅ 已实现（支持多点批量采样） |
| **Flow Rate（截面流率）** | `flow_rate.hpp` | ✅ 已实现 |
| **Line Probe（线段采样）** | `line_probe.hpp` | ✅ 已实现 |
| **Cutting Plane（二维截面）** | `cutting_plane.hpp` | ✅ 已实现 |

---

#### 8.5 运行时统计

| Observer | 文件 | 状态 |
|----------|------|------|
| **Time Averaged Field** | `time_averaged_field.hpp` | ✅ 已实现（RANS 统计：⟨u⟩ + u_rms） |
| **Performance Observer** | `performance_observer.hpp` | ✅ 已实现 |

---

#### 8.6 Observer 输出的统一管理 (`observer_output.hpp`)

✅ 已实现。`ObserverOutput` 类：统一管理 CSV/VTI 输出目录，支持 VTI snapshot 注册和写入。

---

#### 8.7 Observer 配置结构体 (`core/interfaces/ObserverConfig.hpp`)

✅ 已实现。定义类型化配置结构体体系：
- `ObserverConfig`（基类：interval + output_path）
- `MacroObserverConfig`、`GridObserverConfig`
- `PointProbeConfig`、`EnstrophyConfig`、`TimeAveragedFieldConfig`、`CuttingPlaneConfig`
- `PdfObserverConfig`、`ForceCoefficientsConfig`、`MomentumExchangeConfig`
- `NodeListObserverConfig`、`MassFlowRateConfig`、`FlowRateConfig`
- `StrouhalNumberConfig`

各 Observer 子类通过继承对应的 Config 结构体获取类型安全参数，lambda 内部 downcast 还原。

---

### 9. `preprocessing` — 离线几何预处理（冷路径）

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

- **`indicator_factory.hpp`**：从 YAML 创建指示器的工厂函数。✅ 已实现。
- **`bvh.hpp`**：三角面 BVH 加速结构。✅ 已实现（含 src/ 实现文件）。
- **`voxelizer.hpp`**：射线求交 + binary inside/outside 判定。✅ 已实现（含 src/ 实现文件）。
- **`link_detector.hpp`**：Cut-Link 检测 → `SurfaceData`。✅ 已实现（含 src/ 实现文件）。
- **`distance_field.hpp`**：全局 SDF 计算（可选，供 IBM 使用）。✅ 已实现。
- **`preprocessing_pipeline.hpp`**：Zones → FlagField + SurfaceData + IndexLists 统一封装。✅ 已实现（含 src/ 实现文件）。

**注意**：此前文档中的 `box_builder.hpp` 不存在——其功能（AABB + padding → DomainBox）已整合到 `preprocessing_pipeline` 和 `simulation.hpp` 的 `compute_grid()` 自由函数中。

---

### 10. `io` — 流场序列化与诊断基础设施

**功能**：流场数据的序列化与反序列化（导出、重启、崩溃诊断）、配置参数管理、日志诊断、命令行参数解析。

---

#### 10.1 流场导出

| 格式 | 文件 | 状态 | 说明 |
|------|------|------|------|
| **VTK XML ImageData (.vti)** | `io/vtk_xml.hpp` | ✅ 已实现 | 无 2GB 限制，支持压缩 |
| **流场导出器** | `io/exporter.hpp` | ✅ 已实现 | 支持标量/矢量场注册、VTI 写出 |
| **异步导出** | `io/async_export.hpp` | ✅ 已实现 | 后台线程序列化，不阻塞时间步循环 |

---

#### 10.2 检查点与重启 (`checkpoint.hpp`)

✅ 已实现（含 src/ 实现文件）。

`CheckpointManager` 类：保存/恢复 PdfField（两个 parity）+ MacroField + FlagField + TimeStepManager。支持二进制格式读写、自动目录管理。

---

#### 10.3 崩溃诊断导出 (`crash_dump.hpp`)

✅ 已实现（含 src/ 实现文件）。

`CrashDump` 类：稳定性守卫触发后自动导出：
1. PdfField（两个 parity 的原始二进制）
2. MacroField + FlagField + ForceField（VTI 格式）
3. `metadata.txt`（人类可读崩溃报告：步数、时间戳、违规类型）

---

#### 10.4 配置管理 — ParamWeave 直接集成

运行时参数配置与管理完全通过 **ParamWeave** 库实现。配置流程如下：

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

Physics:
  Re:       { type: number, required: true,  min: 0.0 }
  LatticeVelocity: { type: number, required: false, default: 0.05 }
  Ra:       { type: number, required: false }    # 仅热对流需要

Execution:
  MaxSteps: { type: int64,  required: false, default: 10000 }
  Backend:  { type: string, required: false, default: "CpuSerial",
              enum: ["CpuSerial", "CpuOmp"] }
```

`type: view` 标记的 section（如 `Zones`）是结构容器或动态数组，其内部 schema 在注释中说明而非作为扁平叶节点。

##### 编译期键生成

Schema 通过 ParamWeave 工具链编译生成 `build/generated/include/OpenCAL/config/lbm_keys.hpp`。生成的键类型为编译期强类型，例如：

```cpp
namespace paramweave {
    using PhysicsReKey              = Key<number, "Physics.Re">;
    using PhysicsLatticevelocityKey = Key<number, "Physics.LatticeVelocity">;
    using PhysicsRaKey              = Key<number, "Physics.Ra">;
    using DomainDxKey               = Key<number, "Domain.Dx">;
    // ... 所有 schema 中定义的参数
}
```

##### 运行时使用

所有示例通过 `paramweave::Parameter` 进行配置加载和访问：

```cpp
paramweave::Parameter params;
params.load(args.config_path());                                // 加载 YAML + 校验
double Re    = params.get<paramweave::PhysicsReKey>();           // 必需参数（缺失则异常）
double u_lbm = params.get_or<paramweave::PhysicsLatticevelocityKey>(0.05); // 可选参数 + 默认值
auto view    = params.view();                                   // cfg::View（供 from_view 使用）
```

`Parameter::load()` 内部根据 schema 自动校验：
- 类型匹配（number 不能接受字符串）
- 范围约束（min/max）
- 枚举约束（Backend 必须是 "CpuSerial" 或 "CpuOmp"）
- 必需参数存在性

##### `cfg::View` 与 `from_view`

`params.view()` 返回 `cfg::View`，传递给 `Simulation::from_view()`。`simulation.hpp` 内部通过 `root_view.lookup("Physics.Re")`、`root_view.subobj("Zones")` 等方式访问配置树。Zones 数组的解析（遍历 zone 对象 → 创建 indicator → 计算网格）在 `simulation.hpp` 的 `compute_grid()` 和 `add_zones_to_pipeline()` 自由函数中完成。

##### 与 `simulation.hpp` 的耦合

当前 `from_yaml()` 通过 `ComponentFactory<IPhysicsModel>::create()` 创建模型，`configure()` 和 `derive_physics()` 已移入 `physics/` 模块，`simulation.hpp` 仅负责管线装配。

##### 已弃用的文件

`io/config.hpp`（`LBMConfig` + `ZoneConfig` 类）是遗留代码，当前**未被任何示例或头文件引用**。其部分功能（如维度感知的包围盒计算）实际上已在 `simulation.hpp` 的 `compute_grid()` 中重新实现。该文件将在后续清理中移除。

---

#### 10.5 命令行参数 (`cli_args.hpp`)

✅ 已实现（含 src/ 实现文件）。`CliArgs` 类：解析 `--config`、`--output`、`--help` 等标准参数。

---

#### 10.6 日志诊断 (`logger.hpp`)

✅ 已实现。`init_lbm_logger()` 配置 LogStream 异步文件写入 + 轮转。热路径安全守卫宏已提取至 `core/safety_guards.hpp`。

---

## 二、目录组织结构

以下反映当前 `dev/refactor` 分支的实际文件布局（2026-06-08 同步）。

```text
opencal++/
├── CMakeLists.txt
├── schema/
│   └── lbm_parameters.yaml        # ParamWeave schema 定义（生成 lbm_keys.hpp）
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
│       │   ├── component_factory.hpp#   ComponentFactory 模板 ✅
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
│       │   ├── collision/
│       │   │   └── bgk.hpp          #   向后兼容重定向（→ relaxation/bgk.hpp）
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
│       │   │   └── boussinesq.hpp   #     ✅
│       │   ├── sgs/
│       │   │   ├── sgs_decorator.hpp #    ✅
│       │   │   ├── smagorinsky.hpp  #     纯模型 ✅
│       │   │   ├── smagorinsky_dynamics.hpp # 特化（SmagorinskyBgk 等）✅
│       │   │   ├── wale.hpp         #     纯模型 ✅
│       │   │   └── wale_dynamics.hpp #    特化（WaleBgk 等）✅
│       │   ├── multiphase/
│       │   │   └── shan_chen/
│       │   │       ├── pseudopotential.hpp # 4 种 EOS ✅
│       │   │       └── interaction_force.hpp # ✅
│       │   └── multi_distribution/
│       │       └── thermal/
│       │           ├── thermal_equilibrium.hpp # ✅
│       │           ├── thermal_macroscopic.hpp # ✅
│       │           ├── thermal_bgk.hpp   # ✅
│       │           └── thermal_boundary.hpp # ✅
│       │
│       ├── boundaries/              # 边界处理器
│       │   ├── boundary_registry.hpp #   聚合头文件 ⚠️（待升级为注册表）
│       │   ├── wall/
│       │   │   ├── bounce_back.hpp   #     ✅
│       │   │   ├── moving_wall.hpp   #     ✅
│       │   │   ├── specular_reflection.hpp # ✅
│       │   │   ├── interpolated_bb.hpp #   ✅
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
│       ├── pipeline/                # 时间步调度与 Sweep 编排
│       │   ├── time_step_manager.hpp #    ✅
│       │   ├── scheduler.hpp         #    三阶段调度器（含 halo/crash/rollback）✅
│       │   ├── sweeps.hpp            #    5 种 Sweep 适配器 ✅
│       │   ├── simulation.hpp        #    Simulation<Lattice> + SimulationBuilder + SimulationAssembly ✅ 已重构
│       │   ├── simulation_timer.hpp  #    总运行时间统计 ✅
│       │   ├── performance_timer.hpp #    性能统计注册表 + PerformanceObserver ✅
│       │   └── convergence_monitor.hpp #  收敛检测（IObserver 实现）✅
│       │
│       ├── backend/                 # 纯执行器
│       │   ├── policy.hpp           #     ✅
│       │   ├── cpu_serial.hpp       #     ✅
│       │   ├── cpu_omp.hpp          #     ✅
│       │   ├── gpu_cuda.hpp         #     ⚠️ 占位
│       │   └── gpu_hip.hpp          #     ⚠️ 占位
│       │
│       ├── observers/               # 原位分析与诊断探针
│       │   ├── observer_base.hpp     #   CsvTimeSeriesObserver 基类 ✅
│       │   ├── observer_output.hpp   #   统一输出管理 ✅
│       │   ├── interface.hpp         #   聚合头文件 ✅
│       │   ├── point_probe.hpp       #   ✅（含 src/）
│       │   ├── drag_force.hpp        #   ✅（向后兼容保留）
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
│       │   └── preprocessing_pipeline.hpp # Zones → 数据契约统一封装 ✅（含 src/）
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
│   │   └── scheduler.cpp
│   └── preprocessing/
│       ├── bvh.cpp
│       ├── indicator_factory.cpp
│       ├── link_detector.cpp
│       ├── preprocessing_pipeline.cpp
│       ├── stl_parser.cpp
│       └── voxelizer.cpp
│
├── examples/                        # 9 个验证案例
│   ├── cavity_2d/                   # 顶盖驱动流（D2Q9 BGK）
│   ├── cylinder_2d/                 # 圆柱绕流（D3Q19 BGK）
│   ├── cylinder_2d_ibb/             # 圆柱绕流 IBB（D2Q9 曲面边界）
│   ├── cylinder_3d_turb/            # 三维湍流圆柱（D3Q19 LES）
│   ├── poiseuille_2d/               # 泊肃叶流（D2Q9 体力驱动）
│   ├── taylor_green_2d/             # 泰勒-格林涡（D2Q9 周期）
│   ├── rayleigh_benard_2d/          # 瑞利-贝纳德对流（D2Q9+D2Q5 热）
│   ├── bubble_rise_2d/              # 气泡上升（D2Q9 Shan-Chen）
│   └── dam_break_2d/                # 溃坝（D2Q9 Shan-Chen）
│
├── tests/                           # 单元测试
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
| **强类型配置驱动** | `paramweave::Parameter` + schema 生成的编译期键类型 | YAML schema 为单一定义源；编译期键值校验；`get<KeyType>()` 类型安全访问 | ✅ |
| **统一异常与零开销断言** | `assert_policy.hpp` + `safety_guards.hpp` | Debug 断言 + Release 宏消除；热路径安全守卫采用位掩码归约 | ✅ |
| **边界条件的三维正交分类** | 按物理类型（WHAT）→ 实现技术（HOW）→ 几何精度（WHERE）三层组织 | 新物理类型或新实现技术可独立扩展 | ✅ |
| **碰撞步骤的 5 可替换点模型** | `dynamics/` 按碰撞步骤的注入点组织 | `relaxation/` 替代原 `collision/` 精确描述内容 | ✅ |
| **Gather-then-Collapse 两阶段模板** | 所有碰撞算子（BGK→Cumulant）共享统一的 Gather 阶段 | Pull 模式下 Gather 和 Collapse 的融合是物理必然 | ✅ |
| **碰撞前/后钩子** | `IDynamics` 提供 `pre_collision_hook` / `post_collision_hook` | Shan-Chen、IBM 等场景；默认空实现零开销 | ✅ |
| **SGS 装饰器模板** | `SgsDecorator<CollisionOp, SgsModel>` 编译期组合 | 消除 M×N 组合爆炸，编译器内联零虚函数开销 | ✅ |
| **Scheduler 三阶段调度** | Phase A → B1 → B2 → B3 → C，B1 在 Halo 通信前 | Pull 方案边界先于碰撞的物理硬约束；B2 与通信重叠 | ✅ |
| **稳定性守卫嵌入碰撞循环** | `ASSERT_LBM_STABLE_MASK` 宏在 Collapse 阶段寄存器内检查 | 零额外访存；`last_error_mask()` 汇总至 Scheduler | ✅ |
| **core 三层架构** | 最底层（types + constants + safety_guards + assert_policy + timer）→ 工具层 → 接口层 | 最底层零依赖，工具层轻量依赖，接口层单向依赖 | ✅ |
| **安全守卫归 core 所有** | `LBM_HOT_ASSERT` / `ASSERT_LBM_STABLE_MASK` 从 `io/logger.hpp` 提取 | 消除热路径模块对 IO 的非必要依赖 | ✅ |
| **所有扩展点集中 `core/interfaces/`** | `IObserver` 从 `observers/interface.hpp` 迁移至 `core/interfaces/IObserver.hpp` | 满足约束 C；`observers/interface.hpp` 保留为聚合头文件 | ✅ |
| **neighbor_index 按使用场景分层** | 内部节点 `NeighborOffsets::gather_offset[Q]` 纯加法；外部节点 `neighbor_index()` 坐标运算 | > 90% 节点走快速路径，< 10% 支付坐标运算开销 | ✅ |
| **ForceField 分配决策提升至 Builder** | 检查所有注册组件后统一决策 | IBM、Shan-Chen、显式体力共用一个 ForceField | ✅ |
| **MacroField 单缓冲并发契约** | Phase B 中禁止跨节点读取 MacroField | 无重叠地址的并发写入安全；跨节点读会产生 Data Race | ✅ |
| **TimeStepManager 分离** | parity 翻转和 step 递增从 Scheduler 提取至独立类 | 时间状态管理不属于 Sweep 编排职责 | ✅ |
| **IObserver::process(step, parity)** | Observer 接口接收 `parity` 参数，const 修饰 | 消除子类自行猜测 parity 的隐式契约；编译器强制只读 | ✅ |
| **CsvTimeSeriesObserver 基类** | interval + CSV 文件头 + 行格式化公共逻辑 | 新增 Observer 从 ~45 行缩减到 ~15 行 | ✅ |
| **DragForce → MomentumExchangeForce + ForceCoefficients** | 底层 MEM 总力 + 上层投影到 Cd/Cl/Cs | `drag_force.hpp` 保留向后兼容；`force_coefficients.hpp` 输出气动力系数 | ✅ |
| **ObserverConfig 结构体体系** | 类型化配置结构体（PointProbeConfig 等），lambda downcast 还原 | Observer 构造参数类型安全；避免 `map<string, variant>` 的运行时类型擦除 | ✅ |
| **Lattice opp 编译期推导** | `make_opp.hpp` constexpr 函数从 cx/cy/cz 自动生成 | 消除手工编码的维护风险；编译期完备性断言 | ✅ |
| **NodeFlag COUNT 哨兵 + std::array** | `IndexLists` 使用 `std::array<vector<Index>, COUNT>` | 编译期数组大小确定；连续枚举值无空洞 | ✅ |
| **预处理 4 阶段管道** | Phase 1 解析 → Phase 2 BVH → Phase 3 体素化 → Phase 4 Link 检测 | BVH 是工业可用性的临界优化 | ✅ |
| **架构扁平化重构** | 移除 `continuous/` 和 `discrete/` 模块，子模块提升至 `OpenCAL/` 顶层 | 消除冗余的 `lbm/` 层级 | ✅ |
| **ParamWeave 直接集成** | 配置加载、校验、访问全部通过 ParamWeave；`io/config.hpp`（LBMConfig/ZoneConfig）已弃用 | 消除中间包装层；schema → 代码生成 → 编译期校验，闭环 | ✅ |
| **Crash Dump + Checkpoint 完整实现** | `crash_dump.hpp` + `checkpoint.hpp` 均有完整实现和 src/ 文件 | 崩溃诊断和断点续跑是 HPC 的基本可靠性契约 | ✅ |
| **VTK legacy → VTK XML 迁移完成** | `vtk_xml.hpp` 实现 .vti 格式写入 | 无 2GB 上限，支持压缩 | ✅ |

---

## 四、框架数据流（程序启动到稳定运行）

### 4.1 初始化阶段（冷路径）

```
[examples/xxx_solver.cpp]
       │
       ├─ io::CliArgs  解析 --config, --output 等命令行参数
       │
       ├─ paramweave::Parameter::load(config.yaml)  ← YAML 解析 + schema 校验
       │       └─ 内部依据 schema/lbm_parameters.yaml 校验类型/范围/枚举
       │
       ├─ Simulation<Lattice>::from_view(params.view(), name, dir)  ← 当前总入口
       │   │   （✅ 已重构：from_yaml() → IPhysicsModel + ComponentFactory）
       │   │
       │   ├─ ── 网格计算 ──
       │   │   └─ compute_grid(zones_view, dx)  ← 从 zones 包围盒并集推导 Nx/Ny/Nz
       │   │       （simulation.hpp 自由函数，待迁移至 preprocessing/）
       │   │
       │   ├─ ── 阶段 1: 几何预处理（PreprocessingPipeline）← 冷路径，单向管道 ──
       │   │   ├─ add_zones_to_pipeline() → 解析 YAML zones → add_zone() → indicator 实例
       │   │   ├─ PreprocessingPipeline::execute()
       │   │   │   ├─ Voxelizer → FlagField
       │   │   │   ├─ LinkDetector → SurfaceData（若需要 IBB）
       │   │   │   └─ 构建 IndexLists（inner/outer 分离）
       │   │   └─ 输出: PreprocessingResult
       │   │
       │   └─ ── 阶段 2: 仿真装配（SimulationBuilder）← 冷路径 ──
       │       ├─ 分配 PdfField + MacroField + (ForceField 若需要)
       │       ├─ 构建 NeighborOffsets（冷路径一次性计算）
       │       ├─ 创建 IDynamics 实例（+ 可选 SGS 装饰器）
       │       ├─ 创建 IBoundaryProcessor 实例
       │       ├─ 按 Pull 正确顺序注册三阶段 Sweep → Scheduler
       │       └─ 返回 SimulationAssembly
       │
       └─ SimulationAssembly.scheduler.execute_step() ← 进入热路径时间循环
```

### 4.2 时间推进阶段（热路径）

Scheduler 每个时间步按**三阶段调度模型**执行：

```
Scheduler::execute_step():
│
├─ ForceView::clear() (若 active)  ← 每步清零力场
│
├─ Phase A: PRE-COLLISION   ← Shan-Chen 交互力等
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
├─ Phase C: POST-COLLISION  ← IBM 体力修正等
│   └─ PostCollisionSweep::execute()
│
├─ 稳定性归约汇总  ← 收集各 Sweep 的 last_error_mask
│   └─ if (err_mask) → CrashDump + rollback / abort
│
├─ TimeStepManager::advance()  ← parity 翻转 + step 递增
│
└─ 周期性 Observers (每 N 步)
    ├─ ConvergenceMonitor::process()
    ├─ ForceCoefficients::process()
    ├─ Exporter::write()  (VTI，可选异步)
    └─ CheckpointManager::save()
```

---

## 五、开放设计问题与已知局限

以下问题已识别但尚无确定性的架构方案。

### Q1: 强 Scaling 下的 Halo 重叠效率退化

状态：开放。GPU 后端中 CUDA stream 管理的重叠语义待决策。

### Q2: 不可压缩 LBM 变体的架构位置

状态：开放。`IPhysicsModel`（见 `docs/design_analysis_simulation_hpp.md`）可在 `derive_physics` 中切换密度定义。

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

### Q9: `simulation.hpp` 的拆分（新增）

`simulation.hpp` 已重构为 ~877 行。Physics 解析移入 `physics/` 模块，`detail::make_*` 已被 `ComponentFactory::create()` 替代，`compute_grid` 等自由函数已提取到 `preprocessing/`。详细方案见 `docs/design_analysis_simulation_hpp.md`。

### Q10: 缺少的物理模型抽象层（新增）

框架目前没有 `IPhysicsModel` 接口——物理参数推导（τ 从 Re/Ra/Pr 计算）和模型特定装配（Shan-Chen、热对流、IBB）散落在各示例 `main.cpp` 中。这是当前架构最显著的缺失模块。建议新增 `physics/` 模块（8 个文件），详见 `docs/design_analysis_simulation_hpp.md`。

---

*（本文档持续演进，上述问题的决策应记录在设计文档中，决议后移至对应章节并从此列表中移除。）*
