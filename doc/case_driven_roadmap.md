# 案例驱动的实现路线图

本文档定义 OpenCAL LBM 框架的增量实现策略。以物理案例为交付物，每个案例引入其依赖的碰撞模型、边界条件和观测器，逐步覆盖 [framework_design.md](framework_design.md) 中 CPU 串行部分的所有设计。

## 策略原则

- **基础设施先行**：先行修复所有案例都依赖的核心架构缺陷（Scheduler 顺序、接口完整性、依赖方向）
- **预处理独立**：几何定义与 C++ 代码解耦——所有案例的几何通过 YAML config + 指示器体系定义，C++ 仅负责调用 pipeline
- **案例驱动增量**：每个案例只引入它需要的碰撞模型和边界条件，不提前实现
- **每个阶段可验证**：每个案例产出可运行的物理结果，与解析解/文献基准对比
- **覆盖矩阵追踪**：保持设计文档与实现之间的一一对应关系

---

## 阶段 0: 基础设施冲刺（一次性）

修复所有案例的共同地基。**此阶段不新增物理能力，但修复当前架构中违反设计文档约束的缺陷。**

### P0（阻塞所有后续工作）

| # | 任务 | 目标 | 对应设计文档 |
|---|------|------|-------------|
| 0.1 | `core/constants.hpp` | 集中定义所有 LBM 物理常量 (ρ₀, τ_min, c_s 边界值等) | 1.1 节 |
| 0.2 | `core/safety_guards.hpp` | 从 `io/logger.hpp` 提取热路径安全守卫宏，消除热路径→IO依赖 | 1.1 节, 约束 A/D |
| 0.3 | `core/geometry_data/node_flags.hpp` 扩展 | 扩充至全部 9 种 NodeFlag + COUNT 哨兵值 | 2.3 节 |
| 0.4 | `core/interfaces/IObserver.hpp` | IObserver 从 `observers/interface.hpp` 迁移，签名改为 `process(step, parity) const` | 约束 C, 6.2 节 |
| 0.5 | `domain/indexing.hpp` | 统一的 `coord_to_index()` / `index_to_coord()` | 2.2 节 |
| 0.6 | `domain/neighbor_index.hpp` + `neighbor_offsets.hpp` | 统一邻居索引（内部节点快速路径 + 外部节点安全路径），消除当前 3 处重复实现 | 2.2 节 |
| 0.7 | `domain/force_field.hpp` | 可选的节点力场 SoA 存储 (Fx/Fy/Fz)，无体力时不分配 | 3.5 节 |
| 0.8 | `domain/index_lists.hpp` 重构 | `std::array<vector<Index>, COUNT>` + NodeFlag 直接作为 key | 2.3 节 |
| 0.9 | `pipeline/time_step_manager.hpp` | parity/step 状态管理从 Scheduler 分离 | 6.1 节 |
| 0.10 | `core/interfaces/IDynamics.hpp` 扩展 | 添加 pre/post collision hooks (Level 2) | 3.7 节 |
| 0.11 | `dynamics/relaxation/relaxation_kernel.hpp` | Gather-then-Collapse 通用模板（内部节点偏移 + 外部节点坐标运算） | 3.2 节 |
| 0.12 | `pipeline/sweeps.hpp` 扩展 | 新增 PreCollisionSweep, PostCollisionSweep；span 生命周期修正 | 6.3 节 |
| 0.13 | `pipeline/scheduler.hpp` 重写 | 三阶段调度 (A→B1→B2→B3→C)，边界先于碰撞，内嵌稳定性归约 | 6.2 节 |
| 0.14 | `pipeline/simulation_builder.hpp` 实现 | 真 Builder 模式：链式装配所有组件并按正确顺序注册 | 6.4 节 |
| 0.15 | 重构 `bgk.hpp` | 消费 `relaxation_kernel.hpp` 和 `neighbor_index.hpp`，移除内部重复寻址 | 3.2 节 |
| 0.16 | 重构所有 BoundaryProcessor | 消费 `neighbor_index.hpp`，移除内部坐标转换 | 4 章 |
| 0.17 | 重构 `cavity_2d` 和 `cylinder` 案例 | 使用新的 SimulationBuilder API，验证架构正确性 | — |

### P1（可在首个案例时补完）

| # | 任务 | 目标 |
|---|------|------|
| 0.18 | `observers/observer_base.hpp` | CsvTimeSeriesObserver 公共基类 |
| 0.19 | `io/config.hpp` 扩展 | `validate()` 方法：τ>0.5, u<c_s, Re-网格一致性 |
| 0.20 | `core/lattice/` opp constexpr 自动推导 | 编译期生成 opp 数组，内含完备性断言 |

---

## 阶段 0.5: 预处理冲刺（几何定义与 C++ 解耦）

**目标**: 实现 `preprocessing/` 模块的完整管道，使所有案例通过 YAML config + 指示器体系定义几何，C++ 主函数仅负责加载配置和运行 pipeline。此阶段不新增物理能力，但消除了当前案例中 ~60 行硬编码几何样板。

**设计约束**: 严格遵循约束 B（管道单向性）——预处理 NEVER 包含 `boundaries/` 模块的头文件。`PreprocessingPipeline` 输出 `ZoneDescriptor[]`（含 `boundary_kind` 字符串标签），`SimulationBuilder` 消费这些标签创建 `IBoundaryProcessor` 实例。

### P0（阻塞后续案例的自动化定义）

| # | 任务 | 目标 | 对应设计文档 |
|---|------|------|-------------|
| 0.5.1 | `CylinderIndicator` | 圆柱体几何原语（最常用测试几何） | 9.2.1 节 |
| 0.5.2 | `SphereIndicator` | 球体几何原语 | 9.2.1 节 |
| 0.5.3 | `PlaneIndicator` | 半空间裁剪（定义 inlet/outlet 截面） | 9.2.1 节 |
| 0.5.4 | `preprocessing_pipeline.hpp` | 统一预处理编排：zones → FlagField + IndexLists + ZoneDescriptor[] | 9.2.4 节 |
| 0.5.5 | YAML Zone schema 标准化 | 定义统一的 zone 描述格式（geometry + boundary_kind + params） | — |
| 0.5.6 | 重构 `cavity_2d` | 移除硬编码几何，改用 YAML config + indicators 定义 | — |
| 0.5.7 | 重构 `cylinder` | 移除硬编码几何，改用 YAML config + indicators 定义（圆柱用 CylinderIndicator 替代 STL 文件） | — |

### 标准化 YAML Zone 格式

预处理冲刺后，所有案例共享统一的 zone 描述格式：

```yaml
Zones:
  - name: "cylinder"
    geometry:
      type: "Cylinder"
      center: [0.5, 0.5, 0.0]
      radius: 0.05
      axis: "z"           # 轴向
      height: 1.0
    boundary: "BounceBack"

  - name: "inlet"
    geometry:
      type: "Plane"
      origin: [0.0, 0.0, 0.0]
      normal: [1.0, 0.0, 0.0]   # 指向域内
    boundary: "VelocityInlet"
    velocity: [0.05, 0.0, 0.0]

  - name: "outlet"
    geometry:
      type: "Plane"
      origin: [2.0, 0.0, 0.0]
      normal: [-1.0, 0.0, 0.0]  # 指向域内
    boundary: "ConvectiveOutflow"

  - name: "domain"
    geometry:
      type: "Box"
      min: [0.0, 0.0, 0.0]
      max: [2.0, 1.0, 0.1]
    boundary: "BounceBack"       # 外边界默认为壁面
```

Zone 处理的预期流程（在 SimulationBuilder 内部）：

```
YAML zones
   │
   ├─→ geometry → IGeometryIndicator (BoxIndicator / CylinderIndicator / PlaneIndicator / ...)
   │       │
   │       └─→ 三重循环体素化 → FlagField (NodeFlag 分类)
   │
   ├─→ boundary → ZoneDescriptor { name, flag_type, boundary_kind, params }
   │
   └─→ boundary_kind 查表 → SimulationBuilder 创建 IBoundaryProcessor 实例
```

### 指示器覆盖

| 指示器 | 状态 | 几何 | 用途 |
|--------|------|------|------|
| `BoxIndicator` | ✅ | AABB | 计算域定义、矩形障碍物 |
| `MeshIndicator` | ✅ | STL 三角面 | 复杂 CAD 几何 |
| `CylinderIndicator` | ❌→✅ | 无限/有限高圆柱 | 圆柱绕流（最常用验证案例） |
| `SphereIndicator` | ❌→✅ | 球体 | 球绕流、气泡 |
| `PlaneIndicator` | ❌→✅ | 半空间 | inlet/outlet/symmetry 截面定义 |
| `IndicatorUnion` | ✅ | CSG 并 | 组合几何 |
| `IndicatorDifference` | ✅ | CSG 差 | 镂空几何 |

有了 `PlaneIndicator`，inlet/outlet 的定义不再需要手工指定哪些节点在边界面上——直接在 YAML 中声明一个半空间，pipeline 自动完成体素化。

---

## 阶段 1: 2D 顶盖驱动流

**物理验证**: 基准解 (Ghia et al. 1982) — 中心线 uₓ(y) 和 uᵧ(x) 剖面

**几何定义**: 纯 YAML config （Box 域 + Plane 顶盖）

**新增实现**:

| 类别 | 内容 | 对应设计文档 |
|------|------|-------------|
| 碰撞模型 | BGK ✅（已重构） | 3.2 节 |
| 边界条件 | **MovingWall** (动量注入反弹) | 4.1 节 |
| 边界条件 | BounceBack ✅（已重构） | 4.1 节 |
| 边界条件 | `boundary_registry.hpp` | 4.5 节 |
| 观测器 | PointProbe ✅（已重构） | 8.4 节 |
| 观测器 | **KineticEnergy** | 8.3 节 |
| 领域 | ForceField (供 MovingWall 使用) | 3.5 节 |
| 管道 | 三阶段 Scheduler 压力测试（Phase A ForceField → B1 Boundaries → B2/B3 Collision） | 6.2 节 |

---

## 阶段 2: 2D 周期通道流 (Poiseuille)

**物理验证**: 抛物速度剖面解析解

**几何定义**: 纯 YAML config （Box 通道 + Plane inlet/outlet + Periodic 侧壁）

**新增实现**:

| 类别 | 内容 | 对应设计文档 |
|------|------|-------------|
| 碰撞模型 | BGK | — |
| 边界条件 | **Periodic** | 4.3 节 |
| 边界条件 | **Zou-He pressure BC** | 4.2.2 节 |
| 边界条件 | **Anti-Bounce-Back** | 4.2.2 节 |
| 观测器 | **MassFlowRate** | 8.3 节 |
| 观测器 | **LineProbe** (边界层剖面) | 8.4 节 |

---

## 阶段 3: 2D 圆柱绕流 (staircase 反弹 + BVH 加速)

**物理验证**: 定常 (Re=20) — 再循环区长度；非定常 (Re=100) — Strouhal 数, Cd/Cl 时间序列

**几何定义**: 纯 YAML config （Box 域 + Cylinder 障碍物 + Plane inlet/outlet）

**新增实现**:

| 类别 | 内容 | 对应设计文档 |
|------|------|-------------|
| 碰撞模型 | BGK | — |
| 预处理 | **bvh.hpp** — BVH 三角面加速结构（也加速 CylinderIndicator 的隐式曲面求交） | 9.2.2 节 |
| 边界条件 | **NEE velocity inlet** | 4.2.1 节 |
| 边界条件 | **ConvectiveOutflow** | 4.2.3 节 |
| 观测器 | **MomentumExchangeForce** (MEM 总力) | 8.2 节 |
| 观测器 | **ForceCoefficients** (Cd/Cl/Cs) | 8.2 节 |
| 观测器 | **StrouhalNumber** (滑动窗口 FFT) | 8.2 节 |

---

## 阶段 4: 2D 圆柱绕流 (曲面 IBB)

**物理验证**: 对比 staircase 方案，Cd/Cl 与文献值更接近

**几何定义**: 与阶段 3 相同（YAML config），但边界处理升级为曲面

**新增实现**:

| 类别 | 内容 | 对应设计文档 |
|------|------|-------------|
| 边界条件 | **InterpolatedBB** (Bouzidi/BFL) | 4.1 节 |
| 预处理 | **link_detector.hpp** → SurfaceData (q 值 + 法向) | 9.2.3 节 |
| 领域 | SurfaceData 消费者验证 | 2.2 节 |

---

## 阶段 5: 2D Taylor-Green 涡衰减

**物理验证**: 动能指数衰减率与解析解对比

**新增实现**:

| 类别 | 内容 | 对应设计文档 |
|------|------|-------------|
| 碰撞模型 | **TRT** | 3.2 节 |
| 碰撞模型 | **MRT** | 3.2 节 |
| 基础 | `moment_transform.hpp` — M 矩阵及逆 | 3.1 节 |
| 观测器 | **Enstrophy** | 8.3 节 |
| 边界条件 | Periodic ✅ | — |

---

## 阶段 6: 3D 圆柱绕流 + 湍流

**物理验证**: Re=3900 亚临界圆柱 — 回流区、湍流统计量

**新增实现**:

| 类别 | 内容 | 对应设计文档 |
|------|------|-------------|
| 碰撞模型 | **CentralMoment** | 3.2 节 |
| 碰撞模型 | **Cumulant** | 3.2 节 |
| 碰撞模型 | **Regularized** | 3.2 节 |
| SGS 模型 | **Smagorinsky** | 3.4 节 |
| SGS 模型 | **WALE** | 3.4 节 |
| SGS | `sgs_decorator.hpp` — 编译期装饰器 | 3.4 节 |
| 力方案 | **Guo 格式** | 3.3 节 |
| 力方案 | **EDM** | 3.3 节 |
| 边界条件 | **SpecularReflection** | 4.1 节 |
| 边界条件 | **PartialBB** | 4.1 节 |
| 观测器 | **TimeAveragedField** (RANS 统计) | 8.5 节 |

---

## 阶段 7: 热对流 Rayleigh-Bénard

**物理验证**: Nusselt 数与 Ra 数的标度律

**新增实现**:

| 类别 | 内容 | 对应设计文档 |
|------|------|-------------|
| 多分布函数 | **Thermal ADE-LBM** (g_i D2Q5/D3Q7) | 3.6 节 |
| 力方案 | **Boussinesq 浮力** | 3.3 节 |
| 观测器 | LineProbe (温度剖面) | 8.4 节 |

---

## 阶段 8: 溃坝 / 气泡上升 (多相流)

**物理验证**: 溃坝前锋位置、气泡终端速度

**新增实现**:

| 类别 | 内容 | 对应设计文档 |
|------|------|-------------|
| 多相流 | **Shan-Chen 伪势** + 多种 EOS | 3.5 节 |
| 多相流 | pre_collision_hook 真正使用 | 3.7 节 |
| 观测器 | **CuttingPlane** | 8.4 节 |

---

## 阶段 9: 可靠性基础设施

**物理验证**: 复用任意案例，验证崩溃恢复后结果一致

**新增实现**:

| 类别 | 内容 | 对应设计文档 |
|------|------|-------------|
| IO | **VTK XML .vti / .pvti** | 10.1 节 |
| IO | **Checkpoint / Restart** (HDF5) | 10.2 节 |
| IO | **CrashDump** | 10.3 节 |
| IO | **异步导出** | 10.1 节 |
| IO | `observer_output.hpp` 统一输出 | 8.7 节 |

---

## 覆盖矩阵

```
                   0    0.5   1    2    3    4    5    6    7    8    9
                 基础  预处理 顶盖 周期 圆柱 IBB  T-G  湍流 热流 多相 可靠
碰撞模型
  BGK              ✅   .    ✅   ✅   ✅   ✅   .    .    .    ✅   ✅
  TRT              .    .    .    .    .    .    ✅   .    .    .    .
  MRT              .    .    .    .    .    .    ✅   .    .    .    .
  CentralMoment    .    .    .    .    .    .    .    ✅   .    .    .
  Cumulant         .    .    .    .    .    .    .    ✅   .    .    .
  Regularized      .    .    .    .    .    .    .    ✅   .    .    .

边界条件
  BounceBack       ✅   .    ✅   .    ✅   ✅   .    .    .    .    .
  MovingWall       .    .    ✅   .    .    .    .    .    .    .    .
  SpecularRefl.    .    .    .    .    .    .    .    ✅   .    .    .
  InterpolatedBB   .    .    .    .    .    ✅   .    .    .    .    .
  PartialBB        .    .    .    .    .    .    .    ✅   .    .    .
  ZouHe Inlet      .    .    ✅   .    .    .    .    .    .    .    .
  NEE Inlet        .    .    .    .    ✅   ✅   .    .    .    .    .
  ZouHe Pressure   .    .    .    ✅   .    .    .    .    .    .    .
  Anti-Bounce-Back .    .    .    ✅   .    .    .    .    .    .    .
  ZeroGradient     .    .    .    .    ✅   .    .    .    .    .    .
  ConvectiveOut    .    .    .    .    ✅   ✅   .    .    .    .    .
  Periodic         .    .    .    ✅   .    .    ✅   .    .    .    .

力方案
  Guo              .    .    .    .    .    .    .    ✅   .    .    .
  EDM              .    .    .    .    .    .    .    .    .    ✅   .
  Boussinesq       .    .    .    .    .    .    .    .    ✅   .    .

SGS 模型
  Smagorinsky      .    .    .    .    .    .    .    ✅   .    .    .
  WALE             .    .    .    .    .    .    .    ✅   .    .    .

观测器
  PointProbe       ✅   .    ✅   .    .    .    .    .    .    .    .
  MomentumExchange .    .    .    .    ✅   ✅   .    .    .    .    .
  ForceCoefficient .    .    .    .    ✅   ✅   .    ✅   .    .    .
  StrouhalNumber   .    .    .    .    ✅   ✅   .    .    .    .    .
  MassFlowRate     .    .    .    ✅   .    .    .    .    .    .    .
  KineticEnergy    .    .    ✅   .    .    .    ✅   .    .    .    .
  Enstrophy        .    .    .    .    .    .    ✅   .    .    .    .
  TimeAvgField     .    .    .    .    .    .    .    ✅   .    .    .
  LineProbe        .    .    .    ✅   .    .    .    .    ✅   .    .
  CuttingPlane     .    .    .    .    .    .    .    .    .    ✅   .

指示器
  BoxIndicator     .    ✅   ✅   ✅   ✅   ✅   ✅   ✅   ✅   ✅   .
  CylinderIndicator.    ✅   .    .    ✅   ✅   .    .    .    .    .
  SphereIndicator  .    ✅   .    .    .    .    .    .    .    ✅   .
  PlaneIndicator   .    ✅   ✅   ✅   ✅   ✅   .    .    .    .    .
  MeshIndicator    .    .    .    .    .    .    .    .    .    .    .*

预处理
  Pipeline封装     .    ✅   ✅   ✅   ✅   ✅   ✅   ✅   ✅   ✅   .
  BVH              .    .    .    .    ✅   ✅   .    .    .    .    .
  LinkDetector     .    .    .    .    .    ✅   .    .    .    .    .

IO / 可靠性
  Checkpoint       .    .    .    .    .    .    .    .    .    .    ✅
  CrashDump        .    .    .    .    .    .    .    .    .    .    ✅
  VTK XML .vti     .    .    .    .    .    .    .    .    .    .    ✅
  HDF5             .    .    .    .    .    .    .    .    .    .    ✅

*MeshIndicator 已实现（STL 解析），其覆盖案例留待后续扩展。
```

---

## 风险与简化策略

| 风险 | 阶段 | 缓解措施 |
|------|------|---------|
| `preprocessing_pipeline` 接口膨胀 | 0.5 | 严格遵循约束 B：pipeline 只输出 ZoneDescriptor（含 boundary_kind 字符串），不创建 IBoundaryProcessor 实例。SimulationBuilder 负责 boundary_kind → IBoundaryProcessor 的查表创建。 |
| LinkDetector + BVH 实现复杂 | 3, 4 | 阶段 3 先用 staircase + 朴素 O(N³×M)，阶段 4 再引入 BVH |
| SGS 装饰器模板组合 | 6 | 在阶段 5 TRT/MRT 实现时积累模板元编程经验 |
| 多相流数据流正确性 | 8 | pre_collision_hook → ForceField → Collapse 数据流在阶段 1 MovingWall 已部分验证 |
| 框架变更破坏已有案例 | 全部 | 每个阶段回归运行所有已有案例 |
| YAML schema 变更 | 0.5+ | Zone 格式一次定义，后续案例仅增量添加新的 geometry type 和 boundary kind |

---

*（本文档与 framework_design.md 互补——设计文档描述最终目标形态，本文档描述到达路径。）*
