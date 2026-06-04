# 工业级 LBM 求解器框架设计文档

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

整个框架按**层次**而非简单按功能划分，共 10 个模块：

---

### 1. `core` — 编译期基础底座与核心契约

**功能**：提供整个求解器最底层的物理常量、数值类型、共享数据契约、运行时安全守卫以及所有顶层扩展点接口。集中暴露 4 个接口 + 2 个数据契约 + 3 组基础工具，打破其余 9 个模块间的循环依赖。

**内部分层**：core 的内容按使用频率和依赖方向分为三层：

```
core/
│
├── ── 最底层：类型 & 常量（被所有模块包含）──
│   ├── types.hpp              全局类型别名
│   ├── constants.hpp          LBM 物理常量（ρ₀, τ_min, c_s 等）
│   └── safety_guards.hpp      运行时安全守卫宏（LBM_HOT_ASSERT, ASSERT_LBM_STABLE）
│
├── ── 工具层：纯函数 & 编译期数据（被多模块使用）──
│   ├── math/vector.hpp        固定维度数值向量（含 cross, normalize）
│   ├── lattice/               离散速度模型描述符
│   ├── unit_conversion.hpp    物理↔格子单位转换
│   └── geometry_data/         冷热共享数据契约
│
└── ── 接口层：所有扩展点（约束 C）──
    └── interfaces/             ISweep, IDynamics, IBoundaryProcessor, IObserver, ContextTypes
```

最底层可被所有模块零代价包含，工具层引入轻量依赖，接口层依赖最底层和工具层但不依赖任何运行时模块。三层之间严格单向依赖。

---

**子模块**：

- **`types.hpp`**：全局基础类型定义。`real_t`（默认 `double`）、`Index`（`std::size_t`）。✅ 已实现。

- **`constants.hpp`**：LBM 物理常量集中定义。❌ 待实现。

  将当前散落在代码各处的魔术数字统一为命名常量，使代码意图自文档化：

  | 常量 | 值 | 含义 |
  |------|---|------|
  | `RHO_0` | `1.0` | LBM 不可压缩流参考密度 |
  | `TAU_MIN` | `0.5` | τ 的数值稳定性下界（τ > 0.5 保证正粘度） |
  | `DEFAULT_U_LBM` | `0.05` | 推荐格子特征速度（Ma < 0.1 保证不可压缩性） |
  | `MAX_U_LBM` | `0.577` (= `1/√3`) | 声速 c_s，马赫数不可逾越的上界 |

  `cs_sq = 1/3` 已正确地位于每个 lattice 描述符中，不在此处重复。

- **`safety_guards.hpp`**：运行时安全守卫宏。❌ 待实现。

  当前 `LBM_HOT_ASSERT` 和 `ASSERT_LBM_STABLE` 定义在 `io/logger.hpp`，导致热路径模块（`domain/field.hpp`、`dynamics/collision/bgk.hpp`）依赖 IO 基础设施。提取至 `core/` 使安全守卫成为纯核心工具，所有热路径模块从 `core/` 直接引用，消除对 `io/` 的非必要依赖。

  明确区分两类断言——这是约束 D 的核心体现：

  | 断言类型 | 定义位置 | 控制开关 | 适用场景 |
  |---------|---------|---------|---------|
  | **冷路径断言** | `assertor::ASSERT_REQUIRE`（始终启用） | 无 | 初始化、配置加载、单位转换——`unit_conversion.hpp` 已正确使用 |
  | **热路径断言** | `LBM_HOT_ASSERT`（core/safety_guards.hpp） | `OPENCAL_ENABLE_HOT_ASSERTIONS` | 碰撞、边界、迁移——Release 模式纯宏消除，零开销 |
  | **物理安全守卫** | `ASSERT_LBM_STABLE`（core/safety_guards.hpp） | `OPENCAL_ENABLE_HOT_SAFETY_GUARDS` | NaN、负密度检测——采用向量化归约掩码，禁止逐元素分支 |

- **`math/`**：小型向量/矩阵运算工具。`Vector<T,D>` 提供 dot、norm、scale、sadd、operator overloads 等完整的固定维度数值向量运算。✅ 已实现基础，待补充。

  | 方法 | 状态 | 说明 |
  |------|------|------|
  | `dot()`, `norm()`, `scale()`, `sadd()` 等 | ✅ | 完整线性代数接口 |
  | **`cross(const Vector&)`** (3D 特化) | ❌ 待添加 | 当前 `preprocessing::Voxelizer` 中有独立实现（[voxelizer.hpp:14](include/OpenCAL/preprocessing/voxelizer.hpp#L14)），当 IBM 或 `link_detector` 也需要时将产生第三个副本 |
  | **`normalize()`** | ❌ 待添加 | SDF 梯度方向、壁面法向量计算 |

  **不设 `utilities/` 杂物目录**——任何新增工具必须有明确的数学或物理归类。

- **`lattice/`**：模板化的离散速度模型描述符（D2Q9、D3Q19、D3Q27）。✅ 已实现。

  每个描述符以 `static constexpr` 结构体提供：维度 D、方向数 Q、声速平方 `cs_sq`、离散速度 `cx/cy/cz`、平衡态权重 `w`、反方向索引 `opp`。

  **待优化**：当前 `opp` 数组全手工编码（D3Q27 = 27 项手写对应关系），维护风险高。应改为 `constexpr` 函数自动推导，且**必须包含编译期完备性校验**——若某方向找不到反方向则编译失败：

  ```cpp
  // 编译期从 cx/cy/cz 自动生成 opp，消除手工维护
  static constexpr auto make_opp() {
      std::array<int, Q> o{};
      for (int i = 0; i < Q; ++i) {
          bool found = false;
          for (int j = 0; j < Q; ++j) {
              if (cx[i] == -cx[j] && cy[i] == -cy[j] && (D==2 || cz[i] == -cz[j])) {
                  o[i] = j;
                  found = true;
                  break;
              }
          }
          // 编译期断言：每个方向必须有反方向，否则 lattice 定义非法
          if (!found) throw "Lattice error: no opposite direction found";
      }
      return o;
  }
  static constexpr auto opp = make_opp();
  ```

  `constexpr` 函数中 `throw` 在编译期求值时触发编译错误（而非运行时异常），确保了错误 lattice 定义无法通过编译。注意原始版本中 `o[i]` 因零初始化默认值为 0，`i=0` 时 `o[0]=0` 看起来"正确"但实际上 `j=0` 的 break 可能发生在找到反方向之前就因零速度向量自匹配而错误终止——显式 `found` 标志消除了这个隐患。

- **`unit_conversion.hpp`**：物理单位与格子单位转换映射。✅ 已实现。

  提供 `PhysicalParams` ↔ `LatticeParams` 的完整转换：dx、dt、τ、ω 均自动计算。使用冷路径断言（`assertor::ASSERT_REQUIRE`）验证 τ > 0.5 和 Ma < c_s，无需编译开关——转换仅在初始化时执行一次。

- **`interfaces/`**：**所有**顶层扩展点接口的集中枢纽（约束 C）。消解 `pipeline`、`dynamics`、`boundaries`、`observers` 间的循环包含：

  *执行单元与调度：*
  - `ISweep.hpp`：执行单元基类。所有修改模拟状态的操作为 ISweep（碰撞、边界、pre/post hook）。
  - `IObserver.hpp`：只读观测器基类。✅ 在此集中暴露。接口为 `process(Index step, int parity) const`——接收 `parity` 参数消除子类自行猜测 parity 的隐式契约，`const` 由编译器强制只读语义。与 `ISweep` 的区别：ISweep 修改模拟状态（`execute(parity, step)` 非 const），IObserver 只读采样（`process(step, parity)` const）。Scheduler 以统一注册表管理两者。

  *碰撞与边界：*
  - `IDynamics.hpp`：碰撞算子接口。采用**三层设计**：Level 1 核心融合接口 `collide_and_stream_batch`（所有碰撞算子必须实现，内部遵循 Gather-then-Collapse 两阶段模板）；Level 2 可选碰撞前/后钩子（`pre_collision_hook` / `post_collision_hook`，默认空实现）；Level 3 SGS 装饰器（编译期模板组合，非虚继承）。
  - `IBoundaryProcessor.hpp`：边界处理器接口。

  *共享上下文：*
  - `ContextTypes.hpp`：纯粹的 POD 上下文结构。
    - `TopologyQuery`：提供无虚函数的子域/块拓扑查询能力。其 `neighbor_index<Lattice>()` 方法是所有碰撞算子和边界条件中邻居索引计算的**唯一权威实现**。当前 `BgkDynamics` 和 `BounceBack` 各自重新实现了相似逻辑——需统一迁移至消费此方法（与 `domain/neighbor_index.hpp` 配合）。`TopologyQuery` 虽无虚函数，但作为接口消费方的依赖（`IDynamics` 和 `IBoundaryProcessor` 均需邻居拓扑查询），保留在 `interfaces/` 以确保单一依赖方向。
    - `NodeContext`：局部宏观量 + 弛豫参数 + 预留 `phase_id`。

- **`geometry_data/`**：冷热共享的数据契约。
  - `node_flags.hpp`：定义 `NodeFlag` 枚举，与 `boundaries/` 的物理分类一一对应。枚举值直接作为 `domain::IndexLists` 的分组 key。
  - `surface_data.hpp`：统一的边界接口数据结构（q、法向、面积权重、Boundary ID）。`SurfaceData` 目前是**契约先行**——定义了完整的结构，等待 `preprocessing::LinkDetector`（生产者）和 `boundaries/wall/interpolated_bb.hpp` / `observers/drag_force.hpp`（消费者）实现。

---

### 2. `domain` — 运行时空间表示与数据容器

**功能**：管理 LBM 计算域的空间离散、场数据存储、以及热路径的数据遍历元数据。

**命名理由**：LBM 社区历史性地避免 "mesh" 一词——后者在 CFD 语境中专指 FVM/FEM 的非结构化贴体网格。LBM 的「无需网格生成」是其核心卖点之一；现有主流框架无一使用 "mesh" 命名（Palabos: `BlockLattice`，OpenLB: `SuperStructure`，waLBerla: `StructuredBlockStorage`）。保留 `domain/` 与 `core/lattice/` 形成编译期/运行期对照：`lattice` 描述速度模型的静态常量，`domain` 描述具体算例的运行时实例。

**内部分层**：本模块包含三种不同职责，在文档和代码注释中按三个子层组织：

```
domain/
│
├── ── 场数据（Field Data）────── "格子上存了什么"
│   ├── field.hpp               PdfField + MacroField：f_i 和 ρ,u 的 SoA 存储
│   └── flag_field.hpp          FlagField：每个节点的 NodeFlag 分类标签
│
├── ── 网格拓扑（Grid Topology）── "格子在空间中如何分布"
│   ├── block.hpp               单块网格 + Ghost Layer 管理
│   ├── block_forest.hpp        多块/八叉树管理器
│   ├── neighbor_index.hpp      统一的邻居索引（消除热路径中的重复寻址代码）
│   └── indexing.hpp            (x,y,z) ↔ 1D flat_index 映射
│
└── ── 执行元数据（Execution Metadata）── "热路径如何遍历格子"
    └── index_lists.hpp         按 NodeFlag 分组节点索引，支持数据驱动无分支执行
```

这三种职责按依赖关系排列：场数据依赖网格拓扑提供索引范围，执行元数据依赖场数据中的 `FlagField` 构建分组列表。

---

#### 2.1 场数据（Field Data）

- **`field.hpp`** — 分布函数与宏观量的 SoA 存储容器。✅ 已实现。

  | 容器 | 存储内容 | 内存布局 | 缓冲区 |
  |------|---------|---------|--------|
  | `PdfField<Lattice>` | 分布函数 $f_i$ | SoA: `f[parity][q][idx]`，$2 \times Q \times N$ 个 double | Ping-Pong 双缓冲（parity: 0/1） |
  | `MacroField` | 宏观量 $\rho, u_x, u_y, u_z$ | SoA: 4 个独立 `vector<double>`，各 $N$ 个元素 | 无（宏观量仅当前步有效） |

  **`MacroField` 单缓冲设计的并发约束**：`MacroField` 只有一份数据（无双缓冲），因为宏观量是导出量——随时可从 `PdfField` 重建。Phase B 中多线程并发写入各自 `idx` 的 ρ 和 u 是线程安全的（不重叠的写目标），但这依赖于所有 Phase B 组件**不跨节点读取 `MacroField`**——详见 [6.2 节并发安全契约](#62-三阶段调度器-schedulerhpp)。

  接口设计要点：
  - `PdfField::f(idx, q, parity)` 在 Debug 模式下通过 `LBM_HOT_ASSERT` 进行边界检查，Release 下全部消除
  - `MacroField` 提供 raw pointer 访问（`rho_data()` 等），支持 SIMD 直接操作
  - **预留 AoSoA**：当前仅 SoA，未来通过模板参数 `BlockSize` 引入 AoSoA 布局，接口通过 `block_view(idx)` 访问器屏蔽内部布局差异
  - **`ForceField`**（可选）：多相流 (Shan-Chen) 或 IBM 需要时分配，SoA 布局（3 个 vector<double> for Fx/Fy/Fz），无体力场景不分配内存

- **`flag_field.hpp`** — 节点分类标签场。✅ 已实现。

  每个网格节点对应一个 `uint8_t`，存储 `core::geometry_data::NodeFlag` 枚举值。写入方：冷路径 `preprocessing::Voxelizer`（体素化 → binary inside/outside）和 `preprocessing::LinkDetector`（标记 `SOLID_CURVED`）。读取方：`IndexLists`（初始化构建）、`boundaries/`（运行时类型判断）。
  
  **注意**：`FlagField` 是纯数据容器（`vector<uint8_t>`），无任何预处理依赖。冷路径写入、热路径读取的模式不违反约束 A——约束 A 限制的是头文件依赖链，而非数据的读写模式。

---

#### 2.2 网格拓扑（Grid Topology）

- **`block.hpp`** — 单个均匀网格块。⚠️ 当前仅占位（存 block_id + nx/ny/nz）。

  **待增强**：每个 `BlockDomain` 应管理自身的 Ghost Layer 描述（`halo_radius`、`inner_range()`、`outer_range()`），提供 `num_ghost_layers()` 和 ghost 节点到物理坐标的映射。Ghost Cell 的设计模式应参考 LBM 社区主流实现（如 waLBerla 的 `StructuredBlockStorage`），在 `BlockDomain` 中直接实现。

- **`block_forest.hpp`** — 多块/八叉树管理器。⚠️ 当前仅占位（`vector<shared_ptr<BlockDomain>>`）。

  **待增强**：需添加 Block 间邻接表（`get_neighbor_block(block_id, direction)`）、八叉树层级关系（`parent()`、`children()`）、以及向 `communication/` 模块暴露的通信映射接口。设计目标：优先支持**静态多块分区**（非均匀块大小），预留动态 AMR 钩子。

- **`neighbor_index.hpp`** — 统一的邻居索引工具。❌ 待实现。

  **设计动机**：当前 `get_neighbor_idx()` 逻辑在 `BgkDynamics::collide_and_stream_batch` 和 `BounceBack::apply` 中被各自重复实现，存在多个不一致的副本（边界处理、维度分支均有差异）。统一实现消除重复，并为 Gather-then-Collapse 模板的 Gather 阶段提供标准化的邻居寻址。

  **设计决策——按使用场景分层实现**：

  `neighbor_index` 的调用方分属两类截然不同的场景，对性能的要求不同，必须提供两条路径：

  | 场景 | 调用方 | 节点特征 | 越界可能性 | 寻址方式 |
  |------|--------|---------|-----------|---------|
  | **内部节点快速路径** | `dynamics/` 碰撞算子（Phase B2 inner 节点） | 所有 Q 个方向邻居必然存在（由 Scheduler 的 `inner_list` 保证） | 零 | 预计算偏移数组 `offset[Q]`，热路径纯加法 `nei_idx = idx + offset[i]` |
  | **外部/边界节点安全路径** | `dynamics/` 碰撞算子（Phase B3 outer 节点）、`boundaries/` 各边界处理器（Phase B1） | 部分方向的邻居可能越界或为 Ghost 节点 | 需要 | 坐标运算 `(x,y,z) ← idx` + 越界检查 + `optional<Index>` 返回 |

  **内部节点的快速路径——编译期偏移数组**：

  ```cpp
  // core/lattice/ 中每个描述符提供编译期偏移量
  // D3Q19 示例：offset[i] = cx[i] + cy[i]*Nx + cz[i]*Nx*Ny
  // 注意：这里的 offset 是在线性索引空间中的偏移，依赖网格尺寸 Nx, Ny
  //       因此需在运行时从 Lattice 方向和网格尺寸初始化，但初始化后即为纯查表
  template <typename Lattice>
  struct NeighborOffsets {
      std::array<Index, Lattice::Q> gather_offset;  // 供 Pull Gather 使用
      // gather_offset[i] = -(cx[i] + cy[i]*Nx + cz[i]*Nx*Ny)
      // 即沿 opp[i] 方向的线性索引偏移（因为 Pull 从 x-c_i 拉取）
  };
  ```

  热路径中内部节点的寻址退化为零分支的纯整数加法，编译器可自由向量化：

  ```cpp
  // Phase B2 内部节点：直接使用预计算偏移（无分支、无坐标转换、SIMD 友好）
  const auto& off = offsets.gather_offset;
  for (int i = 0; i < Lattice::Q; ++i) {
      f_in[i] = pdfs.f(idx + off[i], i, parity);
  }
  ```

  **外部/边界节点的安全路径——坐标运算 + 越界检查**：

  对于外部节点（`outer_list`）和边界节点（由 `boundaries/` 处理），使用坐标运算的安全路径：

  ```cpp
  // 给定节点索引和 Lattice 方向，返回邻居索引（越界时返回 nullopt）
  // 方向语义：direction i 对应离散速度 c_i，邻居位于 idx + c_i
  // 内部通过 index_to_coord → 加方向 → coord_to_index 实现
  // 越界检查：坐标超出 [0, Nx) × [0, Ny) × [0, Nz) 时返回 nullopt
  template <typename Lattice>
  inline std::optional<Index> neighbor_index(Index idx, int direction,
      Index Nx, Index Ny, Index Nz = 1);
  ```

  此函数执行 1D → 3D 坐标转换（整数除法+取模）和越界检查，开销远高于纯偏移加法。仅在外层节点（占全领域比例 < 10% for typical 3D blocks）和边界处理中使用，总开销可接受。

  **`Index` 类型选择与越界表示**：当前 `types.hpp` 定义 `Index = std::size_t`（无符号）。`neighbor_index()` 返回 `std::optional<Index>`——`nullopt` 明确表达越界语义，消除 `Index(-1)` 哨兵值的符号歧义和 `-Wsign-compare` 警告。

  越界处理策略（反弹、镜像、周期等）由调用方（`dynamics/` 或 `boundaries/`）根据自身语义决定，而非由拓扑层代为裁决。这使得 `neighbor_index` 成为纯拓扑函数，对 `boundaries/` 零依赖。

- **`indexing.hpp`** — 多维坐标与一维索引的映射。❌ 待实现。

  统一的 `coord_to_index()` / `index_to_coord()` 工具，与 `core/lattice/` 的 `cx/cy/cz` 配合使用。目前散落在各处的坐标计算均应迁移至此。

---

#### 2.3 执行元数据（Execution Metadata）

- **`index_lists.hpp`** — 数据驱动执行的核心。⚠️ 已实现但需更新。

  初始化阶段扫描 `FlagField`，将节点按 `NodeFlag` 分组存储索引列表。热路径中 `dynamics/` 和 `boundaries/` 通过 `span<const Index>` 直接遍历同类节点，消除全量网格循环中的 `if-else` 分支。

  **待更新**：当前实现使用硬编码整数 material_id（1-4），仅支持原来的 4 种 NodeFlag。需升级为直接使用 `NodeFlag` 枚举值作为 key，支持上一轮扩展的全部 9 种节点类型。

  **设计决策——`NodeFlag` 到数组索引的类型安全映射**：

  直接 `static_cast<uint8_t>(flag)` 作为数组下标有两个隐患：(1) 若 `NodeFlag` 枚举值不连续（如 `FLUID=0, SOLID=1, INLET=10`），会产生稀疏数组浪费内存；(2) 类型转换丢失编译期类型检查。

  采用**显式映射表**替代裸 cast：

  ```cpp
  // core/geometry_data/node_flags.hpp
  enum class NodeFlag : uint8_t {
      FLUID = 0,
      SOLID_BOUNCE_BACK = 1,
      MOVING_WALL = 2,
      SOLID_CURVED = 3,
      INLET_VELOCITY = 4,
      INLET_PRESSURE = 5,
      OUTLET = 6,
      SYMMETRY = 7,
      PERIODIC = 8,
      // 显式计数——新增类型后自动增长
      COUNT  // 必须始终为最后一个枚举值
  };

  // domain/index_lists.hpp
  class IndexLists {
      // COUNT 作为编译期常量保证数组大小与枚举数量一致
      static constexpr size_t NUM_FLAGS = static_cast<size_t>(NodeFlag::COUNT);
      std::array<std::vector<Index>, NUM_FLAGS> lists_;
  public:
      void add_node(Index idx, NodeFlag flag) {
          auto id = static_cast<size_t>(flag);
          assert(id < NUM_FLAGS);  // Debug 下捕获非法 flag
          lists_[id].push_back(idx);
      }
      std::span<const Index> get_nodes(NodeFlag flag) const {
          return lists_[static_cast<size_t>(flag)];
      }
  };
  ```

  使用 `NodeFlag::COUNT` 哨兵值 + `std::array`（而非 `std::vector` 动态扩容）确保：
  - 编译期确定数组大小，无运行时 resize
  - 新增 flag 类型后 `COUNT` 自动更新数组大小
  - `assert` 在 Debug 下捕获错误枚举值
  - 连续枚举值保证数组无空洞，内存效率最优

---

#### 2.4 Cache Blocking 与遍历优化

LBM 的 Pull 方案是典型的内存带宽瓶颈算法。不做分块（tiling）时，每个时间步的数据工作集远超末级缓存容量，导致大量 capacity miss。本节定义框架级 cache blocking 策略。

**问题量化**（以 D3Q19 为例）：

| 参数 | 值 |
|------|-----|
| 每节点每步读写量 | ~304 bytes（19 reads × 8 + 19 writes × 8） |
| 1024³ 网格总流量 | ~326 GB / 步 |
| L3 cache 容量（典型） | 20–30 MB |
| 不做分块的 cache 驻留 | 仅 ~0.01% 数据在 cache 中 |

对于 SoA 布局（`f[parity][q][idx]`），Pull Gather 的 cache 行为具有强烈的各向异性：
- **x 方向邻居**（offset = ±1）：与顺序遍历方向一致，L1/L2 hit 率高
- **y 方向邻居**（offset = ±Nx）：stride=Nx，Nx 较大时 miss
- **z 方向邻居**（offset = ±Nx×Ny）：stride 最大，几乎总是 miss
- **对角线邻居**：同样高 miss 率

**框架级 Cache Blocking 策略**：

在 `domain/` 层引入遍历序抽象，不与物理 Block 绑定：

```
domain/
│
├── ... (现有)
│
└── ── 遍历序（Traversal Order）── "以什么顺序遍历节点以最大化 cache 复用"
    └── cache_blocking.hpp     分块策略与遍历序生成
```

```cpp
// domain/cache_blocking.hpp
struct BlockShape {
    Index bx, by, bz;  // 子块尺寸（如 32×8×4）
};

// 生成 cache-blocked 遍历序：将全领域划分为 bx×by×bz 的子块，
// 按 Morton (Z-order) 或 Hilbert 空间填充曲线排列子块，子块内部 x-major 顺序遍历。
// 返回一个 Index 重排数组——热路径通过此数组间接索引遍历节点。
class CacheBlockMapper {
public:
    /// 根据网格尺寸、Lattice 类型和 L2/L3 cache 大小计算最优子块形状
    static BlockShape optimize(Index Nx, Index Ny, Index Nz,
                               size_t cache_size_bytes, int Q);

    /// 生成重排后的节点索引序列
    std::vector<Index> build_traversal_order(
        Index Nx, Index Ny, Index Nz, BlockShape shape);
};
```

**子块形状的确定原则**：

对于 D3Q19 (Q=19) SoA 布局，一个 bx×by×bz 子块的工作集（仅 PdfField，不含 MacroField）约为：

$$W \approx 2 \times 19 \times bx \times by \times bz \times 8 \text{ bytes}$$

为使子块适配 L2 cache（~256 KB），典型 3D 子块约 `32 × 8 × 4 ≈ 1024 节点`，工作集约 310 KB（勉强入 L2）。实际调优需针对目标硬件测量。

**与 AoSoA 布局的协同**：未来引入 AoSoA 布局（`field.hpp` 中 `BlockSize` 模板参数）后，cache blocking 策略与 AoSoA 的 block size 应保持一致——AoSoA block 即为 cache blocking 的基本单元。这使 cache blocking 从"需要独立维护的间接数组"降级为"AoSoA 布局的自然副产品"。

**与 MPI 多块分解的协同**：物理 Block（`block.hpp`，用于 MPI 域分解）和 cache 子块（`cache_blocking.hpp`，用于单进程内的 cache 优化）是两个正交概念。一个物理 Block 内部可能包含多个 cache 子块。Cache BlockMapper 在每个物理 Block 内部独立生成遍历序。

**后端集成**：

```cpp
// backend 在遍历 IndexList 时，通过 CacheBlockMapper 重排遍历序
backend::parallelFor(cache_mapper.reorder(indices), [&](Index idx) {
    dynamics.collide_and_stream_at(idx, parity);
});
```

重排数组仅在初始化阶段构建一次（冷路径），热路径额外开销仅为一次间接索引查找（`permuted[i]` → `idx`），远小于 cache miss 减少带来的收益（典型加速 30–50%）。

**空间填充曲线选型**：Morton (Z-order) 实现简单（位交错），但在大尺寸各向异性网格上可能产生跨越整个域的跳跃。Hilbert 曲线局部性更优但实现复杂度高。建议框架默认采用 Morton 序作为初始实现，预留 Hilbert 扩展点。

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
          纯函数)            纯函数)         BGK→MRT→Cum)   Guo→EDM→SC)

包裹整个碰撞步骤的修饰器：
  SGS 湍流:  修改 [③] 中的 τ → τ_eff(|S|)          （sgs/，装饰器模式）
  多相流:    修改 [④] 中的力 (Shan-Chen)           （multiphase/）
             或修改 [②] 中的 f_eq (Free Energy)
  热/标量:   引入第二套分布函数 g_i, 不与 f_i 共享碰撞步骤（multi_distribution/）
```

此模型直接指导目录组织：每个子目录对应一个可替换点或修饰器层。

---

#### 3.1 基础工具函数（纯函数，无状态）

- **`equilibrium.hpp`**：离散平衡态分布函数 $f_i^{eq}$ 的计算。模板化于 Lattice，编译期展开。✅ 已实现。
- **`macroscopic.hpp`**：从 $f_i$ 积分还原宏观密度 $\rho$ 和速度 $\vec{u}$ 的内联工具。✅ 已实现。
- **`moment_transform.hpp`**：矩变换矩阵 $M$ 及其逆 $M^{-1}$。为 MRT/Cumulant 提供从速度空间到矩空间/累积量空间的变换。不同 Lattice（D2Q9 / D3Q19 / D3Q27）的 $M$ 矩阵正交基不同，集中定义在此避免散落各碰撞算子中。

---

#### 3.2 碰撞松弛算子 (`relaxation/`) — 可替换点 ③

碰撞算子的理论谱系——从速度空间到累积量空间，数值稳定性递增但计算量递增：

```
                    速度空间
                       │
        ┌──────────────┼──────────────┐
        │              │              │
      SRT/BGK         TRT           MRT (原始矩)
     (单一 τ)      (奇偶分离)     (矩空间多 τ)
        │                             │
        │              ┌──────────────┤
        │              │              │
        │        Central Moment    Cumulant
        │         (中心矩/级联)    (累积量)
        │              │              │
        └──────────────┴──────────────┘
                       │
                   Entropic
                  (熵约束)
```

| 算子 | 文件 | 弛豫参数 | 计算量 (D3Q19) | 特点 | 状态 |
|------|------|---------|----------------|------|------|
| **BGK / SRT** | `relaxation/bgk.hpp` | 1 个 τ | ~19 MAC/node | 最简单，高 Re 发散 | ✅ 已实现 |
| **TRT** | `relaxation/trt.hpp` | 2 个 τ (τ⁺, τ⁻) | ~19 MAC/node | 边界滑移修正，计算量同 BGK | ❌ |
| **MRT (Raw Moments)** | `relaxation/mrt.hpp` | Q 个 s_k | ~2×19² MAC/node | 矩空间独立调谐，高 Re 稳定 | ❌ |
| **Central Moment (Cascaded)** | `relaxation/central_moment.hpp` | Q 个 s_k | ~2×19² MAC/node | 伽利略不变性优于 MRT | ❌ |
| **Cumulant** | `relaxation/cumulant.hpp` | Q 个 ω_k | ~O(Q³) MAC/node | 无条件稳定，极高 Re / 强湍流 | ❌ |
| **Entropic** | `relaxation/entropic.hpp` | 1 个 α ( Lagrange 乘子) | ~19 MAC + 牛顿迭代 | 熵约束保证无条件稳定 | ❌ |
| **Regularized** | `relaxation/regularized.hpp` | 1 个 τ | ~19 MAC + 投影 | 过滤高阶幽灵模，常用作边界基类 | ❌ |

**关键设计决策：Pull 模式下碰撞的 Gather-then-Collapse 两阶段结构**

所有碰撞松弛算子共享一个**两阶段执行模板**，由 `relaxation/relaxation_kernel.hpp` 提供：

```cpp
// Phase 1: GATHER — 收集齐 f_in[0..Q)
// 关键：方向约定——对于方向 i，需要从 x - c_i 处拉取 f_i
//        因为到达 x 的粒子在上一时刻位于 x - c_i（以速度 c_i 运动了 dt）
//        x - c_i 的邻居在几何上对应方向 opp[i]（因为 c_{opp[i]} = -c_i）
// 隐含假设：调用此模板的节点为内部流体节点，所有 Q 个方向的邻居均存在
//           （由 Scheduler 的 inner_list 分类保证）
//
// 性能关键——使用预计算偏移数组而非坐标运算：
//   内部节点（Phase B2）使用 NeighborOffsets::gather_offset[Q]，
//   邻居寻址退化为纯整数加法：nei_idx = idx + gather_offset[i]
//   无分支、无坐标转换、无 optional 解包，编译器可自由 SIMD 向量化。
//   坐标运算的 neighbor_index() 仅用于外部节点（Phase B3）和边界处理（Phase B1）。
int next_parity = 1 - parity;
const auto& off = offsets.gather_offset;
for (int i = 0; i < Lattice::Q; ++i) {
    f_in[i] = pdfs.f(idx + off[i], i, parity);   // idx + offset 纯加法，零分支
}

// Phase 2: COLLAPSE — 宏观量 + 松弛 + 写入
auto [rho, u] = compute_macro<Lattice>(f_in);    // 来自 macroscopic.hpp
auto f_out = relax_op(f_in, rho, u, ...);        // 各碰撞算子实现
for (int i = 0; i < Lattice::Q; ++i) {
    pdfs.f(idx, i, next_parity) = f_out[i];
}
```

**方向约定说明**：`gather_offset[i]` 是沿 `opp[i]` 方向（即 `-c_i` 方向）的线性索引偏移量。在 Pull 方案下，f_i 从位点 `x - c_i` 迁移到 `x`，因此 Gather 阶段必须沿 `-c_i` 方向查找邻居。`gather_offset[i]` 在初始化时从 Lattice 方向向量和网格尺寸 Nx/Ny/Nz 计算一次（冷路径），热路径中仅为数组查表 + 整数加法。若错误地使用 `+c_i` 方向的偏移，将读取错误邻居的分布函数——所产生的静默物理错误在均匀流场中因初始平衡态碰巧掩盖，在复杂流动中才会暴露。

**内部节点与外部节点的寻址方式分离**：内部节点（`inner_list`，占全领域 > 90%）通过 `gather_offset` 纯加法寻址；外部节点（`outer_list`）和边界节点（Phase B1）通过 `neighbor_index()` 坐标运算寻址（见 [2.2 节 neighbor_index.hpp](#22-网格拓扑grid-topology)）。Scheduler 的三阶段分离（B1 边界 / B2 内部碰撞 / B3 外部碰撞）为这一性能分层提供了保证——B2 的 `inner_list` 中所有节点经 `IndexLists` 构建时验证，确实所有 Q 个方向均在域内。

**`relax_op` 的最小契约——扩增力项**：

原最小契约仅包含 `f_in`, `rho`, `u`, `RelaxParams`，遗漏了 3.3 节力方案需要修改 f_eq 或添加 Δf_i 的需求。Guo 格式需要体力 F 来修正 `u → u + τF/ρ` 并计算 Δf_i；EDM 需要知道 Δu=½FΔt/ρ。因此 `relax_op` 必须接收可选的力参数：

```cpp
// 输入：f_in[Q], rho, u, relaxation_params
//       force (可选)——Guo/EDM 等力方案需要；无体力时为 std::nullopt
// 输出：f_out[Q]
template <typename Lattice, typename RelaxParams>
std::array<real_t, Lattice::Q> relax_op(
    const std::array<real_t, Lattice::Q>& f_in,
    real_t rho, const Vector<real_t, Lattice::D>& u,
    const RelaxParams& params,
    std::optional<Vector<real_t, Lattice::D>> force = std::nullopt);
```

对于 BGK 无体力场景，`force` 参数为 `std::nullopt`，编译器优化为无额外开销的分支。力方案通过模板参数 `ForceScheme` 注入 Collapse 阶段，而非修改 `relax_op` 本身：

```cpp
// 力方案作为 Collapse 阶段的装饰器（编译期组合）
template <typename CollisionOp, typename ForceScheme>
struct ForceDecorator {
    static auto collapse(const std::array<real_t, Q>& f_in,
                         real_t rho, const Vector<real_t, D>& u,
                         const RelaxParams& params,
                         std::optional<Vector<real_t, D>> force) {
        return ForceScheme::apply(f_in, rho, u, params, force,
            [&](auto&&... args) { return CollisionOp::relax_op(args...); });
    }
};
```

**装饰器顺序**：当 SGS 和 Force 同时存在时，本设计选择 **Force 外 → SGS 内**（先施力修正再湍流修饰）。原因：Guo 格式的 f_eq 速度修正使用 τ（非 τ_eff），力贡献 δf_i 在松弛前叠加；SGS 随后修改 τ → τ_eff。若顺序颠倒，SGS 修改的 τ_eff 会被力方案忽略，引入 O(Δt²) 的系统误差。

**备选方案**：部分 LBM-LES 文献主张 Force 使用 τ_eff（即 SGS 在内、Force 在外），理由是从宏观 N-S 方程视角，外力 F 感受到的是总有效应力（分子黏性 + 湍流黏性）。此时预因子中的 τ 应替换为 τ_eff = τ + τ_sgs。两种顺序在已发表文献中均有出现，差异在于将力视为「解析尺度」物理（用 τ₀）还是「全尺度」物理（用 τ_eff）。架构上 `ForceDecorator` 的模板参数顺序决定了编译期组合结果——交换两个模板参数即可反转顺序。框架默认采用第一种方案（Force 外），用户在明确理解物理差异后可显式选择备选方案。

**物理耦合的固有复杂性**：需注意 SGS 和 Force 并非完全正交——SGS 计算应变率 |S| 依赖受力修正后的宏观速度 `u_eq = u + Δt·F/(2ρ)`，而 Force 的预因子需要 τ_eff。两者之间存在双向数据依赖，纯装饰器模式无法消除这一耦合。当前设计通过以下方式处置：(1) Phase A 的 `pre_collision_hook` 计算力并存入 `ForceField`；(2) Collapse 阶段先用力修正速度再计算非平衡态 → |S| → τ_sgs → τ_eff；(3) 若用户选择 Force 使用 τ_eff，则 Collapse 阶段内部调整顺序。这与文档 3.8 节和 6.2 节的 Phase A → Phase B 数据流一致。

**为什么 `collide_and_stream_batch` 不需要拆成两个接口**：Pull 模式下，「迁移」就是读取邻居数据 (Gather)，这在物理上与碰撞发生在同一次数据访问中。拆成两次遍历意味着两倍内存读取量——对内存带宽瓶颈的 BGK 是灾难性的。因此 `IDynamics::collide_and_stream_batch` 的融合签名保持不变，所有高级碰撞算子在内部使用 Gather-then-Collapse 模板。

---

#### 3.3 体力施加方案 (`force/`) — 可替换点 ④

体力不是碰撞后独立施加的外挂项，其施加方式与碰撞算子深度耦合。

| 力方案 | 文件 | 耦合方式 | 依赖 τ? | 说明 |
|--------|------|---------|---------|------|
| **Guo 格式** | `force/guo.hpp` | 修正 f_eq 中的 u → u + τF/ρ，并加 Δf_i | 是 | 工业标准，最通用 |
| **EDM** (Exact Difference Method) | `force/edm.hpp` | Δf_i = f_i^eq(ρ, u + Δu) - f_i^eq(ρ, u) | 否 | 与碰撞算子解耦，适合多相流 |
| **简单速度偏移** | `force/velocity_shift.hpp` | 仅修正 f_eq 中的 u | 是 | 最简单，低精度 |
| **Boussinesq 浮力** | `force/buoyancy.hpp` | F = ρ β g (T - T₀) | — | 热对流专用 |

每种力方案以独立类实现，通过模板参数与碰撞算子组合。

---

#### 3.4 亚格子湍流模型 (`sgs/`) — 碰撞算子的 τ 修饰器（装饰器模式）

SGS 模型的本质是**修改碰撞算子中的弛豫参数 τ → τ_eff**，而非独立的碰撞方案。这是一个装饰器模式：

```cpp
// SGS 装饰器：接受任意碰撞算子，修改其 τ
template <typename CollisionOp, typename SgsModel>
class SgsDecorator : public core::IDynamics {
    void collide_and_stream_batch(span<const Index> indices, int parity) override {
        // 1. Gather: 同普通碰撞
        // 2. 从非平衡态应力张量 Π_{ij}^{(1)} = Σ e_{iα} e_{iβ} (f_i - f_i^{eq}) 计算 |S|
        // 3. SgsModel::compute_tau_sgs(|S|) → τ_sgs
        // 4. τ_eff = τ + τ_sgs
        // 5. 用 τ_eff 调用被装饰碰撞算子的 Collapse 阶段
    }
};
```

| SGS 模型 | 文件 | τ_sgs 的确定方式 | 特点 |
|----------|------|-----------------|------|
| **Smagorinsky** | `sgs/smagorinsky.hpp` | τ_sgs = 3 (C_s Δ)² \|S\| / (ρ c_s²) | 最简单，Cs 常数需人工调 |
| **动态 Smagorinsky** | `sgs/dynamic_smagorinsky.hpp` | Cs 通过 Germano 恒等式动态计算 | 消除人工调参 |
| **WALE** | `sgs/wale.hpp` | 基于速度梯度张量的不变量 | 近壁面自动衰减，优于 Smagorinsky |
| **Vreman** | `sgs/vreman.hpp` | 基于速度梯度的代数表达式 | 低耗散，适合转捩流 |

**设计理由**：SGS 与碰撞算子是 **M × N 的组合关系**（4 种 SGS × 6 种碰撞算子 = 24 种组合）。装饰器模式避免为每种组合单独写一个类，且编译器将所有模板层内联，无虚函数调用链开销。

---

#### 3.5 多相流扩展 (`multiphase/`) — 跨可替换点 ② + ④

多相流模型在 LBM 中有三种**范式级不同**的实现路径，不可平铺为同级文件：

| 范式 | 子目录 | 理论基础 | 修改位置 | 与碰撞算子的耦合 | 实现复杂度 |
|------|--------|---------|---------|----------------|-----------|
| **Shan-Chen (伪势)** | `multiphase/shan_chen/` | 唯象粒子间作用力 | 可替换点 ④ (力) | 松散：任何碰撞算子 + Shan-Chen 力 | 低 |
| **Free Energy** | `multiphase/free_energy/` | 热力学第一性原理 | 可替换点 ② (f_eq) | 紧密：需修改 f_eq 的压力张量项 | 高 |
| **Color-Gradient (R-K)** | `multiphase/color_gradient/` | 界面张力 + 颜色分离 | 可替换点 ④ (力) + 界面重染色 | 中等 | 中 |

**Shan-Chen 的架构影响——需要 pre-collision hook + 力场存储**：

Shan-Chen 伪势力计算需要**邻居节点的密度**：
$$F(x) = -G \psi(\rho(x)) \sum_i w_i \psi(\rho(x + \vec{e}_i)) \vec{e}_i$$

这意味着在碰撞前需要获得全领域的 ρ 快照。这通过 `IDynamics` 的**可选的 pre_collision_hook** 实现（详见 3.7 节）。

**力场存储需求**：`pre_collision_hook` 计算出的 `F(x)` 必须在 Phase B 碰撞阶段使用（Guo 格式修正 f_eq 中的速度 + 添加 Δf_i）。pre_collision_hook 的输出不能仅存储为临时局部变量——每个节点的力向量必须在 Phase A 和 Phase B 之间持久化。为此在 `domain/` 的数据模型中增加 `ForceField`：

```cpp
// domain/force_field.hpp — 可选的力场存储（多相流 / IBM 等需要）
class ForceField {
    // SoA: 3 个独立 vector<double>，各 N 个元素，存储 Fx, Fy, Fz
    std::vector<real_t> fx_, fy_, fz_;
    bool active_;  // 无体力时整个 ForceField 不分配，节省内存
public:
    void allocate(Index N);
    Vector<real_t, 3> force(Index idx) const;
    void set_force(Index idx, const Vector<real_t, 3>& F);
    void clear();  // 每步开始时归零
    bool active() const { return active_; }
};
```

**`ForceField` 的分配决策提升至 `SimulationBuilder`**：力场的需求来源不限于 `IDynamics`——浸入边界法（IBM，`boundaries/ibm/`）和某些边界处理器同样需要向力场写入体力源项。因此 `ForceField` 的分配不由 `IDynamics::needs_pre_collision_hook()` 单独决定，而是由 `SimulationBuilder::build()` 统筹检查所有注册组件：

```cpp
// SimulationBuilder::build() 内部
bool need_force_field = false;
need_force_field |= dynamics_->needs_pre_collision_hook();  // Shan-Chen 等
need_force_field |= has_ibm_boundary_;                       // IBM 边界处理器
need_force_field |= config_.has_explicit_force();            // 用户显式体力场
if (need_force_field) {
    assembly.force_field.allocate(num_nodes);
}
```

BGK 单相流无此开销（`active_ == false`）。`pre_collision_hook`（Phase A）写入 `ForceField`，`collide_and_stream_batch`（Phase B）在 Collapse 阶段通过 `relax_op` 的 `force` 参数读取。Shan-Chen 和 IBM 共享同一个 `ForceField`——二者不会同时激活（Shan-Chen 用于多相流，IBM 用于流固耦合），无需多个力场。

#### 3.6 多分布函数扩展 (`multi_distribution/`) — 独立的第二套系统

某些物理扩展需要**额外的分布函数集**，它们与 f_i 的碰撞步骤独立运行：

| 物理扩展 | 子目录 | 分布函数 | 与流场的耦合 | 说明 |
|---------|--------|---------|-------------|------|
| **热对流 (Thermal)** | `multi_distribution/thermal/` | g_i (D2Q5 / D3Q7) | 双向（通过 Boussinesq 浮力） | 双分布函数 ADE-LBM |
| **组分传输 (Species)** | `multi_distribution/species/` | 每组分一套 g_i | 单向（被流场输送） | 可能带化学反应源项 |
| **被动标量 (Passive Scalar)** | `multi_distribution/passive_scalar/` | g_i (D2Q5) | 单向（被流场输送） | 最简单的多分布函数扩展 |

**注意**：这些扩展的 g_i 分布函数使用**独立的松弛时间和碰撞算子**（通常用 BGK 即可），与主 f_i 的碰撞算子选择无关。它们通过 `ISweep` 注册到同一个 Scheduler。

---

#### 3.7 IDynamics 接口的层次化设计

`core/interfaces/IDynamics.hpp` 提供**三层接口**，对应碰撞步骤的不同介入深度：

```cpp
class IDynamics {
public:
    // ===== Level 1: 核心融合接口（必须实现） =====
    // 所有碰撞算子必须实现。内部遵循 Gather-then-Collapse 两阶段模板。
    virtual void collide_and_stream_batch(
        std::span<const Index> indices, int current_parity) = 0;

    // ===== Level 2: 可选的碰撞前/后钩子 =====
    // 为多相流（需邻居密度快照）、IBM（需体力修正）等场景预留，
    // 避免这些特殊需求污染核心碰撞循环。

    /// 是否需要碰撞前扫描（如 Shan-Chen 交互力计算）
    virtual bool needs_pre_collision_hook() const { return false; }
    /// 在当前 parity 上执行碰撞前扫描
    virtual void pre_collision_hook(
        std::span<const Index> indices, int parity) {}

    /// 是否需要碰撞后扫描（如 IBM 体力修正）
    virtual bool needs_post_collision_hook() const { return false; }
    /// 在碰撞完成后执行修正
    virtual void post_collision_hook(
        std::span<const Index> indices, int parity) {}

    // ===== Level 3: SGS 修饰器（编译期组合，不在虚接口中） =====
    // SgsDecorator<CollisionOp, SgsModel> 是独立模板类，非虚继承。
    // 见 3.4 节。
};
```

**设计理由**：
- **Level 1 融合签名保持不动**：Pull 模式下 Gather 和 Collapse 的融合是物理必然，拆分只会增加内存流量。TRT/MRT/Cumulant 均在此接口下实现，内部切换到 Gather-then-Collapse 模板即可。
- **Level 2 钩子默认空实现**：BGK 等绝大多数碰撞算子不重写这些虚函数，零开销。仅 Shan-Chen 等需要时重写。
- **Level 3 编译期组合**：SGS 修饰器以模板实现，编译器将所有层内联，避免虚函数调用链。用户以 `using BgkSmag = SgsDecorator<BgkDynamics<...>, Smagorinsky>` 使用。

#### 3.8 Scheduler 的多阶段调度

对应上述三层接口，`pipeline::Scheduler` 将 sweeps 分组为强制顺序的阶段，详见 `pipeline/` 模块（第 6 节）。核心要点：

- **Phase B 内部强制执行 Pull 顺序**：边界 Sweep（B1）始终在碰撞 Sweep（B2/B3）之前执行。B1 在 Halo 通信之前执行，消除跨进程边界的 stale 数据竞争。Pull 方案下流体节点从邻居拉取数据，边界节点必须已填充——Scheduler 通过子阶段分离提供编译期/运行期保证。
- **Halo 交换的时间窗口**：B1 之后发起非阻塞通信，Phase B2 执行内部节点碰撞与通信重叠，Phase B3 之前等待完成。
- **稳定性守卫嵌入碰撞循环**（与收敛检测解耦）：ρ 和 u 在 Collapse 阶段已在寄存器中，零额外内存读取完成 NaN/负密度/马赫数检查。
- **收敛检测为周期性 Observer**，每 N 步执行一次。

---

### 4. `boundaries` — 边界条件体系（热路径）

**功能**：处理跨越几何界面或位于网格边缘的粒子行为。依赖 `core/interfaces/IBoundaryProcessor.hpp`。

**分类框架**：LBM 边界条件涉及三个正交维度，本设计严格分离它们以避免概念混淆：

| 维度 | 含义 | 说明 |
|------|------|------|
| **A. 物理边界类型** (WHAT) | 边界上施加的宏观物理约束 | 无滑移壁面、运动壁面、速度入口、压力边界、出流、自由滑移/对称、周期等 |
| **B. 实现技术** (HOW) | 未知分布函数 $f_i$ 的重建算法 | 反弹族、Zou-He 代数法、非平衡外推 (NEE)、正则化重构、平衡态直接赋值、IBM 体力法 |
| **C. 几何精度** (WHERE) | 边界相对笛卡尔网格的位置 | 平直贴体边界 vs. 曲面边界（需 q 值 + 法向插值），静态 vs. 运动 |

按**物理类型（维度 A）**组织顶层目录，每种物理类型下提供多种实现技术（维度 B），几何精度（维度 C）由具体实现感知。这与 `NodeFlag` 枚举及 `IndexLists` 的数据驱动执行模式自然对齐。

---

#### 4.1 壁面边界 (`boundaries/wall/`)

施加固体壁面的运动学约束。根据壁面是否运动、是否允许滑移，分为以下子类型：

| 物理子类型 | 实现技术 | 文件 | 说明 |
|-----------|---------|------|------|
| **无滑移静止壁面** (No-slip static) | 中点反弹 (Half-way Bounce-back) | `wall/bounce_back.hpp` | ✅ 已实现。LBM 默认壁面，简单、鲁棒、二阶精度 |
| **无滑移运动壁面** (No-slip moving) | 动量注入反弹 (Momentum-augmented Bounce-back) | `wall/moving_wall.hpp` | 粒子反弹时附加壁面动量修正项。典型用例：顶盖驱动流的移动盖板。**注意：顶盖驱动流是运动壁面，不是速度入口** |
| **自由滑移 / 对称面** (Free-slip / Symmetry) | 镜面反射 (Specular Reflection) | `wall/specular_reflection.hpp` | 法向动量翻转、切向动量保留。应用：对称面简化计算、无黏壁面近似 |
| **曲面静止壁面** (Curved static) | 插值反弹 IBB (Bouzidi / BFL / MLS) | `wall/interpolated_bb.hpp` | 读取 `SurfaceData::q` 进行空间插值反弹，消除阶梯误差，恢复曲面气动特性 |
| **微纳尺度部分滑移** (Partial slip) | 部分反弹 (Partial Bounce-back) | `wall/partial_bb.hpp` | 调节滑移长度 $L_s$，适用 Knudsen 数 $> 0.001$ 的微尺度流动 |

**选型指南**：
- 常规无滑移壁面 → 无条件选择 `bounce_back.hpp`（中点反弹）
- 壁面不贴网格（STL 曲面）→ 升级为 `interpolated_bb.hpp`，依赖 `SurfaceData` (q 值 + 法向)
- 顶盖驱动 / 旋转圆柱 → 使用 `moving_wall.hpp`，而非 inlet
- 对称面 / 远场无摩擦假设 → `specular_reflection.hpp`
- MEMS / 页岩纳米孔隙 → `partial_bb.hpp`

---

#### 4.2 流入流出边界 (`boundaries/inlet_outlet/`)

处理计算域开放边界的质量/动量通量。根据约束的物理量不同，分为三种独立类型：

**4.2.1 速度入口 (`inlet_outlet/velocity_inlet/`)**
- 物理约束：给定 $\vec{u}_{target}$，密度 $\rho$ 由内域外推
- 可选实现技术：

| 实现技术 | 文件 | 精度 | 稳定性 | 通用性 | 说明 |
|---------|------|------|--------|--------|------|
| Zou-He 速度边界 | `velocity_inlet/zou_he.hpp` | ★★★ 平直边界解析精确 | ★★ 角点需特殊处理 | ★★ 每个 Lattice 需单独推导 | ✅ 已实现。质量/动量严格守恒 |
| 非平衡外推 (NEE) | `velocity_inlet/nee.hpp` | ★★ 边界法向 O(Δx²) 误差 | ★★★ 角点统一处理 | ★★★ 一行代码切换 D2Q9/D3Q19/D3Q27 | 推荐作为工业框架默认 |
| 正则化边界 | `velocity_inlet/regularized.hpp` | ★★★ 保留更多矩信息 | ★★★ 高速/低黏下优于 NEE | ★★★ 同 NEE | 高雷诺数推荐 |
| 平衡态直接赋值 | `velocity_inlet/equilibrium_bc.hpp` | ★ 仅一阶，产生伪压力波 | ★★ | ★★★ | ✅ 已实现。**不推荐用于生产计算**，仅适合作教学示例 |

**4.2.2 压力边界 (`inlet_outlet/pressure_bc/`)**
- 物理约束：给定 $\rho_{target}$ (即给定 $p = \rho c_s^2$)，速度由内域外推
- 可选实现技术：

| 实现技术 | 文件 | 说明 |
|---------|------|------|
| Zou-He 压力边界 | `pressure_bc/zou_he.hpp` | 与速度入口对称的代数推导 |
| 反向反弹 (Anti-Bounce-Back) | `pressure_bc/anti_bounce_back.hpp` | 反弹符号取反以维持恒定压力 |
| NEE 压力边界 | `pressure_bc/nee.hpp` | 可复用速度入口的 NEE 框架，仅将已知量从 u 换为 ρ |

**4.2.3 出流边界 (`inlet_outlet/outflow/`)**
- 物理约束：$\partial \phi / \partial n = 0$（Neumann 型），既不固定 u 也不固定 ρ
- 可选实现技术：

| 实现技术 | 文件 | 适用场景 |
|---------|------|---------|
| 零梯度外推 | `outflow/zero_gradient.hpp` | ✅ 已实现。层流、低雷诺数足够 |
| 对流出口 (Convective Outflow) | `outflow/convective_outflow.hpp` | 高雷诺数涡脱落（如圆柱尾流），防止涡旋在出口处反射回计算域 |

**选型指南**：
- 速度入口 → 首选 NEE (通用 + 角点鲁棒)；若追求平直边界最高精度 → Zou-He
- 压力出口 → NEE 或 Anti-Bounce-Back
- 出流 → 低 Re 用零梯度；高 Re 涡脱落**必须**升级为对流出口
- **避免在 inlet/outlet 之间产生全局质量不平衡**：density drift 是 LBM 开放边界的常见陷阱

---

#### 4.3 周期性边界 (`boundaries/periodic/`)

| 物理含义 | 文件 | 说明 |
|---------|------|------|
| 计算域在指定方向无限重复 | `periodic.hpp` | 通过索引取模 (modulo) 实现，零误差，无需任何数学推导 |

周期性边界是与壁面、入口、出口**平级**的基本边界类型。其主要应用是：
- 模拟无限长/周期性重复域（如无限管道、周期性多孔介质）
- 统计均匀湍流的周期盒子模拟
- 在均匀方向消除边界效应

**注意**：周期性边界**不是**用来"消除入口/出口效应"的工具——这一目的是通过海绵层 (Sponge Layer) 或对流出口边界实现的。

---

#### 4.4 浸入边界法 (`boundaries/ibm/`)

浸入边界法 (Immersed Boundary Method) 在**范式上不同于以上所有边界**：它不是通过重建缺失的 $f_i$ 来施加约束，而是**在 N-S 方程中引入体力源项**来模拟固体对流体的作用力。

| 特点 | 反弹族 / NEE 等 | IBM |
|------|----------------|-----|
| 理论基础 | 分布函数重建 | 体力源项 $F_i$ 耦合 |
| 适用几何 | 静态曲面（IBB） | 大变形运动物体、流固耦合 |
| 数据更新 | 预计算一次 | 每时间步更新 Lagrangian 标记点 |
| 接口依赖 | `SurfaceData` (预计算) | 运行时几何查询接口 |

**归属理由**：虽然 IBM 和 IBB 都处理「物体不在网格上」的问题，但它们的数学本质和软件接口截然不同。将 IBM 独立为顶层子目录，避免与分布函数重建型边界混淆。

---

#### 4.5 边界注册与生命周期管理

`boundary_registry.hpp`：统一管理所有边界子实例的注册、初始化顺序和运行时状态更新（如运动壁面每步更新位置）。确保各边界按正确的依赖顺序执行（halo exchange 前后、碰撞前后）。

---

### 5. `communication` — MPI 域分解与 Halo 交换

**功能**：跨 MPI 进程的分布函数通信。独立于执行后端，但针对后端优化。

**子模块**：

- **`decomposition.hpp`**：三维笛卡尔 MPI 拓扑分解。
- **`halo_exchange.hpp`**：非阻塞 Halo 层通信接口（`MPI_Isend` / `MPI_Irecv`）。内部必须感知执行后端（如是否支持 CUDA-aware MPI，或打包解包时遵循 SoA/AoSoA 布局），暴露统一的 `beginExchange()` / `endExchange()`。

---

### 6. `pipeline` — 时间步调度与 Sweep 编排

**功能**：统筹"通信-碰撞-迁移-边界-IO"的执行顺序，强制执行 LBM Pull 方案的物理约束，管理时间步状态与可靠性。

**核心设计约束**：Pull 方案下，边界处理**必须**在碰撞之前执行——流体节点从邻居 Pull 数据时，边界节点必须已填充有效的分布函数。Scheduler 对此提供编译期或运行期强制保证，而非依赖用户手动排序。

---

#### 6.1 时间步状态管理 (`time_step_manager.hpp`)

将时间步元数据从调度逻辑中分离：

```cpp
class TimeStepManager {
    int current_parity_;   // 0 or 1
    Index step_;           // monotonic counter
public:
    int parity() const;
    Index step() const;
    void advance();        // parity = 1 - parity; step++;
};
```

**设计理由**：`Scheduler` 的职责是编排 Sweep 执行顺序。Parity 翻转和步数递增是时间步状态管理，不属于编排逻辑。分离后 Scheduler 只持有 `TimeStepManager` 引用，不管理其生命周期。

---

#### 6.2 三阶段调度器 (`scheduler.hpp`)

⚠️ 当前实现为平坦顺序循环——需升级为强制三阶段 + Pull 顺序约束。

```
Scheduler::execute_step():
│
├─ ForceField::clear() (若 active)  ← 每步开始时归零力场
│
├─ Phase A: PRE-COLLISION   ← 碰撞前邻居扫描（如 Shan-Chen 交互力）
│   └─ for sweep in pre_collision_sweeps_:
│           sweep->execute(parity, step)
│
├─ Phase B: COLLISION       ← 核心 Gather+Collapse+Write
│   ├─ 子阶段 B1: BOUNDARIES FIRST  ← Pull 硬约束 + 必须在 Halo 通信前
│   │   └─ for sweep in boundary_sweeps_:
│   │           sweep->execute(parity, step)
│   │
│   ├─ (若 MPI) beginHaloExchange()  ← B1 之后发起，与 B2 重叠
│   │
│   ├─ 子阶段 B2: 内部节点碰撞        ← 与 Halo 通信重叠
│   │   └─ for sweep in inner_collision_sweeps_:
│   │           sweep->execute(parity, step)
│   │           └─ 内嵌稳定性归约 (rho<=0, isnan, |u|>=c_s 在寄存器中检查)
│   │
│   ├─ (若 MPI) endHaloExchange()
│   │
│   └─ 子阶段 B3: 外部节点碰撞        ← 依赖 Halo 数据
│       └─ for sweep in outer_collision_sweeps_:
│               sweep->execute(parity, step)
│               └─ 内嵌稳定性归约 (同上)
│
├─ Phase C: POST-COLLISION  ← 碰撞后修正
│   └─ for sweep in post_collision_sweeps_:
│           sweep->execute(parity, step)
│
├─ 稳定性归约汇总 (每步)      ← 收集各 Block 的 err_mask，统一处理
│   └─ if (global_err_mask) → dump checkpoint + rollback / abort
│
├─ time_step_manager_.advance()   ← parity 翻转 + step 递增
│
└─ 周期性 Observers (每 N 步)     ← 收敛检测、探针、导出、checkpoint
    ├─ for observer in observers_:
    │       observer->process(step, parity_)
    └─ (若 step % checkpoint_interval == 0) io::CheckpointManager::save()
```

**关键设计决策**：

- **边界先于碰撞**（子阶段 B1 → B2）：Pull 方案下边界节点必须先填充，流体节点 Pull 时才能读到有效数据。当前 cavity_2d 例子中先 DynamicsSweep 后 BoundarySweep 的顺序是**逻辑错误**——仅因初始平衡态碰巧掩盖了问题。Scheduler 通过 `boundary_sweeps_` 和 `inner_collision_sweeps_` 的分离强制执行正确顺序。

- **B1 在 Halo 通信之前执行——消除进程边界竞争**：`beginHaloExchange()` 必须在 B1（边界 Sweep）**之后**发起，而非 Phase A 末尾。原因：曲面 IBB (`interpolated_bb.hpp`) 的插值反弹需要读取所有方向的邻居 f_i，其中部分 link 方向可能跨越 MPI 进程边界。若 B1 在 `beginHaloExchange` 之后执行，跨进程边界的 link 方向将读到未更新的 stale Halo 数据。将 B1 移至通信之前确保边界条件始终操作一致的本地数据。B1 仅处理边界层节点（~O(N²) for 3D），损失的重叠时间窗口可忽略不计。

- **Halo 交换的时间窗口**：B1 之后发出非阻塞通信，子阶段 B2 执行内部节点碰撞（与通信重叠），B3 之前等待通信完成。**重叠效率的量化模型**：设内部节点比例 α = N_inner / N_total，单进程计算时间为 T_comp，通信时间为 T_comm。有效重叠需满足 `(1-α)·T_comp + T_B1 ≥ T_comm`。强 scaling 下 α 下降，弱 scaling 下 α 恒定。框架在初始化时计算 α 并输出重叠效率预估；用户可根据预估调整块大小。

- **稳定性守卫嵌入碰撞循环——消除独立扫描的内存开销**：原先设计在 Phase C 之后对全领域 `MacroField` 做独立扫描（每步额外读取 3.2 GB for 10⁸ nodes），对 memory-bound 的 LBM 增加 ~50% 内存流量。修正方案：将稳定性检查嵌入 Gather-then-Collapse 模板的 Collapse 阶段——`compute_macro` 已计算 ρ 和 u（此时在寄存器中），零额外内存读取即可完成检查：

  ```cpp
  // 在 Collapse 阶段内——ρ 和 u 已在寄存器中，零额外访存
  auto [rho, u] = compute_macro<Lattice>(f_in);
  
  // 稳定性归约（无逐元素分支，SIMD 友好）
  err_mask |= (static_cast<uint64_t>(rho <= 0.0))
            | (static_cast<uint64_t>(std::isnan(rho)) << 1)
            | (static_cast<uint64_t>(u.squaredNorm() >= Lattice::cs_sq) << 2);
  
  auto f_out = relax_op(f_in, rho, u, ...);
  ```

  归约变量 `err_mask` 在每个 Block 计算结束后统一检查。对于 GPU 后端，使用 `atomicOr` 或 warp-level reduction 替代 per-thread mask。对于周期性 Observer 仍然需要 `MacroField` 独立扫描，但那是每 N 步一次（N=100~1000），带宽开销摊销至可忽略。

- **`MacroField` 单缓冲的并发安全契约**：`MacroField`（ρ, u）仅有一份数据（无双缓冲），Phase B 中多个线程并发写入各自节点的宏观量。这依赖于一个关键并发不变量——**所有并发执行的 Phase（B1 边界、B2 内部碰撞、B3 外部碰撞）绝对不跨节点读取 `MacroField`**。碰撞算子在 Collapse 阶段写入自身 idx 的 ρ 和 u，不读取邻居的 `MacroField`；边界处理器操作的是 `PdfField`（双缓冲），不依赖 `MacroField`。违反此契约（如在 Phase B 中调用需要邻居宏观量的梯度计算）将引入读写竞态 (Data Race)。需在 `MacroField` 的文档注释中显式声明这一契约，并在 `IndexLists` 构建时通过 `static_assert` 或运行时检查确保「需要邻居宏观量」的组件仅注册在 Phase A 或 Phase C（这些阶段与 Phase B 不并发）。

- **注册接口用 `unique_ptr` 而非 `shared_ptr`**：Scheduler 是 Sweep 的唯一所有者。用户通过 `add_sweep<ConcreteSweep>(args...)` 原地构造，消除 `make_shared` 样板。

- **Observer 用 `shared_ptr` 统一管理**：替代当前裸指针，消除生命周期悬空风险。

---

#### 6.3 Sweep 适配器 (`sweeps.hpp`)

⚠️ 当前仅实现了 `DynamicsSweep` 和 `BoundarySweep`，需新增 Pre/PostCollisionSweep。

```cpp
// 当前已实现
class DynamicsSweep : public ISweep { ... };    // ✅
class BoundarySweep : public ISweep { ... };    // ✅

// 待实现——对应三阶段模型
class PreCollisionSweep : public ISweep {       // Phase A: 碰撞前扫描
    IDynamics& dynamics_;
    span<const Index> indices_;
    void execute(int parity, Index) override {
        dynamics_.pre_collision_hook(indices_, parity);
    }
};

class PostCollisionSweep : public ISweep {      // Phase C: 碰撞后修正
    IDynamics& dynamics_;
    span<const Index> indices_;
    void execute(int parity, Index) override {
        dynamics_.post_collision_hook(indices_, parity);
    }
};
```

**`span<const Index>` 生命周期管理**：当前 Sweep 在构造时捕获 `span`，如果 `IndexLists` 后续被修改则悬空。修正方案：Sweep 存储 `shared_ptr<const IndexLists>` + `NodeFlag` 选择器，在执行时实时获取 `span`，确保视图始终有效。

---

#### 6.4 SimulationBuilder (`simulation_builder.hpp`)

⚠️ 当前为 34 行空壳——仅创建 PdfField、MacroField、IndexLists 三个 `shared_ptr`，不执行任何装配。需实现为真正的 Builder 模式。

**目标接口**：

```cpp
auto result = SimulationBuilder<CpuOmp, D3Q19>(config)
    .with_zones(zones)                 // 从 YAML zones 构建几何
    .with_dynamics<BgkDynamics>(omega) // 选择碰撞算子
    .with_sgs<Smagorinsky>(Cs)         // 可选：SGS 装饰器
    .with_observers({drag_probe})      // 注册观测器
    .build();                          // → 返回装配好的 Scheduler + 数据容器

// result.scheduler  → 可直接进入时间循环
// result.pdfs       → 用于后处理
// result.macro      → 用于 VTK 导出
```

Builder 的 `build()` 方法内部执行：
1. 分配所有数据容器（PdfField, MacroField, FlagField, IndexLists）
2. 创建碰撞算子实例（+ 可选的 SGS 装饰器）
3. 按 Pull 方案正确顺序注册三阶段 Sweep
4. 创建所有 BoundaryProcessor 并注册到 Phase B1
5. 注册 Observer
6. 返回 `SimulationAssembly` 结构体（含 Scheduler + 数据容器）

---

#### 6.5 收敛与稳定性检测 (`convergence_monitor.hpp`)

⚠️ 当前 `ConvergenceMonitor::check()` 将收敛检测和稳定性检查耦合在一起——需分离。

| 检测类型 | 执行频率 | 实现方式 | 归属 |
|---------|---------|---------|------|
| **稳定性守卫** | 每步（嵌入碰撞循环） | 碰撞 Collapse 阶段寄存器内归约（无独立扫描） | `relaxation/relaxation_kernel.hpp` 的 Collapse 阶段 |
| **收敛检测** | 每 100-1000 步 | Observer 接口 | `ConvergenceMonitor` 实现 `IObserver` |

**稳定性守卫已在 6.2 节重新设计**：从独立的 Phase C 后全领域扫描改为嵌入碰撞 Collapse 阶段。ρ 和 u 在 `compute_macro` 计算时已在寄存器中，零额外内存读取完成 NaN/负密度/马赫数检查。每 Block 计算结束后归约 `err_mask`，Scheduler 汇总处理。

**收敛检测的存储成本**：

收敛判据 `max |u^n - u^{n-1}| < tol` 需要存储上一检测时刻的完整速度场（每次收敛检测时将当前 u 快照存储为参考场）。对于 10⁸ 节点，这需要额外 ~2.4 GB（3 个 double 分量）。**设计决策**：

- **默认方案**：存储参考速度场（`std::vector<real_t> u_ref_[3]`），仅在 `ConvergenceMonitor` 内部持有。对于典型工作站（≥32 GB RAM），额外 2.4 GB 可接受。
- **内存受限备选**：采用滑窗取样——仅在关键区域（如尾流区、边界层）存储参考速度，全领域收敛用采样估计。提供 `ConvergenceMonitor::set_region(bbox)` 接口限定收敛检查范围。
- **备选收敛判据**：若完全不接受额外存储，可改用残差范数累计（`Σ|Δu|/Σ|u|`）的单步递推估计，仅需一个标量累加器而非完整向量场：

  ```cpp
  // 无额外存储的递推收敛估计（在碰撞循环内累加）
  real_t delta = (u_new - u_old).norm();
  residual_sum += delta;
  velocity_sum += u_new.norm();
  // 每 N 步: if (residual_sum / velocity_sum < tol) → converged
  ```

`ConvergenceMonitor` 改为纯粹的 `IObserver` 实现——仅做收敛残差计算，不再检查稳定性。

---

#### 6.6 时间步回滚与 checkpoint（预留）

大规模 LBM 计算可能运行数天，因局部发散丢失进度不可接受。预留接口：

```cpp
class Scheduler {
public:
    void save_checkpoint(const std::string& path);    // 序列化当前 parity + step + 场数据
    bool restore_checkpoint(const std::string& path); // 从 checkpoint 恢复
    void rollback();  // 回滚到上一个 parity（保留前一步状态）
};
```

回滚机制允许稳定性守卫触发后，自动降低 τ（增加稳定性）并从上一个 parity 重新执行——而非直接 abort。

---

#### 6.7 与其余模块的交互矩阵

| pipeline 消费 | 依赖模块 | 接口 | 频率 |
|--------------|---------|------|------|
| Phase A | `dynamics/` | `IDynamics::pre_collision_hook` | 每步（若需要） |
| Phase B1 | `boundaries/` | `ISweep::execute` → 包装 `IBoundaryProcessor` | 每步 |
| Phase B2/B3 | `dynamics/` | `IDynamics::collide_and_stream_batch`（内嵌稳定性归约） | 每步 |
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

- **`policy.hpp`**：统一 Backend Policy 接口。
- **`cpu_serial.hpp`** / **`cpu_omp.hpp`**。
- **`gpu_cuda.hpp`** / **`gpu_hip.hpp`**。

---

### 8. `observers` — 原位分析与诊断探针

**功能**：在运行时非侵入地提取工程宏观量（气动力系数、质量流率、动能等）和诊断信号（收敛、发散预警）。所有观测器实现 `core/interfaces/IObserver.hpp` 的 `process(step, parity)` 接口——接收 `parity` 参数以避免对 Scheduler 内部时序的隐式依赖。

**设计原则**：
- **只读约束**（编译器强制）：`process(step, parity) const`——Observer 修改模拟状态的代码无法编译
- **时间序列样板一次提取**：`CsvTimeSeriesObserver` 基类集中管理 interval + `ofstream` + CSV 头 + 行格式化，子类仅需实现 `compute(step, parity) -> vector<real_t>`
- **公式可追溯**：所有涉及 LBM 特定算法（如 MEM 力计算）的 Observer 必须标注文献引用和符号约定
- **统一输出可选**：Observer 可继续自管 CSV，也可通过 `ObserverOutputManager` 汇聚到 HDF5/VTK 统一输出

---

#### 8.1 公共基类 (`observer_base.hpp`)

消除 PointProbe 和 DragForce 中 ~70% 的重复样板代码：

```cpp
class CsvTimeSeriesObserver : public IObserver {
    std::ofstream out_;
    Index interval_;
protected:
    // 子类实现：返回一行的各列值（不含 step——基类自动写入）
    virtual std::vector<real_t> compute(Index step, int parity) = 0;
    void write_header(const std::vector<std::string>& columns);
public:
    CsvTimeSeriesObserver(const std::string& filepath, Index interval,
                          const std::vector<std::string>& columns);
    void process(Index step, int parity) const final;
};
```

子类从 ~45 行缩减到 ~15 行（仅实现 `compute()`）。

---

#### 8.2 气动力观测器

**已实现**：
- **`momentum_exchange_force.hpp`** — 动量交换法总力计算（改名自 `drag_force.hpp`，因为当前代码实际计算的是总力向量 F = (Fx, Fy, Fz)，而非沿来流方向的 Drag）。
  
  ⚠️ 当前实现待修正：
  - Parity 计算通过 `(step + 1) % 2` 猜测——改为接收 `process(step, parity)` 的 parity 参数
  - MEM 公式中的符号约定（`f_in + f_out` vs `f_in - f_out`）缺文献引用——需标注基于 Ladd (1994) 或 Wen (2014) 并验证 Pull 方案下的正确符号

**待实现**：
- **`force_coefficients.hpp`** — 将总力投影到流线坐标系，输出 Cd, Cl, Cs 系数。依赖用户指定的 `flow_direction` + `reference_area` + `reference_velocity`：

  ```cpp
  class ForceCoefficientsObserver : public CsvTimeSeriesObserver {
      Vector<real_t, 3> flow_dir_;   // 单位向量，来流方向
      real_t ref_area_, ref_vel_;    // 用于归一化
      MomentumExchangeForce mem_;    // 委托计算总力
      std::vector<real_t> compute(Index step, int parity) const override {
          auto F = mem_.compute_total_force(pdfs_, boundary_, parity);
          real_t q = 0.5 * RHO_0 * ref_vel_ * ref_vel_ * ref_area_;
          return {F.dot(flow_dir_) / q,   // Cd
                  (F - F.dot(flow_dir_) * flow_dir_).norm() / q,  // Cl  
                  F[2] / q};              // Cs (side)
      }
  };
  ```

- **`strouhal_number.hpp`** — 对 lift 信号做滑动窗口 FFT，在线输出 St。在圆柱绕流等案例中替代离线后处理。

---

#### 8.3 守恒量监控（LBM 健康诊断）

这些 Observer 直接回答「计算是否物理可信」，优先于可视化导出：

| Observer | 物理量 | 计算方法 | 状态 |
|----------|--------|---------|------|
| **`mass_flow_rate.hpp`** | ṁ = ∫ ρ u·n dA | 在 inlet/outlet 平面上求和 ρ(ux·nx + uy·ny + uz·nz)·dA | ❌ |
| **`kinetic_energy.hpp`** | E_k = ½∫ ρ\|u\|² dV | 全领域求和 ½ρ(u²+v²+w²) | ❌ |
| **`enstrophy.hpp`** | ℰ = ½∫\|ω\|² dV | 从速度梯度计算涡量后全领域求和 | ❌ |

**质量流率**和**动能**是两个最急迫的 Observer：
- 质量流率随时间漂移 → 质量不守恒 → 边界条件或碰撞算子配置错误
- 动能突然快速增长 → 发散前兆 → 触发 checkpoint + 降低 τ 或 abort

两者应在默认配置中自动启用（每 100 步采样，开销可忽略）。

---

#### 8.4 点采样与截面探针

- **`point_probe.hpp`** — 单节点 (ρ, u) 时间序列。✅ 已实现。

  待改进：支持多点批量采样（`vector<Index>` 而非单个 probe_idx），单帧 CSV 写一行而非多次 `<<`。

- **`flow_rate.hpp`** — 指定平面的体积/质量流率。❌ 待实现。

- **`line_probe.hpp`** — 沿线段采样（用于边界层剖面、速度型线）。❌ 待实现。

- **`cutting_plane.hpp`** — 二维截面提取（类似 ParaView Slice），输出 2D vti。❌ 待实现。

---

#### 8.5 运行时统计

用于 RANS/URANS 的运行时平均，避免存储全部时间步：

- **`time_averaged_field.hpp`** — 累加 $\langle u \rangle$ 和 $\langle u^2 \rangle$，输出时间平均速度和湍流强度 $u_{rms}$。❌ 待实现。

  ```cpp
  class TimeAveragedFieldObserver : public IObserver {
      std::vector<real_t> sum_u_, sum_uu_;  // 累加器
      Index count_;
  public:
      void process(Index step, int parity) const override {
          if (step < warmup_steps_) return;  // 跳过前 N 步的瞬态
          for (Index i = 0; i < num_nodes_; ++i) {
              sum_u_[i*3+0] += macro_.ux(i);
              // ...
          }
          count_++;
      }
      // done() → write <u> = sum_u_ / count_, u_rms = sqrt(<u²> - <u>²)
  };
  ```

---

#### 8.6 事件触发与 Observer 协作

当前 Observer 是纯间隔驱动。LBM 的物理需求还需要事件触发的观测：

| 事件 | 触发条件 | 动作 | 实现方式 |
|------|---------|------|---------|
| 涡脱落开始 | lift RMS > 阈值（10 步滑动窗口） | 提高 Cd/Cl 采样频率 | EventManager 订阅 LiftObserver 输出 |
| Cd 收敛 | \|Cd^n - Cd^{n-100}\| < ε | 触发最终导出 + 自动停止 | ConvergenceMonitor 变体 |
| 发散预警 | KineticEnergy 增长率 > 阈值 | dump checkpoint + alert | 内置在 KineticEnergy observer |
| 稳态检测 | max \|u^n - u^{n-1}\| < tol | 触发最终导出 + 停止 | 已有的 ConvergenceMonitor（改为 Observer） |

这需要 Observer 之间能互相查询输出，或一个 `EventManager` 汇聚 Observer 数据并触发动作。最低可行方案：Observer 返回一个 `Status` 枚举（`NORMAL` / `WARNING` / `CRITICAL`），Scheduler 在 observer 循环后检查并决策。

---

#### 8.7 Observer 输出的统一管理 (`observer_output.hpp`)

替代当前每个 Observer 各自 `ofstream << csv` 的散落模式：

```cpp
class ObserverOutputManager {
public:
    // 注册一个标量时间序列通道
    void add_scalar_series(const std::string& name, 
                           const std::vector<std::string>& columns,
                           std::function<std::vector<real_t>(Index, int)> source);
    
    // 统一写出（CSV / HDF5 / 嵌入 VTK FieldData）
    void flush(Index step) const;
};
```

Observer 注册数据源而不管理文件，manager 统一控制格式和写入频率。可与 `io::Exporter` 协同，将 Cd/Cl/mass_flow 等嵌入 VTK FieldData 中。

---

#### 8.8 与其余模块的交互

| Observer | 依赖 | 读取数据 | 输出格式 |
|----------|------|---------|---------|
| PointProbe | `domain/` | MacroField::rho/ux/uy/uz | CSV |
| ForceCoefficients | `domain/` + `core/geometry_data/` | PdfField + SurfaceData::normal/area | CSV |
| MassFlowRate | `domain/` | MacroField + FlagField (inlet/outlet 面) | CSV |
| KineticEnergy | `domain/` | MacroField | CSV |
| TimeAveragedField | `domain/` | MacroField | VTK/HDF5 (最终) |
| ConvergenceMonitor | `domain/` | MacroField | Scheduler 回调 |

---

### 9. `preprocessing` — 离线几何预处理（冷路径）

**功能**：将外部 CAD 或内置几何描述转化为 LBM 运行时所需的全部数据契约——`NodeFlag` 分类、`SurfaceData`（q 值 + 法向 + 面积权重）——供 `domain/` 和 `boundaries/` 消费。

**设计原则**：预处理管道严格遵从约束 A（冷热隔离）和约束 B（管道单向性）。所有预处理工具仅通过 `core/geometry_data/` 的数据契约与运行时模块通信。

---

#### 9.1 通用 LBM 预处理管道

完整管道的 4 个阶段：

```
[STL / 几何描述] ─→ [Phase 1: 解析] ─→ [Phase 2: 加速结构] ─→ [Phase 3: 体素化+检测] ─→ [数据契约]
                                                                      │
                                                          ┌───────────┼───────────┐
                                                          ↓           ↓           ↓
                                                     FlagField   SurfaceData   q 值
                                                    (NodeFlag)  (法向+面积)  (截断比例)
```

| 阶段 | 输入 | 输出 | 对应工具 |
|------|------|------|---------|
| **Phase 1: 解析** | STL 文件 / YAML 内置几何 | 三角面数组 + AABB | `stl_parser.hpp`, `indicators.hpp` |
| **Phase 2: 加速结构** | 三角面数组 | BVH 树 | `bvh.hpp` |
| **Phase 3: 体素化** | BVH + 网格参数 | `FlagField` | `voxelizer.hpp` |
| **Phase 4: Link 检测** | BVH + FlagField + Lattice 方向 | `SurfaceData`（q, normal, area_weight） | `link_detector.hpp` |

**注**：Phase 3 产出的 `FlagField` 对于 staircase 反弹已经够用（当前实现）。要实现曲面 IBB 必须执行 Phase 4。Phase 2（BVH）对于工业级 CAD 的三维体素化是**必须**的——O(N³×M) 的朴素复杂度在百万三角面时不可接受。

---

#### 9.2 子模块

**9.2.1 几何输入（Phase 1：解析）**

- **`stl_parser.hpp`** — 二进制 STL 文件解析。✅ 已实现。

  解析二进制 STL 格式（80 字节头 + 4 字节计数 + 50 字节/三角面），同时计算轴的包围盒（AABB）。当前仅支持二进制格式，待添加 ASCII STL 支持。

- **`indicators.hpp`** — 几何指示器体系。✅ 已实现基础，待扩展。

  定义 `IGeometryIndicator` 接口（`is_inside(point)`），提供可组合的几何原语：
  
  | 指示器 | 状态 | 说明 |
  |--------|------|------|
  | `BoxIndicator` | ✅ | 轴对齐包围盒 |
  | `MeshIndicator` | ✅ | STL 三角面封闭网格 |
  | `CylinderIndicator` | ❌ 待添加 | 圆柱体（最常用测试几何） |
  | `SphereIndicator` | ❌ 待添加 | 球体 |
  | `PlaneIndicator` | ❌ 待添加 | 半空间裁剪 |
  | `IndicatorUnion` | ✅ | CSG 布尔并 |
  | `IndicatorDifference` | ✅ | CSG 布尔差 |

  `CylinderIndicator` 和 `SphereIndicator` 是 CFD 验证中最常用的几何原语（圆柱绕流、球绕流），应内置以消除「为验证案例生成 STL」的额外工具链负担。

---

**9.2.2 空间加速（Phase 2：加速结构）**

- **`bvh.hpp`** — 三角面 Bounding Volume Hierarchy。❌ 待实现。

  将三角面组织到层次包围盒树中，将射线求交复杂度从 O(M)（遍历全部三角面）降到 O(log M)。

  **重要性**：工业 CAD 模型常有 10⁵–10⁶ 个三角面。对于 N³ = 10⁸ 的网格，朴素遍历产生 ~10¹³ 次求交运算——这是数小时 vs 秒级的差异。BVH 是预处理管道从「教学演示」到「工业可用」的最关键的单一优化。

  BVH 树的构建（Top-Down SAH 分治）在预处理阶段执行一次（冷路径），查询在 Phase 3/4 中重复使用。当前 `Voxelizer` 已实现 Möller-Trumbore 射线求交（[voxelizer.hpp](include/OpenCAL/preprocessing/voxelizer.hpp)），集成 BVH 时仅需将求交目标从 `vector<Triangle>` 切换为 `BVHNode`。

---

**9.2.3 体素化与 link 检测（Phase 3 & 4）**

- **`voxelizer.hpp`** — 射线求交 + binary inside/outside 判定。✅ 已实现，待增强。

  核心算法：Möller-Trumbore 射线-三角面求交 + 奇偶射线法判定点是否在封闭网格内部。当前实现输出 `vector<bool>`（每个节点是否在固体内），用于构建 `FlagField` 的 `SOLID_BOUNCE_BACK` 分类。

  **待增强**：
  - 集成 `bvh.hpp` 加速三角面查询
  - OpenMP 并行化：`#pragma omp parallel for collapse(3)` 对三重循环体素化（每个节点判定完全独立，天然并行）
  - 输出格式从 `vector<bool>` 扩展为直接写入 `FlagField`

- **`link_detector.hpp`** — Cut-Link 检测。❌ 待实现。

  **核心作用**：对于被 STL 曲面切割的网格（即 FlagField 中 `SOLID_CURVED` 节点），沿每个 Lattice 方向检测哪些 link 穿过了壁面，计算截断比例 q 和壁面法向。

  算法：对每个 `SOLID_CURVED` 节点，沿 Q 个离散速度方向发出射线，调用 `voxelizer.hpp` 中的 `ray_intersects_triangle`（已实现且返回 t 参数），记录交点参数：

  ```
  for each node flagged SOLID_CURVED:
      for each direction i in 0..Q-1:
          neighbor = node + e_i
          if neighbor is FLUID:                      // cut-link
              t = ray_intersects_triangle(node + e_i, -e_i, bvh)
              q_i = t / |e_i|                        // 截断比例 0 < q ≤ 1
              store SurfaceData(node, i, q_i, normal, area_weight)
  ```

  Link 检测的代价远小于全领域体素化（仅处理边界层节点，数量级为 O(N²) 而非 O(N³)），可以在体素化完成后立即执行。

- **`box_builder.hpp`** — 从 STL AABB + padding 计算 DomainBox。✅ 已实现。

  输入：STL AABB + 各方向 padding + 目标网格间距 dx。输出：`DomainBox`（包含 `Nx/Ny/Nz`、`domain_min`、`domain_max`、`dx`）。

---

**9.2.4 管道封装**

- **`preprocessing_pipeline.hpp`** — 统一预处理流程编排。❌ 待实现。

  当前 cylinder 例子中约 60 行样板代码（分配 FlagField → 遍历 zones → 创建 indicator → 三重循环设置 flag → 扫描 FlagField 构建 IndexLists → 创建 BoundaryProcessor）应封装到此。

  **设计决策——PreprocessingPipeline 与 SimulationBuilder 的职责边界**：

  原草案中 `PreprocessingPipeline::add_zone` 同时接受几何指示器 AND 边界处理器类型（`BounceBack()`, `VelocityInlet(u)`），导致预处理管道依赖 `boundaries/` 模块——**违背约束 B（管道单向性）**。修正后的职责分离：

  ```
  PreprocessingPipeline                  SimulationBuilder
  ───────────────────                    ─────────────────
  输入: STL / 内置几何 + 网格参数         输入: PreprocessingResult + 物理配置
  输出: PreprocessingResult              输出: SimulationAssembly
        ├── FlagField                           ├── Scheduler (含三阶段 Sweep)
        ├── SurfaceData (sparse)                ├── PdfField + MacroField
        ├── IndexLists                          ├── 具体 IBoundaryProcessor 实例
        └── ZoneDescriptors[]                   └── IDynamics 实例
             (zone名, NodeFlag类型, 几何元数据)
  ```

  `ZoneDescriptor` 是纯粹的 POD——描述一个 zone 的几何范围（AABB 或隐式函数标识）和对应的 `NodeFlag` 类型，**不包含**任何 `boundaries/` 模块的对象：

  ```cpp
  struct ZoneDescriptor {
      std::string name;
      NodeFlag flag_type;         // 该 zone 内部节点的类型
      // 供 SimulationBuilder 选择边界处理器的足够信息（类型标签，非实例）
      std::string boundary_kind;  // "bounce_back" | "velocity_inlet" | "convective_outflow" | ...
      std::any boundary_params;   // 类型擦除的边界参数（如 inlet 的 u_target）
  };
  ```

  `SimulationBuilder` 从 `ZoneDescriptor::boundary_kind` 查表创建对应的 `IBoundaryProcessor` 实例，完成几何→边界处理器的最后一步。这保留了约束 B 的单向性：预处理 NEVER include `<OpenCAL/boundaries/...>`。

  简化后的 `PreprocessingPipeline` 接口：

  ```cpp
  auto result = PreprocessingPipeline()
      .set_domain(dx, padding...)
      .add_zone("cylinder", CylinderIndicator(...), "bounce_back")
      .add_zone("inlet",    PlaneIndicator(x=0),   "velocity_inlet",
                VelocityInletParams{u_target, RHO_0})
      .add_zone("outlet",   PlaneIndicator(x=Lx),  "convective_outflow")
      .execute();
  
  // result.flag_field, result.index_lists, result.surface_data, result.zones
  // 传入 SimulationBuilder 完成边界处理器创建和 Scheduler 装配
  ```

  管道封装与 `pipeline::SimulationBuilder` 协同工作——`PreprocessingPipeline` 负责几何→数据契约 + 元数据，`SimulationBuilder` 负责元数据→具体边界处理器实例 + Scheduler 装配。

---

#### 9.3 与 `core/geometry_data/` 的契约关系

```
preprocessing/                           core/geometry_data/
─────────────                           ─────────────────────
voxelizer.hpp        ──输出──→          node_flags.hpp (NodeFlag 枚举)
link_detector.hpp    ──输出──→          surface_data.hpp (SurfaceData 结构体)
```

`SurfaceData` 是 per-link 的数据，不是 per-node。当前定义为 per-node 结构体（`q`、`normal`、`area_weight`），实际上只有 `SOLID_CURVED` 节点才需要。在实现 `link_detector.hpp` 时，应使用稀疏存储（如 `unordered_map<Index, vector<SurfaceData>>`）避免为全场节点分配 q 值和法向数组。

**文档中不再提 `q_table.hpp`**：q 值不是一个稠密全局场，而是边界层节点在特定方向上的稀疏属性。它更适合存储在 `SurfaceData` 中或作为其附属容器，无需独立的头文件。

---

#### 9.4 `Voxelizer::cross` 的归属

当前 `Voxelizer` 类中实现了一个独立的 `cross()` 函数（[voxelizer.hpp:14-20](include/OpenCAL/preprocessing/voxelizer.hpp#L14-L20)）。这是向量运算的基本操作，应移至 `core/math/vector.hpp` 中统一提供，避免在预处理和碰撞算子中重复实现。

---

### 10. `io` — 流场序列化与诊断基础设施

**功能**：流场数据的序列化与反序列化（导出、重启、崩溃诊断）、配置参数管理、日志诊断。当前包含三种不同职责——长期看 config 和 logger 应独立为子系统，io 专精于文件格式处理。

**设计原则**：
- **格式与数据解耦**：Exporter 不应硬绑定到特定场（MacroField），而应接受数据指针 + 元数据描述，支持多种场类型和派生量
- **并行 I/O 为默认**：单文件串行写入在大规模计算中是性能瓶颈；格式选择必须支持 MPI 并行写出
- **可靠性优先**：长时间运行的模拟必须有 checkpoint/restart 和崩溃诊断导出
- **不阻断时间步**：大网格导出耗时可能超过单个时间步的计算时间；支持异步后台写出

---

#### 10.1 流场导出 (`exporter.hpp`)

⚠️ 当前使用 VTK legacy (`STRUCTURED_POINTS`) 格式，存在硬性天花板——需升级为现代格式。

| 当前实现 | 限制 | 目标格式 |
|---------|------|---------|
| VTK legacy (`STRUCTURED_POINTS`) | 2GB 上限、不支持并行、无压缩 | VTK XML (`.vti`) |
| 单文件串行写入 | 阻塞模拟主循环 | 异步后台线程 + MPI 并行 |
| 仅导出 MacroField（ρ + u） | 调试时缺 f_i、几何、涡量 | 可扩展的场描述 API |
| 每次导出临时分配 `vector<float>` 缓冲 | 大网格时 400MB+ 重复分配 | 构造时预分配，复用至析构 |

**格式路线图**：

| 格式 | 用途 | 状态 | 说明 |
|------|------|------|------|
| **VTK XML ImageData (.vti)** | 可视化（ParaView 等） | ❌ 待实现 | 无 2GB 限制，支持压缩、FieldData 元数据 |
| **VTK XML Parallel (.pvti)** | MPI 并行可视化 | ❌ 待实现 | 元文件指向各进程的 .vti 分片 |
| **HDF5 (.h5)** | 并行 I/O、checkpoint/restart | ❌ 待实现 | 黄金标准：分块压缩、多维数据集、并行读写 |
| **Raw binary** | 最快 crash dump | ❌ 待实现 | 仅用于内部恢复，无外部工具兼容性 |
| **CSV** | 探针时间序列 | 部分覆盖 | observer 的 point_probe 已有 CSV 输出 |

**数据与格式解耦**：Exporter 应从「绑定到 MacroField」改为「接受数据描述符」：

```cpp
VtkXmlWriter writer("output/case/step_000100.vti", grid_meta);
writer.add_scalar("density", macro.rho_data());
writer.add_vector("velocity", macro.ux_data(), macro.uy_data(), macro.uz_data());
writer.add_scalar("flag", flag_field.data());           // 几何可视化
writer.add_derived("vorticity", compute_vorticity());    // 派生量
writer.close();
```

**可导出的场**：

| 场 | 来源 | 用途 |
|----|------|------|
| 密度 ρ, 速度 u | MacroField | 标准流场可视化 |
| 分布函数 f_i | PdfField | 发散诊断、重启 |
| NodeFlag 标签 | FlagField | 可视化几何/边界区域 |
| 涡量 ω = ∇×u | 从 MacroField 计算 | 涡结构识别 |
| Q-criterion / λ₂ | 从速度梯度计算 | 三维涡识别 |

**异步导出**：大网格导出耗时可达秒级，不应阻塞时间步循环。Exporter 提供异步模式——snapshot 复用双缓冲 macro 或拷贝当前 parity 数据，后台线程执行序列化。

**文件命名规范**：`{output_dir}/{case_name}/step_{step:06d}.vti`，同时写入 `metadata.yaml`（包含 Re, τ, Nx, Ny, Nz, dx, dt, 导出时间戳）。

---

#### 10.2 检查点与重启 (`checkpoint.hpp`)

❌ 文档列出但完全未实现。大规模 LBM 计算可能运行数天，在第 95000/100000 步 crash 后丢失全部进度不可接受。

**Checkpoint 状态清单**：

| 数据 | 大小 (N=10⁸, D3Q19) | 必需 | 说明 |
|------|---------------------|------|------|
| PdfField (2×Q×N) | ~30.4GB | ✅ | 两个 parity 都必须保存 |
| MacroField (4×N) | ~3.2GB | 可选 | 可从 f_i 重建，但保存可加速恢复 |
| FlagField (N) | ~100MB | ✅ | 几何数据不可丢失 |
| `parity` + `step` | ~16 bytes | ✅ | 时间步元数据 |

总计 ~34GB（未压缩），HDF5 分块压缩后可降至 ~10GB。

**接口**：

```cpp
class CheckpointManager {
public:
    /// 保存当前状态至目录
    void save(const std::string& dir, const PdfField&, const MacroField&, 
              const FlagField&, int parity, Index step);
    
    /// 从目录恢复状态；成功返回 true
    bool restore(const std::string& dir, PdfField&, MacroField&, 
                 FlagField&, int& parity, Index& step);
    
    /// 列出目录中可用的 checkpoint（按 step 排序）
    std::vector<Index> list_checkpoints(const std::string& dir) const;
    
    /// 自动清理旧 checkpoint（保留最近 N 个）
    void cleanup(const std::string& dir, size_t keep_count);
};
```

Checkpoint 策略通过配置控制：`checkpoint_interval`（每 N 步保存）、`checkpoint_keep`（保留最近几个）。

---

#### 10.3 崩溃诊断导出 (`crash_dump.hpp`)

`framework_design.md` 提到「崩溃前 Dump 遗言数据」但无实现。稳定性守卫（NaN/负密度）触发后，应在 abort/rollback 之前自动：

1. **导出 PdfField**（两个 parity）——诊断哪个方向、哪个节点先发散
2. **导出 MacroField**——最后一致的 ρ 和 u 快照
3. **导出 FlagField**——几何上下文
4. **导出 DivergenceReport**——发散的节点坐标、ρ、u、f_i 值
5. **写入诊断日志**——τ、Re、网格分辨率、发散步数

这对调试 LBM 发散极其有效——用户可以直接在 ParaView 中看到发散区域及其局部流动结构，比 gdb + 手工检查快几个量级。

```cpp
class CrashDump {
public:
    /// 在稳定性守卫触发后调用
    void dump(const std::string& crash_dir, 
              const PdfField&, const MacroField&, const FlagField&,
              Index step, const StabilityReport& report);
};
```

---

#### 10.4 配置管理 (`config.hpp`)

✅ 已实现基础的 ParamWeave 包装。待添加：

- **`validate()` 方法**：在 `load()` 之后、模拟启动之前执行 LBM 物理约束校验：

  | 校验项 | 条件 | 级别 |
  |--------|------|------|
  | τ > 0.5 | `tau <= 0.5` → 物理不稳定 | FATAL |
  | u_lbm < c_s | `u_lbm >= 0.577` → 违反不可压缩假设 | FATAL |
  | Re 与网格分辨率一致性 | `N < 10 × Re^(3/4)` → 边界层欠解析 | WARNING |
  | tau 与 omega 互斥 | 两者同时设置 → 歧义 | WARNING |
  | STL 文件存在性 | 文件路径不存在 | FATAL |
  | 网格尺寸合理性 | Nx*Ny*Nz < 1 → 空域 | FATAL |

  `validate()` 返回 `vector<ValidationMessage>`，包含 severity + 人类可读消息 + 建议修正。

- **`dump_schema()` 方法**：输出当前配置的完整 schema + 默认值到文件，作为算例模板。

**长期归属**：`config.hpp` 的职责是参数管理而非文件 I/O。在模块细化时可独立为 `config/` 子系统或与 `schema/` 并列。

---

#### 10.5 日志诊断 (`logger.hpp`)

✅ 已实现 `init_lbm_logger()`，负责：
- 配置 LogStream 异步文件写入 + 轮转（50MB × 3 文件）
- 配置 Assertor 策略（Throw 模式 + 日志集成）
- 运行时安全守卫宏已计划提取至 `core/safety_guards.hpp`——提取后 `logger.hpp` 仅保留 `init_lbm_logger()` 入口

---

## 二、目录组织结构

经过架构扁平化重构，`continuous/` 和 `discrete/` 模块已移除，`lbm/` 中的全部子模块提升至 `OpenCAL/` 顶层。全局头文件 `OpenCAL.hpp` 统一暴露所有模块。

```text
OpenCAL/
├── CMakeLists.txt
├── schema/
├── config/
├── contrib/
│
├── include/
│   └── OpenCAL/
│       ├── OpenCAL.hpp              # 全局伞头文件（统一暴露所有模块）
│       │
│       ├── core/                    # 编译期底座与核心契约（三层：类型→工具→接口）
│       │   ├── types.hpp            #   全局类型别名 (real_t, Index)
│       │   ├── constants.hpp        #   LBM 物理常量 (ρ₀, τ_min 等)
│       │   ├── safety_guards.hpp    #   运行时安全守卫宏 (LBM_HOT_ASSERT, ASSERT_LBM_STABLE)
│       │   ├── math/                #   数值向量工具 (dot, cross, normalize...)
│       │   │   └── vector.hpp
│       │   ├── lattice/             #   离散速度模型描述符 (D2Q9, D3Q19, D3Q27)
│       │   │   ├── D2Q9.hpp
│       │   │   ├── D3Q19.hpp
│       │   │   └── D3Q27.hpp
│       │   ├── unit_conversion.hpp  #   物理↔格子单位转换
│       │   ├── geometry_data/       #   冷热共享数据契约
│       │   │   ├── node_flags.hpp   #     NodeFlag 枚举
│       │   │   └── surface_data.hpp #     SurfaceData (q值、法向、面积)
│       │   └── interfaces/          #   所有扩展点接口枢纽（约束 C）
│       │       ├── ISweep.hpp       #     执行单元（碰撞/边界/pre-post hook）
│       │       ├── IObserver.hpp    #     只读观测器
│       │       ├── IDynamics.hpp    #     碰撞算子（三层设计）
│       │       ├── IBoundaryProcessor.hpp # 边界处理器
│       │       └── ContextTypes.hpp #     TopologyQuery + NodeContext POD
│       │
│       ├── domain/                  # 运行时空间表示与数据容器
│       │   ├── field.hpp            #   PdfField + MacroField（SoA 存储）
│       │   ├── flag_field.hpp       #   FlagField（NodeFlag 分类标签）
│       │   ├── block.hpp            #   单块网格 + Ghost Layer 管理
│       │   ├── block_forest.hpp     #   多块/八叉树管理器（预留 AMR）
│       │   ├── neighbor_index.hpp   #   统一邻居索引（消除热路径重复寻址）
│       │   ├── neighbor_offsets.hpp  #   预计算邻居偏移数组（内部节点纯加法快速路径）
│       │   ├── indexing.hpp         #   (x,y,z) ↔ flat_index 映射
│       │   ├── index_lists.hpp      #   按 NodeFlag 分组索引（数据驱动执行）
│       │   ├── cache_blocking.hpp   #   Cache blocking 遍历序（Morton/Hilbert 分块）
│       │   └── force_field.hpp      #   可选的节点力场（多相流/IBM 共享）
│       │
│       ├── dynamics/                # 流体动力学内核（按碰撞步骤的可替换点组织）
│       │   ├── equilibrium.hpp      #   f_i^eq 计算（不可替换，纯函数）
│       │   ├── macroscopic.hpp      #   ρ, u ← f_i（不可替换，纯函数）
│       │   ├── moment_transform.hpp #   矩变换矩阵 M 及 M⁻¹（供 MRT/Cumulant 使用）
│       │   ├── relaxation/          #   碰撞松弛算子（可替换点 ③）
│       │   │   ├── relaxation_kernel.hpp #  Gather-then-Collapse 通用模板
│       │   │   ├── bgk.hpp          #     BGK / SRT ✅
│       │   │   ├── trt.hpp          #     Two Relaxation Time
│       │   │   ├── mrt.hpp          #     MRT (原始矩)
│       │   │   ├── central_moment.hpp #   Central Moment / Cascaded
│       │   │   ├── cumulant.hpp     #     Cumulant
│       │   │   ├── entropic.hpp     #     Entropic LBM
│       │   │   └── regularized.hpp  #     Regularized (亦可作用于边界)
│       │   ├── force/               #   体力施加方案（可替换点 ④）
│       │   │   ├── guo.hpp          #     Guo 格式（工业标准）
│       │   │   ├── edm.hpp          #     Exact Difference Method
│       │   │   ├── velocity_shift.hpp #   简单速度偏移
│       │   │   └── buoyancy.hpp     #     Boussinesq 浮力
│       │   ├── sgs/                 #   湍流修饰器（装饰 τ，装饰器模式）
│       │   │   ├── sgs_decorator.hpp #    SGS 装饰器模板
│       │   │   ├── smagorinsky.hpp  #     标准 Smagorinsky
│       │   │   ├── dynamic_smagorinsky.hpp # 动态 Smagorinsky
│       │   │   ├── wale.hpp         #     WALE
│       │   │   └── vreman.hpp       #     Vreman
│       │   ├── multiphase/          #   多相流扩展（跨可替换点 ②+④）
│       │   │   ├── shan_chen/       #     伪势模型（力方案）
│       │   │   │   ├── pseudopotential.hpp # ψ(ρ) + 多种 EOS
│       │   │   │   └── interaction_force.hpp # 粒子间作用力
│       │   │   ├── free_energy/     #     自由能模型（修改 f_eq）
│       │   │   │   └── free_energy.hpp
│       │   │   └── color_gradient/  #     颜色梯度模型
│       │   │       └── color_gradient.hpp
│       │   └── multi_distribution/  #   多分布函数扩展（独立的第二套 g_i）
│       │       ├── thermal/         #     热对流 ADE-LBM
│       │       │   └── ade_solver.hpp
│       │       ├── species/         #     组分传输
│       │       │   └── species_transport.hpp
│       │       └── passive_scalar/  #     被动标量
│       │           └── passive_scalar.hpp
│       │
│       ├── boundaries/              # 边界处理器（按物理类型→实现技术组织）
│       │   ├── boundary_registry.hpp #   统一注册与生命周期管理
│       │   ├── wall/                 #   壁面边界
│       │   │   ├── bounce_back.hpp   #     中点反弹（默认无滑移壁面）
│       │   │   ├── moving_wall.hpp   #     动量注入反弹（运动壁面）
│       │   │   ├── specular_reflection.hpp # 镜面反射（自由滑移/对称面）
│       │   │   ├── interpolated_bb.hpp #   插值反弹 Bouzidi/BFL（曲面壁面）
│       │   │   └── partial_bb.hpp    #     部分反弹（微纳尺度滑移）
│       │   ├── inlet_outlet/         #   流入流出边界
│       │   │   ├── velocity_inlet/   #     速度入口（u 已知）
│       │   │   │   ├── zou_he.hpp    #       Zou-He 速度边界
│       │   │   │   ├── nee.hpp       #       非平衡外推
│       │   │   │   ├── regularized.hpp #     正则化边界
│       │   │   │   └── equilibrium_bc.hpp #  平衡态赋值（仅教学用）
│       │   │   ├── pressure_bc/      #     压力边界（ρ 已知）
│       │   │   │   ├── zou_he.hpp    #       Zou-He 压力边界
│       │   │   │   ├── anti_bounce_back.hpp # 反向反弹
│       │   │   │   └── nee.hpp       #       非平衡外推
│       │   │   └── outflow/          #     出流边界（Neumann 型）
│       │   │       ├── zero_gradient.hpp #   零梯度外推
│       │   │       └── convective_outflow.hpp # 对流出口
│       │   ├── periodic/             #   周期性边界
│       │   │   └── periodic.hpp
│       │   └── ibm/                  #   浸入边界法（体力范式）
│       │       └── ibm_lbm.hpp
│       │
│       ├── communication/           # 域分解与 MPI
│       │   ├── decomposition.hpp
│       │   └── halo_exchange.hpp
│       │
│       ├── pipeline/                # 时间步调度与 Sweep 编排
│       │   ├── time_step_manager.hpp #   时间步状态管理（parity, step）
│       │   ├── scheduler.hpp         #   三阶段强制执行调度器
│       │   ├── sweeps.hpp            #   Sweep 适配器（Dynamics/Boundary/Pre/Post）
│       │   ├── simulation_builder.hpp #   Builder 模式统一装配
│       │   └── convergence_monitor.hpp #  收敛检测（纯 IObserver，与稳定性解耦）
│       │
│       ├── backend/                 # 纯执行器
│       │   ├── policy.hpp
│       │   ├── cpu_serial.hpp
│       │   └── cpu_omp.hpp
│       │
│       ├── observers/               # 原位分析与诊断探针
│       │   ├── observer_base.hpp     #   CsvTimeSeriesObserver 公共基类
│       │   ├── point_probe.hpp       #   单/多点 (ρ,u) 采样 ✅
│       │   ├── momentum_exchange_force.hpp # 动量交换法总力计算 ✅（改名自 drag_force）
│       │   ├── force_coefficients.hpp #   Cd, Cl, Cs 系数
│       │   ├── strouhal_number.hpp   #   在线 Strouhal 数（滑动窗口 FFT）
│       │   ├── mass_flow_rate.hpp    #   质量流率监控（守恒性验证）
│       │   ├── kinetic_energy.hpp    #   动能监控（发散预警）
│       │   ├── enstrophy.hpp         #   涡量平方积分
│       │   ├── flow_rate.hpp         #   截面体积流率
│       │   ├── time_averaged_field.hpp # 运行时平均场（RANS 统计）
│       │   ├── line_probe.hpp        #   沿线段采样（边界层剖面）
│       │   ├── cutting_plane.hpp     #   二维截面提取
│       │   └── observer_output.hpp   #   统一输出管理（CSV/HDF5/VTK FieldData）
│       │
│       ├── preprocessing/           # 离线几何预处理（管道单向：STL → FlagField + SurfaceData）
│       │   ├── stl_parser.hpp        #   二进制 STL 解析 + AABB（待添加 ASCII）
│       │   ├── indicators.hpp        #   几何指示器体系（Box/Mesh/Cylinder/Sphere/Plane + CSG）
│       │   ├── bvh.hpp               #   BVH 三角面加速结构（待实现）
│       │   ├── voxelizer.hpp         #   射线求交 + binary inside/outside → FlagField
│       │   ├── link_detector.hpp     #   Cut-link 检测 → SurfaceData (q, normal, area)
│       │   ├── distance_field.hpp    #   全局 SDF（可选，供 IBM 等方法使用）
│       │   ├── box_builder.hpp       #   AABB + padding → DomainBox
│       │   └── preprocessing_pipeline.hpp #  Zones → FlagField + SurfaceData + IndexLists 统一封装
│       │
│       ├── io/                      # 流场序列化与诊断基础设施
│       │   ├── exporter.hpp          #   流场导出（VTK XML / HDF5，异步）
│       │   ├── checkpoint.hpp        #   检查点写出与重启读入
│       │   ├── crash_dump.hpp        #   崩溃诊断导出（发散时自动 dump）
│       │   ├── config.hpp            #   ParamWeave 配置管理（含 validate()）
│       │   └── logger.hpp            #   日志诊断入口（init_lbm_logger）
│       │
├── examples/
│   ├── cavity_2d/                   # 顶盖驱动流（D2Q9 BGK）
│   └── cylinder/                    # 圆柱绕流（D3Q19 BGK + STL 预处理）
│
├── tests/
├── tools/
│   └── OpenCAL-Studio/              # 交互式可视化应用（模型待迁移至 LBM 架构）
└── contrib/
```

---

## 三、关键设计决策说明

| 决策 | 内容 | 理由 |
|---|---|---|
| **提纯 `core/interfaces/`** | `ISweep` 等接口顶置，引入 `ContextTypes` | 打破双向依赖，且用 POD 结构防范 `IDynamics` 成为上帝头文件 |
| **统一共享数据契约** | `NodeFlag` 与统一的 `SurfaceData` (含 q 与法向) 移至 `core` | 保障冷热单向隔离，补全 `observers` 计算所需数据，消除状态同步冗余 |
| **细化扩展点签名** | 仅依赖 `ContextTypes` 注入上下文变量 | 满足复杂边界（需查邻居）与变弛豫时间需求，且不污染接口层 |
| **内存与后端的模板解耦** | `field.hpp` 内存布局必须与 `backend::policy` 在编译期深度绑定 | 类似 `Kokkos::View`，确保 GPU 强制走 SoA，CPU 按需 AoSoA，避免热路径中错误的内存跨度 |
| **`domain/` 命名与三层组织** | 保留 `domain` 命名（不采用 `mesh`），内部分为场数据 / 网格拓扑 / 执行元数据三个子层 | LBM 社区避免 "mesh" 一词以区别于 FVM/FEM 贴体网格；`domain` 与 `core/lattice/` 形成编译期/运行期对照；三层内部分离「存什么」「如何分布」「如何遍历」三种职责，新增 `neighbor_index.hpp` 和 `indexing.hpp` 消除当前热路径中的重复寻址代码 |
| `preprocessing/` 而非 `geometry/` | 语义准确：体素化是离线工具，不是运行时几何描述 | 约束 A/B；规避 OpenLB `geometry/` 冷热混入 |
| `communication/` 独立 | 负责物理分解，但底层解包需后端感知 | 逻辑上解耦计算，物理上结合后端以支持 GPU-Direct 等优化 |
| `pipeline/` 独立 | 调度逻辑有专属位置，不散落在 `main()` 里 | 支持 LBM 特有的碰撞-迁移-通信复杂重叠时序控制 |
| **显式单位转换** | `core/unit_conversion.hpp` 负责物理/格子映射 | 避免 LBM 新手最常见的初始化错误 |
| **强类型配置驱动** | 引入 `ParamWeave` 摒弃全局变量和字典查询 | 实现编译期键值校验，并能自动输出标准配置模板 |
| **统一异常与零开销断言** | `assertor` 深度融合，热路径纯宏防御 | 极大地降低 Debug 成本，同时通过约束 D 避免拖累热点性能 |
| **边界条件的三维正交分类** | 按物理类型（WHAT）→ 实现技术（HOW）→ 几何精度（WHERE）三层组织 `boundaries/` | 消除「运动壁面 vs. 速度入口」「IBB vs. IBM」「周期 vs. 消除出口效应」等常见概念混淆；与 `NodeFlag` 枚举和 `IndexLists` 的数据驱动执行自然对齐；新物理类型或新实现技术可独立扩展而不破坏现有分类 |
| **碰撞步骤的 5 可替换点模型** | `dynamics/` 按碰撞步骤的注入点组织：①宏观量 ②f_eq ③松弛 ④力 ⑤多分布函数；每个子目录对应一个可替换点 | 消除「`collision/` 命名过大」「`force_terms.hpp` 平级放置」「`sgs/` 独立性假象」「`multiphase/` 低估多样性」「`scalar/` 太模糊」五个问题；`relaxation/` 替代原 `collision/` 精确描述内容 |
| **Gather-then-Collapse 两阶段模板** | 所有碰撞算子（BGK→Cumulant）共享统一的 Gather 阶段，仅 Collapse 不同。Gather 沿 `opp[i]` 方向（`x - c_i`）拉取邻居数据，对应 Pull 方案的物理迁移方向；Collapse 阶段 `relax_op` 接收可选 `force` 参数支持力方案 | Pull 模式下 Gather（读取邻居）和 Collapse（松弛）的融合是物理必然，拆分会加倍内存流量；`opp[i]` 方向的显式约定消除了"向 +c_i 还是 -c_i 取数据"的实现歧义；力参数使 Guo/EDM 等方案可注入 Collapse 阶段而不破坏两阶段模板的统一性 |
| **碰撞前/后钩子** | `IDynamics` 提供 `pre_collision_hook` / `post_collision_hook`，默认空实现；`ForceField` 作为 pre→post 钩子的状态传递通道（Phase A 写入力场，Phase B 碰撞读取） | Shan-Chen 多相流需在碰撞前获得全领域 ρ 快照来算交互力，IBM 需在碰撞后施加体力修正；钩子模式让 BGK 等绝大多数碰撞算子不为此支付虚函数开销；`ForceField` 仅在需要时分配（`active_` flag），无体力场景零内存开销 |
| **SGS + Force 装饰器顺序** | 当 SGS 和 Force 同时存在时，Force 在外层（先施力修正），SGS 在内层（后修饰 τ） | Guo 格式的 f_eq 速度修正使用原始 τ（非 τ_eff），力贡献 δf_i 在松弛前叠加；若顺序颠倒，SGS 修改的 τ_eff 会被力方案忽略，引入 O(Δt²) 系统误差 |
| **SGS 装饰器模板** | `SgsDecorator<CollisionOp, SgsModel>` 编译期组合碰撞算子和湍流模型 | 消除 M×N 组合爆炸（4 SGS × 6 碰撞算子 = 24 组合），编译器将所有模板层内联，无虚函数调用链开销 |
| **Scheduler 三阶段调度 + B1 先于 Halo** | Phase A (pre-collision) → B1 (边界，在 Halo 通信前) → `beginHaloExchange` → B2 (内部碰撞，与通信重叠) → `endHaloExchange` → B3 (外部碰撞) → Phase C (post-collision) | 对应 IDynamics 的三层接口；B1 在 Halo 通信之前执行，消除曲面 IBB 跨进程边界的 stale Halo 数据竞争；BGK 单相流仅 Phase B 执行，零额外开销 |
| **稳定性守卫嵌入碰撞循环** | NaN/负密度/马赫数检查在 Gather-then-Collapse 模板的 Collapse 阶段执行（ρ 和 u 已在寄存器中），每 Block 计算后归约汇总 | 消除独立全领域 `MacroField` 扫描（每步额外 ~50% 内存流量）；寄存器内检查零额外访存；GPU 上用 `atomicOr` 或 warp-level reduction；收敛检测作为周期性 Observer 独立运行 |
| **core 三层架构** | core 按依赖方向分为三层：最底层（types + constants + safety_guards）→ 工具层（math + lattice + unit_conversion + geometry_data）→ 接口层（interfaces），严格单向依赖 | 最底层零依赖（可被所有模块包含），工具层引入轻量计算，接口层依赖工具层但不依赖任何运行时模块；三层分离使包含路径清晰可审计 |
| **安全守卫归 core 所有** | `LBM_HOT_ASSERT` / `ASSERT_LBM_STABLE` 从 `io/logger.hpp` 提取至 `core/safety_guards.hpp` | 消除热路径模块（`domain/field.hpp`、`dynamics/collision/bgk.hpp`）对 IO 基础设施的非必要依赖；冷/热路径断言在 core 中统一分类和管理 |
| **所有扩展点集中 `core/interfaces/`** | `IObserver` 从 `observers/interface.hpp` 迁移至 `core/interfaces/IObserver.hpp`，与 ISweep/IDynamics/IBoundaryProcessor 并列 | 满足约束 C（所有扩展点集中稳定暴露）；Scheduler 以统一的抽象处理 ISweep（修改状态）和 IObserver（只读采样），消除两套注册表的复杂性 |
| **TopologyQuery 作为邻居索引的唯一权威** | `ContextTypes::TopologyQuery::neighbor_index()` 是碰撞和边界中邻居寻址的唯一实现；当前 `BgkDynamics` 和 `BounceBack` 中的重复实现迁移至消费此方法 | 消除三处独立实现的 ~70 行重复代码；`TopologyQuery` 虽无虚函数，但作为接口消费方（IDynamics/IBoundaryProcessor）的共同依赖，保留在 `interfaces/` |
| **Pull 强制的边界-碰撞顺序** | Scheduler Phase B 内部强制执行 B1(边界) → B2(内部碰撞) → B3(外部碰撞)，边界始终先于碰撞；B1 在 `beginHaloExchange()` 之前执行 | Pull 方案下流体节点从邻居拉取数据，边界节点必须已填充有效的 f_i；B1 先于 Halo 通信消除了曲面 IBB 跨进程边界的 stale 数据竞争；Scheduler 通过子阶段分离提供编译期/运行期保证 |
| **neighbor_index 按使用场景分层** | 内部节点（Phase B2）使用 `NeighborOffsets::gather_offset[Q]` 预计算偏移数组，热路径纯加法 `idx + off[i]`，零分支、SIMD 友好；外部/边界节点（Phase B1/B3）使用 `neighbor_index()` 坐标运算 + `std::optional<Index>` 返回，安全但高开销 | 内部节点占全领域 > 90%，若也走坐标运算（1D→3D 整数除法+取模，~20 时钟周期/次，×19 方向），每步浪费数千万周期且破坏 SIMD 向量化；分层后仅 < 10% 的节点支付坐标运算开销，且 `optional` 解包仅出现在外部/边界路径；Scheduler 的 inner/outer 分离为分层提供了编译期保证 |
| **neighbor_index 去除 BoundaryHandling + 双输出** | `neighbor_index()` 返回 `std::optional<Index>` 替代 `Index(-1)` 哨兵；移除 `BoundaryHandling` 枚举参数——越界处理策略由调用方（`dynamics/` / `boundaries/`）根据自身语义决定 | `Index = std::size_t`（无符号）与 `-1` 哨兵值类型冲突，`optional<Index>` 消除歧义且类型安全；拓扑查询与边界处理策略解耦，符合单一职责原则 |
| **ForceField 分配决策提升至 Builder** | `ForceField` 的分配不由 `IDynamics` 单独决定，而是由 `SimulationBuilder::build()` 检查所有注册组件（`IDynamics::needs_pre_collision_hook()` + IBM 边界处理器 + 显式体力场配置）后统一决策 | IBM、某些边界处理器同样需要力场写入能力；仅由碰撞算子决定会造成分配遗漏；Builder 作全局装配点自然是汇总检查的合适位置 |
| **MacroField 单缓冲并发契约** | `MacroField` 无双缓冲，Phase B 中多线程并发写入各自 `idx` 是安全的，但**严禁**在 Phase B 中跨节点读取 `MacroField`（如在边界条件或碰撞中读取邻居宏观量做梯度计算） | 并发写入无重叠地址是安全的，但任何跨节点 MacroField 读都会产生 Data Race；此契约需在 `MacroField` 文档注释和 Scheduler 中显式声明，确保需要邻居宏观量的组件仅注册在 Phase A 或 Phase C |
| **SGS + Force 装饰器顺序（含备选方案）** | 默认 Force 在外（先施力，用 τ），SGS 在内（后修饰 τ → τ_eff）；备选方案交换顺序使 Force 使用 τ_eff，两种方案通过模板参数顺序切换 | 两种顺序在已发表 LBM-LES 文献中均有出现——差异在于力视为「解析尺度」物理 vs.「全尺度」物理；默认选择基于 O(Δt²) 离散误差分析，但需在文档中明确备选方案的存在和物理含义差异 |
| **稳定性守卫与收敛检测解耦** | 稳定性检查嵌入碰撞 Collapse 阶段（寄存器内零额外访存），每 Block 计算后归约；收敛检测改为周期性 Observer 每 N 步执行 | 消除独立全领域扫描的内存流量惩罚（每步 ~50% extra）；收敛检测运行时需要存储参考速度场（~2.4 GB for 10⁸ nodes）或使用递推残差估计 |
| **Cache Blocking 遍历序** | `domain/cache_blocking.hpp`：将全领域划分为适配 L2/L3 cache 的子块，按 Morton (Z-order) 空间填充曲线排列遍历序 | 不做分块时 LBM Pull 方案的 z/y 方向邻居访问几乎总是 cache miss；Cache blocking 在现有 LBM 代码中观察到 30-50% 的带宽利用率提升；Morton 序作为默认实现，预留 Hilbert 扩展点 |
| **TimeStepManager 分离** | parity 翻转和 step 递增从 Scheduler 提取至独立 `TimeStepManager` | 时间状态管理不属于 Sweep 编排职责；分离后 Scheduler 更专注于执行顺序保证 |
| **SimulationBuilder 实现真 Builder** | 从 34 行空壳升级为完整的 Builder 模式：从配置+zones 自动构建 PdfField/MacroField/FlagField→IndexLists→碰撞算子→三阶段 Sweep→Scheduler | 消除用户手动装配 ~60 行样板代码；Builder 内部强制 Pull 正确顺序，用户不会犯顺序错误 |
| **VTK legacy → VTK XML 迁移** | 从 `STRUCTURED_POINTS`（2GB 上限，不支持并行）升级至 `.vti` / `.pvti`（无上限，支持 MPI 并行读写、压缩、元数据） | N³ > 500³ 时 VTK legacy 溢出；工业级模拟在 2000³ 量级，必须迁移 |
| **Checkpoint/Restart 机制** | `checkpoint.hpp`：HDF5 或 raw binary 格式序列化 PdfField(2 parity) + MacroField + FlagField + parity/step；支持自动轮转清理 | 数天运行 crash 后丢失全部进度不可接受；checkpoint 是 HPC 计算的基本可靠性契约 |
| **崩溃诊断 Crash Dump** | `crash_dump.hpp`：稳定性守卫触发后自动导出 PdfField + MacroField + FlagField + DivergenceReport | 比 gdb 调试 LBM 发散高效几个量级——直接在 ParaView 中看到发散区域和局部流动结构 |
| **异步导出** | 导出缓冲预分配 + 后台线程序列化，不阻塞时间步循环 | 大网格导出耗时（~秒级）可能超过单个时间步（~0.1 秒），同步 I/O 使计算等待磁盘 |
| **Config 物理校验** | `LBMConfig::validate()` 在模拟启动前检查 τ > 0.5、u_lbm < c_s、Re-网格一致性、STL 存在性等 | 在第一个时间步执行前捕获配置错误，避免「运行数小时后发散发现 τ=0.51」 |
| **IObserver::process(step, parity)** | Observer 接口接收 `parity` 参数，消除子类自行猜测 parity 的隐式契约 | `DragForce`（即将改名）当前用 `(step+1)%2` 猜测 parity——Scheduler 时序变更则静默失效；`process(step, parity) const` 同时编译器强制只读 |
| **CsvTimeSeriesObserver 基类** | 提取 interval + CSV 文件头 + 行格式化的公共逻辑至基类，子类仅实现 `compute(step, parity) -> vector<real_t>` | `PointProbe` 和 `DragForce` 共享 ~70% 样板代码；提取后新增 Observer 从 ~45 行缩减到 ~15 行 |
| **DragForce → MomentumExchangeForce + ForceCoefficients** | 底层计算总力向量，上层投影到流线坐标系输出 Cd/Cl/Cs；MEM 公式标注文献引用 | 当前 `DragForce` 命名误导（输出总力非阻力）；公式符号约定无引用；气动力系数（Cd/Cl）是 CFD 用户最需要的工程量 |
| **守恒量监控默认启用** | `MassFlowRate` + `KineticEnergy` 每 100 步自动运行，检测质量守恒和发散前兆 | LBM 计算最常见的两类失败模式；比 ParaView 事后检查高效几个量级 |
| **Observer 统一输出** | `ObserverOutputManager` 汇聚所有 Observer 的时间序列数据，支持 CSV/HDF5/嵌入 VTK FieldData 统一写出 | 消除当前各 Observer 各自 `ofstream` 散落 CSV 的碎片化问题 |
| **事件驱动触发** | Observer 可声明 `wants_event()` + 返回 `Status` (NORMAL/WARNING/CRITICAL)；Scheduler 根据状态决策（继续/checkpoint/stop） | 涡脱落开始、Cd 收敛、发散预警等物理事件无法用纯间隔触发覆盖 |
| **Lattice opp 编译期推导** | D2Q9/D3Q19/D3Q27 的 `opp` 数组从手工编码改为 `constexpr` 函数从 cx/cy/cz 自动生成，内含编译期完备性断言（每方向必须存在反方向，否则编译失败） | 消除 D3Q27 中 27 项手工对应关系的维护风险；编译期 `throw`（constexpr 上下文中触发编译错误）确保错误 lattice 定义无法通过编译 |
| **NodeFlag COUNT 哨兵 + std::array** | `IndexLists` 使用 `std::array<vector<Index>, COUNT>` 替代 `vector<vector<Index>>` + 动态 resize | `NodeFlag::COUNT` 作为编译期常量确定数组大小；连续枚举值保证无空洞；`static_cast<size_t>` + `assert` 替代裸 `uint8_t` cast 提升类型安全 |
| **预处理 4 阶段管道** | Phase 1 解析 → Phase 2 BVH 加速 → Phase 3 体素化 → Phase 4 Link 检测；输出注入 `core/geometry_data/` 数据契约 | O(N³×M) 的朴素体素化在工业 CAD 上不可接受，BVH 是预处理从「教学」到「工业」的临界优化；Phase 4 为 IBB 提供 q 值和法向 |
| **q 值稀疏存储** | `SurfaceData::q` 是 per-link 属性而非 per-node 全局场；仅 `SOLID_CURVED` 边界节点的 cut-link 方向需要 | 消除文档中 `q_table.hpp`（稠密全局数组）的错误设计概念；`unordered_map<Index, vector<SurfaceData>>` 的稀疏存储对边界层 O(N²) 而非全领域 O(N³) |
| **架构扁平化重构** | 移除 `continuous/` 和 `discrete/` 模块，将 `lbm/` 中全部子模块提升至 `OpenCAL/` 顶层；`OpenCAL.hpp` 作为统一伞头文件暴露所有 LBM 模块 | 原始三模块架构（continuous / discrete / lbm）中前两者为实验性代码，与工业 LBM 求解器无关；扁平化后消除 `lbm/` 这一冗余层级，`#include <OpenCAL/core/types.hpp>` 替代 `<OpenCAL/lbm/core/types.hpp>`，包含路径更简洁且语义直接表达"OpenCAL 即 LBM 框架" |
| **移除 `utils/`，整合至 `io/`** | 删除 `utils/io.hpp`（`loadSubstate2D` / `saveSubstate2D` 依赖已删除的 `discrete/` 模块，为死代码）；`utils/` 目录整体移除 | 遵循设计原则「不设 `utilities/` 杂物目录」——任何新增工具必须有明确的数学或物理归类。2D 文本矩阵 I/O 的合理替代是扩展 `io/exporter.hpp` 的数据描述符接口（已支持 `add_scalar` / `add_vector`），支持 CSV 格式作为 VTK/HDF5 之外的轻量选项；或为体素/网格数据的文本加载新增 `io/text_loader.hpp` |
| **PreprocessingPipeline 封装（职责边界明确）** | `PreprocessingPipeline` 仅输出数据契约（FlagField + SurfaceData + IndexLists + ZoneDescriptor[]），不创建 BoundaryProcessor 实例 | 消除当前 cylinder 例子中 ~60 行样板代码；`ZoneDescriptor` 使用 `boundary_kind` 字符串标签（非 `boundaries/` 对象）保持约束 B 的单向性；`SimulationBuilder` 消费 `ZoneDescriptor` 创建具体的 `IBoundaryProcessor` 实例并注册到 Scheduler |

---

## 四、框架数据流（程序启动到稳定运行）

*(注：此处以 Fused Collide-and-Stream 且采用 Pull 格式的时序为例)*

### 4.1 初始化阶段（冷路径）

```
[examples/xxx_solver.cpp]
       │  (最外层包裹 Try-Catch 沙盒：拦截异常 → io::CrashDump 导出 PdfField+MacroField+FlagField → 写入诊断日志)
       │
       ├─ io::Config  基于 ParamWeave 加载 config/case.yaml
       │       └─ Config::validate()  物理约束校验（τ>0.5, u<c_s, Re-网格一致性...）
       │
       ├─ core::UnitConversion 解析物理/格子参数
       │
       ├─ ── 阶段 1: 几何预处理（PreprocessingPipeline）← 冷路径，单向管道 ──
       │   ├─ Phase 1: STLParser / Indicators → 三角面 + AABB
       │   ├─ Phase 2: BVH 构建（三角面加速查询）
       │   ├─ Phase 3: Voxelizer → FlagField (NodeFlag 分类)
       │   ├─ Phase 4: LinkDetector → SurfaceData (q 值 + 法向，供 IBB 使用)
       │   └─ 输出: PreprocessingResult {
       │         FlagField, SurfaceData (sparse), IndexLists,
       │         ZoneDescriptor[] (zone名 + boundary_kind 标签 + 参数, 无 boundaries/ 对象)
       │       }
       │
       ├─ ── 阶段 2: 仿真装配（SimulationBuilder）← 冷路径 ──
       │   ├─ (若指定 --restart) io::CheckpointManager::restore()
       │   │       └─ 从 checkpoint 目录恢复 PdfField + MacroField + FlagField + step
       │   ├─ domain::BlockForest  分配块内存
       │   ├─ domain::PdfField, MacroField, (ForceField 若多相流/IBM) 分配
       │   ├─ domain::NeighborOffsets  构建邻居偏移数组（冷路径一次性计算，热路径纯查表）
       │   ├─ domain::CacheBlockMapper  构建 cache-blocked 遍历序
       │   ├─ communication::Decomposition  MPI 笛卡尔拓扑分解
       │   ├─ 根据 ZoneDescriptor[].boundary_kind 查表创建 IBoundaryProcessor 实例
       │   │       ← 此处首次引入 boundaries/ 模块依赖（约束 B 保持不变）
       │   ├─ 创建 IDynamics 实例（+ 可选 SGS 装饰器 + Force 装饰器）
       │   └─ 按 Pull 正确顺序注册三阶段 Sweep → 返回 SimulationAssembly
       │
       └─ SimulationAssembly.scheduler.run()  ← 进入热路径时间循环
```

### 4.2 时间推进阶段（热路径）

Scheduler 每个时间步按**三阶段调度模型**执行，对应 `IDynamics` 的三层接口：

```
pipeline::Scheduler::execute_step():
│
├─ domain::ForceField::clear() (若 active)  ← 每步开始时归零力场
│
├─ Phase A: PRE-COLLISION   ← 为需要邻居宏观量的物理模型准备数据
│   └─ for block in block_forest:
│           └─ backend::parallelFor(block.pre_hook_list,
│                   dynamics::pre_collision_hook)        ← Shan-Chen 交互力等, 写入 ForceField
│
├─ Phase B: COLLISION       ← 核心 Gather-then-Collapse（Pull 强制顺序）
│   │
│   ├─ 子阶段 B1: BOUNDARIES FIRST  ← Pull 硬约束，且必须在 Halo 通信前（避免进程边界竞争）
│   │   ├─ backend::parallelFor(block.curved_wall,
│   │   │       boundaries::wall::InterpolatedBounceBack)
│   │   ├─ backend::parallelFor(block.inlet_list,
│   │   │       boundaries::inlet_outlet::velocity_inlet::ZouHeVelocity)
│   │   └─ backend::parallelFor(block.outlet_list,
│   │           boundaries::inlet_outlet::outflow::ConvectiveOutflow)
│   │
│   ├─ communication::beginHaloExchange()                ← B1 之后发起非阻塞 Halo 通信
│   │
│   ├─ 子阶段 B2: 内部节点碰撞  ← 无 MPI 依赖，与通信重叠
│   │   └─ for block in block_forest:
│   │           └─ backend::parallelFor(block.inner_list,
│   │                   dynamics::collide_and_stream_batch)
│   │                   └─ 内嵌稳定性归约 (ρ<=0, isnan, |u|>=c_s 已在寄存器中)
│   │
│   ├─ communication::endHaloExchange()                  ← 等待 Halo 数据就绪
│   │
│   └─ 子阶段 B3: 外部节点碰撞  ← 依赖 Halo 数据
│       └─ for block in block_forest:
│               └─ backend::parallelFor(block.outer_list,
│                       dynamics::collide_and_stream_batch)
│                       └─ 内嵌稳定性归约 (同上)
│
├─ Phase C: POST-COLLISION  ← 碰撞后修正
│   └─ for block in block_forest:
│           └─ backend::parallelFor(block.post_hook_list,
│                   dynamics::post_collision_hook)        ← IBM 体力修正等
│
├─ 稳定性归约汇总 (每步)      ← 收集各 Block 的 err_mask，统一处理
│   └─ if (global_err_mask) → dump checkpoint + rollback / abort
│
├─ time_step_manager_.advance()                           ← parity 翻转 + step 递增
│
└─ 周期性 Observers (每 N 步)                             ← 收敛检测 + 探针 + 导出
    ├─ convergence_monitor->process(step, parity)
    ├─ observers::ForceCoefficients->process(step, parity)
    ├─ io::Exporter::write()  (VTK XML / HDF5，异步后台线程)
    └─ io::CheckpointManager::save()  (HDF5，每 checkpoint_interval 步)
```

**BGK 单相流的执行代价**：仅 Phase B 执行（pre/post hook 列表为空，`needs_pre_collision_hook()` 返回 false）。Phase B 包含 B1（边界填充）+ B2（内部碰撞，内嵌稳定性归约）+ B3（外部碰撞，单进程时为空）。与原始单阶段 Scheduler 相比——唯一额外开销是**边界 Sweep 强制执行在碰撞之前 + 寄存器内稳定性归约**，但前者本就是 Pull 方案的物理要求，后者因复用碰撞计算的寄存器值而无额外内存读取。

**内部节点与外部节点的寻址方式对性能的影响**：Phase B2（内部节点）使用 `NeighborOffsets::gather_offset[Q]` 纯偏移加法寻址（见 [2.2 节](#22-网格拓扑grid-topology)），每节点每方向仅 1 次整数加法 + 1 次数组查表，编译器可自由 SIMD 向量化。Phase B3（外部节点）和 Phase B1（边界节点）使用 `neighbor_index()` 坐标运算寻址（1D→3D 坐标转换 + 越界检查），开销高出 ~5-10×。对于典型 3D 块（N³ ≥ 100³），内部节点比例 α > 90%，外部/边界节点的寻址开销被充分摊薄。

**Shan-Chen 多相流的执行代价**：Phase A 额外执行一次邻居密度扫描以计算交互力（写入 `ForceField`）。Phase B 碰撞时力已就绪，无需在核心循环内做额外邻居查询。总开销 ≈ 一次额外遍历（远小于在碰撞循环内逐节点查邻居的开销）。注意：Phase A 在 B1 之前执行，不与 Halo 通信重叠——通信重叠的收益来自 B2（内部节点碰撞）与 B1 之后发起的 Halo 交换。

**MPI 并行的执行代价**：B1（边界 Sweep）处理完毕后发起非阻塞通信 → Phase B2 内部节点碰撞与通信重叠 → B3 之前 `endHaloExchange()` 等待完成。通信延迟被内部节点计算完全或部分掩盖，并行效率取决于 inner/outer 节点比例和网络延迟。框架在初始化时计算 inner 节点比例 α 并预估重叠效率，用户可根据预估调整块大小以优化强 scaling 性能。

---

## 五、开放设计问题与已知局限

以下问题已识别但尚无确定性的架构方案，或存在多个可行方案需权衡决策。列为开放问题以供后续设计迭代解决。

---

### Q1: 强 Scaling 下的 Halo 重叠效率退化

**问题**：6.2 节的重叠模型假设内部节点比例 α 足够大以使 B2 执行时间覆盖通信延迟。强 scaling 下 α 下降（每个进程的块变小，outer 节点比例增大），存在临界点 α_crit 使得 `(1-α)·T_comp < T_comm`，重叠失效。此时 B2 结束但通信未完成，处理器空闲等待。

**待决策**：
- 是否对极小块自动降级为同步通信（牺牲重叠换取消延迟）？
- 是否在强 scaling 场景下推荐非阻塞集合通信（`MPI_Iallreduce` / `MPI_Ineighbor_alltoall`）替代点对点？
- GPU 后端中 CUDA stream 管理的重叠语义是否应与 CPU 保持一致，还是由后端策略独立处理？

---

### Q2: 不可压缩 LBM 变体的架构位置

**问题**：当前 `dynamics/` 模块基于标准弱可压缩 LBM（`ρ = Σ f_i`, Ma < 0.1 时近似不可压缩）。工程 CFD 中 He-Luo 不可压缩模型（密度分裂为常数+扰动）或压力基 DDF 方法在某些场景下严格优于标准 BGK。目前设计未为不可压缩变体预留扩展点。

**讨论**：不可压缩 LBM 需要修改 (1) 宏观量计算的公式（`ρ` 的定义改变），(2) `f_i^eq` 的形式（引入压力项），(3) 边界条件（压力边界约束变为刚性不可压缩约束）。这影响 `macroscopic.hpp`、`equilibrium.hpp`、`boundaries/inlet_outlet/` 三个模块，而非单一的"替换点"。需要在 `dynamics/` 层级引入 `IncompressibleVariant` 策略类还是让每种碰撞算子各自提供不可压缩重载？

---

### Q3: 对称性保持的 Cache Blocking 遍历序

**问题**：2.4 节引入的 Morton/Hilbert 遍历序改变了节点访问顺序。但 LBM 的某些边界条件（如周期边界取模）和 MPI Halo 交换（按 x/y/z 面打包）依赖于自然的 x-major 顺序假设。遍历序重排后：
- MPI 打包/解包需要额外的 scatter/gather（或使用重排感知的打包函数）
- 周期边界的方向取模计算若依赖连续索引差，在 Morton 序下失效

**待调研**：是否应将 cache blocking 限定在**每个物理 Block 内部**（Block 边界处的 MPI 打包仍用自然序，Block 内部任意序）？这可能是自然的最小侵入方案。

---

### Q4: `CsvTimeSeriesObserver` 的 const 正确性与副作用

**问题**：8.1 节 `IObserver::process(step, parity) const` 标记为 `const`，但其 `CsvTimeSeriesObserver` 实现需写入 `std::ofstream`——修改了 stream 内部状态。技术方案（`mutable ofstream`）可行，但语义上"只读约束"的真正意图是"不修改模拟状态"而非"无任何副作用"。

**讨论**：是否应将 `const` 从 `IObserver::process` 签名中移除，改用文档约定或 `const MacroField&` 参数传递来实现只读保证？还是保留 `const` + `mutable` 作为最小侵入方案？

---

### Q5: 多 GPU 节点内的域分解策略

**问题**：当前 `communication/` 模块仅考虑 MPI 进程间通信。现代 HPC 节点（DGX 系列）通常有 8 GPU，节点内 GPU-GPU 通信带宽（NVLink ~600 GB/s）远高于节点间（InfiniBand ~25 GB/s）。当前设计未区分这两种通信层级。

**待决策**：
- 是否将 `communication/` 拆分为 `intra_node.hpp`（GPU-GPU via NCCL/GPUDirect）和 `inter_node.hpp`（MPI）两层？
- 单节点多 GPU 场景下是否使用 Unified Memory 消除显式 Halo 拷贝（付出 UVM 页错误开销）？
- Halo 打包/解包在 GPU 上应由专用 CUDA kernel 完成还是依赖 MPI 库的 CUDA-aware 支持？

---

### Q6: 动态 AMR 与约束 B 的权衡

**问题**：`block_forest.hpp` 预留了动态 AMR 钩子。但动态 AMR 需要在运行时重新执行部分几何预处理（新细网格的体素化、link 检测），这直接违反约束 B（管道单向性）。约束 B 对静态几何是合理的，但对运动几何/AMR 是过约束。

**待决策**：是在约束 B 中明确"运动几何/AMR 场景下允许受控的运行时重构建钩子"，还是将 AMR 支持推迟至框架 v2.0，v1.0 严格静态网格？文档 1 节约束 B 已提到"预留受控的运行时重构建钩子"但未展开设计。

---

### Q7: 边界条件与湍流模型的相互作用

**问题**：SGS 湍流模型（3.4 节）修改 τ → τ_eff。某些边界条件（如正则化边界 `regularized.hpp`）也使用 τ 进行非平衡态重构。如果 SGS 修改了边界节点所在区域的 τ，边界重建应使用 τ 还是 τ_eff？这影响边界层湍流的近壁面建模精度。

**讨论**：物理上壁面处 τ_eff → τ（近壁面湍流黏性 → 0），所以使用 τ 是合理的。但架构上需要确保 `IBoundaryProcessor` 能访问原始 τ 而非 τ_eff。当前 `NodeContext` 设计有 `relaxation_params` 可存储原始 τ，但需要明确边界处理器接口是否接收 `NodeContext`。

---

### Q8: 密度漂移 (Density Drift) 的框架级缓解

**问题**：4.2 节选型指南指出"density drift 是 LBM 开放边界的常见陷阱"，8.3 节 `mass_flow_rate.hpp` Observer 可检测质量不守恒。但**检测到问题后框架不提供自动修正机制**——用户需手动调整边界条件配置。

**讨论**：是否应提供可选的全局质量修正方案（如每 N 步按 inlet/outlet 质量流量差均匀调整全域 ρ）？这种修正虽然非物理（人工源项），但在工程计算中极大提升鲁棒性——代价是用户需显式 opt-in 以避免隐蔽的物理精度损失。

---
*（本文档持续演进，上述问题的决策应记录在设计文档中，决议后移至对应章节并从此列表中移除。）*
