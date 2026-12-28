# 07. 执行管线与数据流 (Execution Pipeline & Data Flow)

本章将前述各章的理论组件——格子、碰撞、边界、多相流——串联为完整的运行时执行管线。我们从函数调用栈的视角出发，沿两条路径追踪数据流动：**初始化冷路径**和**时间步进热路径**。

---

## 理论基础：Pull 方案的调度约束

回顾 [03. Collision & Streaming](03_Collision_Streaming.md) 中讨论的 Pull 方案：每个节点在碰撞前**从邻居拉取** $f_i$。这意味着**边界必须在碰撞之前执行**——边界节点需要预先填充正确的 $f_i$，这样流体节点才能拉取到有效的边界数据。

三阶段调度强制执行这一约束：

$$ \text{Phase A (Pre-collision)} \rightarrow \text{Halo Exchange} \rightarrow \text{Phase B1 (Boundaries)} \rightarrow \text{Phase B2/B3 (Collision)} \rightarrow \text{Phase C (Post-collision)} $$

在每个时间步开始，进行 Phase A 预碰撞计算。随后在 Phase B1 边界计算之前，调用 `halo_begin` 和 `halo_end` 触发非阻塞 MPI 通信并进行同步，以确保边界节点及内部节点能正确拉取来自邻近 rank 的最新分布函数。通信完成后，依次执行 Phase B1 (Boundaries)、Phase B2 (Inner collision) 与 Phase B3 (Outer collision)。


---

## 💻 代码映射 (Code Mapping)

> **核心文件**：
> - [simulation.cpp](../../src/pipeline/simulation.cpp) — `init()` / `step()` / `run_to()` / `run()`
> - [driver.cpp](../../src/pipeline/driver.cpp) / [sweep_scheduler.cpp](../../include/OpenCAL/pipeline/sweep_scheduler.hpp) — `execute_step()` 阶段调度与 sweep 分桶
> - [sweeps.hpp](../../include/OpenCAL/pipeline/sweeps.hpp) — 5 种 Sweep 适配器
> - [relaxation_kernel.hpp](../../include/OpenCAL/dynamics/relaxation/relaxation_kernel.hpp) — Gather-then-Collapse 内核

---

### 7.1 全景：冷路径与热路径

```mermaid
flowchart TB
    subgraph ColdPath["❄️ 冷路径（初始化，仅一次）"]
        direction TB
        A1["main()"] --> A2["CliArgs 解析"]
        A2 --> A3["ParamWeave::load()<br/>YAML + Schema 校验"]
        A3 --> A4["Simulation::init()<br/>🎯 解析 + 编译入口"]
        A4 --> A5["create_model()<br/>detect_lattice → configure"]
        A5 --> A6["compute_grid()<br/>L0 检测 + 分辨率驱动"]
        A6 --> A7["derive_physics()<br/>Re → τ = 3ν+0.5"]
        A7 --> A8["Simulation::compile()"]
        A8 --> A9["PreprocessingPipeline<br/>STL → FlagField → IndexLists"]
        A9 --> A10["按 DistributionSpec 分配存储<br/>LatticeFactory 创建 PdfView/Dynamics"]
        A10 --> A11["apply_interactions<br/>声明耦合 → Sweep 注册"]
        A11 --> A12["core::Registry<br/>创建 Boundaries + Observers"]
        A12 --> A13["✅ UntypedSimulationAssembly"]
    end

    subgraph HotPath["🔥 热路径（每个时间步）"]
        direction TB
        B1["Simulation::run()"] --> B2["for step in 0..MaxSteps:"]
        B2 --> B3["scheduler->execute_step()"]
        B3 --> B4{收敛 / 发散?}
        B4 -->|"发散 ❌"| B5["CrashDump + 退出"]
        B4 -->|"收敛 ✅"| B6["结束循环"]
        B4 -->|"继续"| B7["周期性 Observer + VTI 快照"]
        B7 --> B2
    end

    A13 --> B1
```

**关键要点**：`Simulation` 无 `<Lattice>` 模板参数——格子类型完全由 YAML 配置决定。`compile()` 是唯一执行 `std::any_cast` 的地方（每个分布 < 5 次），热路径完全绕过类型擦除。

---

### 7.2 初始化管线：`init` → `compile`

```mermaid
sequenceDiagram
    actor User
    participant Main as main.cpp
    participant Sim as Simulation
    participant MR as core::Registry
    participant Model as IPhysicsModel
    participant PP as PreprocessingPipeline
    participant LF as LatticeFactory
    participant SF as StateFactory
    participant CF as core::Registry
    participant IR as apply_interactions
    participant SBB as ModelBoundaryBuilder

    User->>Main: ./opencal --config examples/flow/cavity_2d_re100.yaml
    Main->>Main: CliArgs 解析
    Main->>Main: ParamWeave::load(yaml) + schema 校验

    Main->>Sim: init(view, "cavity", "output/")
    
    Sim->>MR: create_model("IsothermalFlow", config)
    MR->>MR: detect_lattice(config) → D2Q9
    MR->>Model: new IsothermalFlowModel<D2Q9>
    Model->>Model: configure(full_config)
    MR-->>Sim: unique_ptr<IPhysicsModel>

    Sim->>Sim: compute_grid(zones, resolution, L0)
    Note over Sim: detect_L0_from_zones()<br/>Dx = L0/resolution<br/>N = round(extent/Dx)+1

    Sim->>Model: derive_physics(grid)
    Model-->>Sim: PhysicsSpec{tau, omega, body_force}

    Sim->>Sim: compile()
    
    Sim->>PP: execute()
    PP->>PP: Voxelizer → FlagField
    PP->>PP: LinkDetector → SurfaceData
    PP-->>Sim: PreprocessingResult{flag_field, index_lists, zones}

    loop 对每个 DistributionSpec
        Sim->>LF: create_pdf_view(tag, storage, Nx, Ny, Nz, …)
        LF->>LF: dispatch_by_lattice(tag) → make_any<PdfView<L>>
        LF-->>Sim: std::any pdf_view_any
        Sim->>Sim: 分配 MacroView / ForceView / ScalarView
    end

    Sim->>SF: StateFactory::create(definition())
    SF-->>Sim: BlockMap（分配权在 pipeline）
    Sim->>Model: initialize_fields(blocks, spec, zones)
    Note over Model: 只写初值/绑定通道<br/>循环: f=feq(ρ₀, u₀)

    loop 对每个流体分布
        Sim->>LF: create_fluid_scheme(tag, "BGK", pdf_any, macro, ω)
        LF->>LF: pdf_collision_registry().create("BGK", macro, ω) → PdfCollisionOperator
        LF-->>Sim: PullEngine<L>（持有类型擦除的碰撞算子）
        Sim->>Sim: sweep_host->add_sweep(SweepPhase::InnerCollision, sweep)
    end

    Sim->>IR: apply(assembly, model->coupling_specs())
    Note over IR: Pseudopotential → 绑定 ForceView + 注册 ShanChenForceSweep<br/>Boussinesq → 注册浮力 Sweep
    Sim->>SBB: add_all(model->scalar_boundaries())
    Note over SBB: MaterialTemperatureWall / PhaseFieldWetting 由类型化 spec 构建

    loop 对每个 Zone
        Sim->>CF: create(boundary_kind, pdfs, macro, flag, indices, …)
        CF-->>Sim: BounceBack<L> / ZouHeVelocityInlet<L>
        Sim->>Sim: sweep_host->add_sweep(SweepPhase::Boundary, sweep)
    end

    Sim->>CF: create("KineticEnergy", config) → Observer
    Sim->>Sim: scheduler->add_periodic_observer(obs, interval)

    Sim-->>Main: UntypedSimulationAssembly
```

**关于 `LatticeFactory`**：集中化的类型工厂，封装了 `dispatch_by_lattice` 样板代码，`create_pdf_view()` 负责按 lattice 创建 `std::any` 包装的 `PdfView<L>`。流体/标量方案的创建位于 `dynamics/registered_models.hpp`：`create_fluid_scheme()` / `create_scalar_scheme()` 从碰撞注册表取出算子并装入 `PullEngine<L>`。

---

### 7.3 单个时间步：阶段调度

`Driver::execute_step()` 按 `IStepScheme::schedule()` 声明的顺序逐个调用 `scheme.execute(stage, …)`；PDF 的 `PdfScheme` 默认顺序是：

`Reconstruct → BeginHalo → InnerCollision → EndHalo → ApplyBoundary → OuterCollision → EvaluateMoments → Swap`

```mermaid
flowchart TD
    START["execute_step() 入口"] --> RECON["Reconstruct：清空 ForceView + 预碰撞 sweep（Shan-Chen / Boussinesq）"]
    RECON --> BH["BeginHalo：打包发送层并投递非阻塞 MPI"]
    BH --> INNER["InnerCollision：内点边原地流式 + 深内点碰撞<br/>（与传输重叠）"]
    INNER --> EH["EndHalo：等待通信完成并解包到 ghost 层"]
    EH --> BC["ApplyBoundary：反弹 / 入口 / 出口 / 周期"]
    BC --> OUTER["OuterCollision：其余边流式 + 外点碰撞"]
    OUTER --> MOM["EvaluateMoments：后碰撞 sweep（IBM 体力、温度壁面）"]
    MOM --> SWAP{"Swap：稳定性判定<br/>通过才提交"}
    SWAP -->|"err_mask != 0"| CRASH["CrashDump + 回滚，返回未提交"]
    SWAP -->|"err_mask == 0"| ADV["time_step_.advance()：parity 翻转 + step++"]
    ADV --> OBS["周期性 Observer（收敛 / 力 / 快照 / 断点）"]
```

- `BeginHalo` 与 `EndHalo` 之间只执行不读 halo 的计算：单缓冲布局把流式拆成两段，两端都在内点表里的边先在 `InnerCollision` 交换槽位，随后“深内点”（所有邻居都在内点表里的节点）完成碰撞；边界阶段读取的外点旧状态因此保持不变。
- 稳定性判定是集合决策：本地错误掩码先累计，每步（或按 `StabilityCheckInterval` 在检查步）做一次 `Allreduce(BOR)`，所有 rank 用同一结论决定是否提交。

---

### 7.4 单缓冲流式与碰撞

PDF 每个节点只分配 `Q` 个槽位：逻辑方向 `q` 在偶 parity 位于槽 `q`、奇 parity 位于槽 `opp[q]`。流式阶段（`stream_pdf_in_place`）对每一对相反方向 `(q, r)` 交换 `y` 的槽 `s(q, parity)` 与 `x = y + c_q` 的槽 `s(r, parity)`；每个物理槽只属于一条边，任务互不相交，可按内点边分块、其余边按行并行。越界或物理面包络的邻居不交换，槽位保留反向分布，等价于半程反弹。

碰撞阶段（`PdfCollisionOperator::relax` → `gather_then_collapse`）直接读取本节点在 `1 - parity` 映射下的 `Q` 个槽（流式结果已写回），做宏量计算、稳定性掩码与松弛后原位写回同一槽位；不再按邻居偏移拉取，`NeighborOffsets` 仅保留为兼容签名。

**分支无关的稳定性守卫**（约束 D）：

```cpp
// 位掩码归约，禁止逐元素分支 — SIMD/GPU 友好
inline constexpr uint64_t ERR_NEGATIVE_DENSITY = 1ULL << 0;  // ρ ≤ 0
inline constexpr uint64_t ERR_NAN_DENSITY       = 1ULL << 1;  // isnan(ρ)
inline constexpr uint64_t ERR_MACH_EXCEEDED     = 1ULL << 2;  // |u|² ≥ cs²

err_mask |= ASSERT_LBM_STABLE_MASK(rho, u.norm_sq(), Lattice::cs_sq);
```

每个碰撞 Sweep 的 `err_mask` 在 `Swap` 阶段汇总——若任何节点触发违规，触发 CrashDump 并回滚/中止。

---

### 7.5 数据生命周期：从 YAML 到 PDF 分量

```mermaid
graph LR
    subgraph Config["1️⃣ 配置层"]
        YAML["examples/flow/cavity_2d_re100.yaml<br/>Physics.Model: IsothermalFlow<br/>Physics.Re: 100<br/>Domain.Resolution: 128"]
    end

    subgraph Cold["2️⃣ 冷路径产物（常驻内存）"]
        direction TB
        SPEC["DistributionSpec<br/>{name:'fluid', lattice:D2Q9,<br/> has_macro:true, collision:'BGK'}"]
        FLAG["FlagField<br/>uint8_t[N]<br/>FLUID | SOLID_BB | INLET | …"]
        IDXL["IndexLists<br/>inner_nodes: [0..M]<br/>outer_nodes: [M+1..N-1]"]
        MAT["MaterialTable<br/>[{name:'water', density:1.0}, …]"]
    end

    subgraph HotRO["3️⃣ 热路径只读"]
        direction TB
        FLAG2["FlagField<br/>(查询邻居类型)"]
        IDXL2["IndexLists<br/>(遍历序)"]
    end

    subgraph HotRW["4️⃣ 热路径读写（每时间步）"]
        direction LR
        PDF0["PdfView<D2Q9><br/>单缓冲 SoA: 9×N 个 real_t<br/>parity 决定方向↔槽位映射"]
        MACRO["MacroView<br/>SoA: 4×N 个 real_t<br/>ρ, ux, uy, uz"]
        FORCE["ForceView<br/>SoA: 3×N 个 real_t<br/>Fx, Fy, Fz"]
    end

    subgraph Sink["5️⃣ 输出"]
        CSV["observers/*.csv<br/>动能、曳力、Cd/Cl"]
        VTI["field_*.vti<br/>ParaView 可视化"]
        CHKPT["checkpoint_*.bin<br/>断点续跑"]
    end

    YAML --> SPEC
    YAML -->|"PreprocessingPipeline"| FLAG
    FLAG --> IDXL
    YAML -->|"Materials section"| MAT

    SPEC -->|"LatticeFactory"| PDF0
    PDF0 -->|"stream_pdf_in_place + gather_then_collapse（原位）"| PDF0
    PDF0 -->|"compute_rho + compute_velocity"| MACRO
    MAT -->|"initialize_fields 密度赋值"| MACRO

    FLAG --> FLAG2
    IDXL --> IDXL2

    IDXL2 -->|"遍历控制"| PDF0
    FLAG2 -->|"邻居 FLUID 判定"| PDF0
    MAT -->|"温度壁面 / 局部粘度"| FORCE

    FORCE -->|"Guo 力偏移（碰撞阶段）"| PDF0
    MACRO -->|"Observer::process()"| CSV
    MACRO -->|"Exporter::write()"| VTI
    PDF0 -->|"CheckpointManager::save()"| CHKPT
```

**内存布局要点**：

- `PdfView<L>` 的 SoA 布局意味着分量 `q` 的所有 `N` 个节点是连续存储的。当 GPU warp 处理相邻节点时，对同一分量 `f[q]` 的访问是**合并访问（coalesced access）**。单缓冲布局下只分配 `Q×N` 个槽位（`slot_for(q, parity)` 给出物理槽），内存是双缓冲的一半。
- `MacroView`、`ForceView`、`ScalarView` 不依赖格子模板参数——直接存储，无需 `std::any` 类型擦除。
- `PdfView<L>` 是**唯一**需要通过 `std::any` + `LatticeTag` 守卫进行类型擦除的场类型，且擦除仅在冷路径（`initialize_fields`、`apply_interactions`）中发生。

---

### 7.6 类型擦除边界

```mermaid
graph TB
    subgraph ColdOnly["❄️ 冷路径（< 5 次/分布）— std::any"]
        ANY["std::any pdf_view_any"]
        GUARD["d.pdf_view&lt;L&gt;()<br/>any_cast + LatticeTag ASSERT"]
        FACTORY["LatticeFactory::create_pdf_view()<br/>dispatch_by_lattice → make_any"]
    end

    subgraph HotOnly["🔥 热路径（每步·每节点·百万次）— 编译期内联"]
        BGW["PullEngine<D2Q9>"]
        PDFREF["PdfView&lt;D2Q9&gt;&amp;<br/>（直接引用，零 any_cast）"]
        KERNEL["gather_then_collapse&lt;D2Q9&gt;()<br/>Q=9, c[i][d], w[i] 全部 constexpr"]
    end

    ANY -.->|"冷路径一次性恢复"| GUARD
    GUARD -->|"返回"| PDFREF
    FACTORY -->|"创建"| ANY
    PDFREF --> BGW
    BGW --> KERNEL

    style ColdOnly fill:#e3f2fd,stroke:#1565c0
    style HotOnly fill:#fff3e0,stroke:#e65100
```

**这保证了热路径零开销**——碰撞核 `PullEngine<L>::collide_and_stream_batch()` 持有编译期具体类型 `PdfView<L>&`，所有格子常量（`Q`、`c[i][d]`、`w[i]`、`cs_sq`）均为 `constexpr`，编译器可完全内联并向量化。

---

### 7.7 调度器与 Sweep 类型汇总

| Sweep 类型 | 模板参数 | 调度阶段 | 内部调用 | 占比 |
|-----------|---------|---------|---------|------|
| `ShanChenForceSweep` / `BoussinesqForce` 等 | lattice / EOS | Phase A | 直接写入 `ForceView` | 若有多相流/热对流 |
| `BoundarySweep` | 无 | Phase B1 | `IBoundaryCondition::apply(ApplyBoundary, nodes, ctx)` | 所有边界节点 |
| `DynamicsSweep` | `CpuSerial` / `CpuOmp` | Phase B2 (inner) | `IStepScheme::execute(Update)` → operator batch | >90% 节点 |
| `DynamicsSweep` | `CpuSerial` / `CpuOmp` | Phase B3 (outer) | `IStepScheme::execute(Update)` → operator batch | <10% 节点 |
| 温度壁面 / 润湿 / MPI 填充 | 无 | Phase C | 直接写 PDF / macro | 若启用对应模型 |

每种 Sweep 支持两种构造形式：
- **直接 span**：`(scheme, span<const Index>)` — 用于 inner/outer 分离
- **安全所有权**：`(scheme, shared_ptr<IndexLists>, NodeFlag)` — `execute()` 时实时从 IndexLists 获取 span

---

### 7.8 GPU 异构执行与 GpuCompiler

OpenCAL++ 实现了完全在 GPU 设备侧运行的热路径（无 PCIe 传输）。设备存储的分配与上传在冷路径的 `compile_gpu_setup`（`src/pipeline/pdf/pdf_builder.cpp`）中完成。

> **核心文件**：
> - [gpu_assembly.hpp](../../include/OpenCAL/backend/gpu_assembly.hpp) — 每块的设备侧存储
> - [gpu_sweep.hpp](../../include/OpenCAL/backend/gpu_sweep.hpp) — GPU 碰撞 Sweep 封装
> - [gpu_collision_registry.hpp](../../include/OpenCAL/backend/gpu_collision_registry.hpp) — GPU 碰撞核函数注册表

#### A. 编译与设备分配
在 `Simulation::compile()` 中，若启用了 CUDA 后端：
1. **统一上传**：`upload_flag_field` 上传格点标记；每个块把自己的 `BlockTransform`（原点、halo、局部/全局尺寸与周期掩码）作为内核值参数传入，邻居偏移按该块尺寸在核内推导，不依赖进程级共享偏移表。
2. **分布编译**：对每个分布，`compile_distribution` 分配 GPU 二进制缓冲（`d_pdf`、`d_macro` 等 SoA 数据场）以及错误监控掩码 `d_err_mask`。
3. **边界编译**：`compile_boundary` 将边界网格索引上传，并生成对应的 `GpuBoundarySweep`。

#### B. 碰撞核函数动态分发
由于采用了组合子设计，GPU 端需要根据编译期的 `CollisionOp` 嵌套类型生成对应的 CUDA 核函数，并通过 Registry 机制动态路由：
* 在 `gpu_collision_register.cu` 中使用宏进行单态核函数实例化并注册。
* `launch_gpu_collision` 按碰撞模型名称（如 "BGK", "MRT"）与格子类型从 `GpuCollisionRegistry` 取出启动句柄（`GpuCollisionLauncher`）；查不到实现时直接报错，不再静默回退到 BGK。

---

### 7.9 MPI 多节点并行管线

对于多节点 CPU 并行，OpenCAL++ 通过 `BlockForest` 和 `compi` 通信库实现了强扩展性的并行计算管线。

#### A. 阶段前置的 Halo 交换与单缓冲重叠
```
[Phase A: 预碰撞] -> [BeginHalo] -> [InnerCollision: 内点边流式 + 深内点碰撞] -> [EndHalo]
                  -> [ApplyBoundary] -> [OuterCollision: 剩余边流式 + 迟碰撞] -> [PostCollision]
```
1. **通信启动与等待**：在 Phase A 之后调用 `halo_begin`，发起非阻塞 MPI 异步发送/接收传输当前 parity 的分布函数值；`halo_end` 等待通信并解包到幽灵层。
2. **内点重叠**：PDF 单缓冲布局把流式拆为两段。仅涉及两个内点的边在 `InnerCollision` 阶段先原地交换槽位，随后所有邻居均为内点的“深内点”节点完成碰撞；这段计算与 `BeginHalo` 后尚未完成的传输重叠，且不触碰边界阶段要读取的外点旧状态。边界阶段之后再做剩余边（涉及外点/幽灵/非流体）的流式与其余流体节点碰撞，结果与一次性全量流式逐位一致。

#### B. 并行 I/O 与全局观测器归约
* **并行快照**：采用 MPI-IO 直接向单个共享 VTI/VTR 文件写入，绕过了繁琐的单节点串行合并步骤。
* **全局归约**：`KineticEnergy` 和 `Enstrophy` 等观测器在每个时间步计算局部 block 的累加值，并在 CPU 侧执行 `MPI_Allreduce` 归约，以极低的网络开销维护物理诊断的同步输出。
* **一致性重启**：保存点（Checkpoint）和重启逻辑自动考虑了 rank 分割与幽灵层状态，支持在不同 MPI rank 数量间进行恢复。




---

### 7.10 单缓冲 AA-Pattern、遍历顺序配置与断点迁移

- **单缓冲槽位**：PDF 每个节点只分配 `Q` 个槽位。逻辑方向 `q` 在偶 parity 位于槽位 `q`，奇 parity 位于槽位 `opp[q]`；对向方向共享槽位对并在奇偶切换时交换。碰撞核读取本节点目标 parity 槽位后原位写回，内存从 `2*Q*N` 降为 `Q*N`。
- **两阶段流式**：`Execution.InnerOuterTraversalOrder` 不改变节点集合，只影响内点/外点列表生成顺序：
  - `RowMajor`（默认）：保持行主序遍历，适合方向主序 SoA 的流式访问。
  - `MortonTile`：按 `CacheBlockMapper` 的 Z-order tile 遍历生成列表，集合与逐位结果不变；在方向主序布局下实测较慢，仅在下游访问模式受益时显式开启。
- **断点格式迁移**：单缓冲 PDF 使旧双缓冲 checkpoint 不再兼容。装配级快照版本升至 5，`PdfCheckpointCodec` 仅接受版本 3（单缓冲活跃 parity 的 `Q` 个分量）。读取旧版本（装配级 v1–v4、PDF 编解码 v2）会明确抛出包含版本号与迁移提示的错误，重启路径不会静默回退到第 0 步；需要从旧版本重新导出或从头重算。
