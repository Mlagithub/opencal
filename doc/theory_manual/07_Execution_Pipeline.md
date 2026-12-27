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
> - [scheduler.cpp](../../src/pipeline/scheduler.cpp) — `execute_step()` 三阶段调度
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

### 7.3 单个时间步：三阶段调度

```mermaid
flowchart TD
    START["execute_step() 入口<br/>parity = time_step_.parity()"]

    START --> CLEAR["🧹 Step 0: 清空所有 ForceView<br/>for ff in force_fields_: fill(0.0)"]

    CLEAR --> PHASE_A["🔵 Phase A: PRE-COLLISION"]
    PHASE_A --> A_DETAIL["for sweep in pre_collision_sweeps_:<br/>sweep->execute(parity, step)"]
    A_DETAIL --> A_SC["┌─ Shan-Chen: ShanChenForceSweep (ISweep)<br/>│  execute(parity, step)<br/>│  ① 计算所有节点的 ψ(ρ) = eos.psi(rho)<br/>│  ② F = -G·ψ(x)·Σwᵢ·ψ(x+cᵢ)·cᵢ<br/>│  ③ F += gravity<br/>│  ④ force_field->set_force(idx, F)<br/>└─ Boussinesq: F = gβ(T-Tref)·ĝ → ForceView"]

    A_SC --> HALO_START["📡 beginHaloExchange(parity)<br/>非阻塞 MPI: 发送边界层 PDF"]
    HALO_START --> HALO_END["📡 endHaloExchange()<br/>等待 MPI 通信完成并将数据解包"]

    HALO_END --> PHASE_B1["🟢 Phase B1: BOUNDARIES<br/>⚠️ Pull 硬约束：必须在碰撞前"]
    PHASE_B1 --> B1_DETAIL["for sweep in boundary_sweeps_:<br/>sweep->execute(parity, step)"]
    B1_DETAIL --> B1_BC["┌─ BounceBack<L>::apply(parity)<br/>│  for wall_idx: for dir i:<br/>│    若邻居是 FLUID: fᵢ(wall) = f_opp[i](fluid)<br/>├─ ZouHeVelocityInlet<L>::apply(parity)<br/>│  给定 u_inlet, ρ: 重填未知方向 PDF<br/>└─ Periodic<L>::apply(parity)<br/>   f(边界) = f(对侧边界)"]

    B1_BC --> PHASE_B2["🟡 Phase B2: INNER COLLISION<br/>(>90% 节点，纯加法，零分支)"]
    PHASE_B2 --> B2_DETAIL["for sweep in inner_collision_sweeps_:<br/>DynamicsSweep::execute() → IStepScheme::execute(Update)"]
    B2_DETAIL --> B2_KERNEL["┌─ CpuOmp::execute(indices, lambda)<br/>│  #pragma omp parallel for<br/>│  for idx in inner_nodes:<br/>│    PullEngine::collide_and_stream_batch(indices, parity)<br/>│      └─ collision_op->relax(pdfs, indices, ctx)<br/>│         └─ gather_then_collapse<L>(<br/>│           pdfs, macro, idx, parity,<br/>│           offsets, relax_op, err_mask, F)<br/>│         ├─ GATHER: nei=idx+offset[i] → f_in[i]<br/>│         └─ COLLAPSE: rho,u → feq → f_out → write<br/>└─ 使用 NeighborOffsets 快速偏移访问"]

    B2_KERNEL --> PHASE_B3["🟠 Phase B3: OUTER COLLISION<br/>(<10% 节点，坐标运算 + bounds check)"]
    PHASE_B3 --> B3_DETAIL["for sweep in outer_collision_sweeps_:<br/>同 B2，但使用 outer_nodes span"]
    B3_DETAIL --> B3_KERNEL["gather_then_collapse<L>(安全路径)<br/>nei = neighbor_index(idx, opp[i])<br/>if nei: f_in[i] = f(nei)<br/>else:   f_in[i] = f(idx, opp[i])  ← BB 回退"]

    B3_KERNEL --> PHASE_C["🔴 Phase C: POST-COLLISION"]
    PHASE_C --> C_DETAIL["for sweep in post_collision_sweeps_:<br/>sweep->execute(parity, step)"]
    C_DETAIL --> C_EX["┌─ IBM 体力修正<br/>└─ 温度壁面: T_wall → geq 赋值"]

    C_EX --> STABILITY{"🛡️ 稳定性归约<br/>global_err_mask = Σ last_error_mask()"}
    STABILITY -->|"err_mask != 0"| CRASH["💥 CrashDump + rollback/abort<br/>返回 false"]
    STABILITY -->|"err_mask == 0"| ADVANCE["⏭️ time_step_.advance()<br/>parity 翻转 (0↔1) + step++"]

    ADVANCE --> OBS["📊 周期性 Observer<br/>for (obs, interval) in periodic_observers_:<br/>  if step % interval == 0:<br/>    obs->process(step, parity)"]
    OBS --> OBS_DETAIL["ConvergenceMonitor: |uⁿ-uⁿ⁻¹| < tol?<br/>StatisticsConvergenceMonitor: σ/Ē < tol?<br/>ForceCoefficients: Cd, Cl 输出<br/>Exporter: VTI 快照写入<br/>CheckpointManager: 断点保存"]

    OBS_DETAIL --> END["返回 true ✅"]

```

**性能关键**：Phase B2 (inner collision) 与 Halo 通信重叠是强扩展性的核心。B2 使用预计算的 `NeighborOffsets::gather_offset[i]`——单次整数加法 `nei = idx + offset[i]`，无坐标转换，无边界检查，编译器可将其向量化为 SIMD。

---

### 7.4 碰撞内核展开：Gather-then-Collapse

这是热路径的最内层——每个节点、每个时间步执行一次。以下流程图展开 `collision_op->relax()` → `gather_then_collapse()` 的完整数据路径：

```mermaid
flowchart LR
    subgraph Inputs["输入"]
        direction TB
        I1["parity<br/>(当前读取缓冲 0|1)"]
        I2["idx<br/>(节点 flat index)"]
        I3["F<br/>(每节点体力)"]
    end

    subgraph Gather["📥 Phase 1: GATHER"]
        direction TB
        G1["快速路径 (inner 节点):<br/>nei = idx + offsets.gather_offset[i]<br/>f_in[i] = pdfs.f(nei, i, parity)"]
        G2["安全路径 (outer 节点):<br/>nei = neighbor_index(idx, opp[i])<br/>if nei: f_in[i] = pdfs.f(nei, i, parity)<br/>else: f_in[i] = pdfs.f(idx, opp[i], parity)"]
    end

    subgraph Collapse["📤 Phase 2: COLLAPSE"]
        direction TB
        C1["rho = Σ_i f_in[i]"]
        C2["u = (Σ_i f_in[i]·c[i]) / rho"]
        C3["🛡️ err_mask |= (rho≤0) | isnan(rho) | (|u|²≥cs²)"]
        C4["macro.rho(idx) = rho<br/>macro.ux(idx) = u_x + F_x/(2ρ)"]
        C5["u_eq = u + τ·F/ρ  (Guo 力偏移)"]
        C6["f_out[i] = f_in[i] - ω·(f_in[i] - feq(rho, u_eq))"]
    end

    subgraph Write["💾 写出"]
        direction TB
        W1["next_parity = 1 - parity"]
        W2["pdfs.f(idx, i, next_parity) = f_out[i]<br/>(SoA 连续写，Cache 友好)"]
    end

    Inputs --> Gather
    Gather --> Collapse
    Collapse --> Write
```

**分支无关的稳定性守卫**（约束 D）：

```cpp
// 位掩码归约，禁止逐元素分支 — SIMD/GPU 友好
inline constexpr uint64_t ERR_NEGATIVE_DENSITY = 1ULL << 0;  // ρ ≤ 0
inline constexpr uint64_t ERR_NAN_DENSITY       = 1ULL << 1;  // isnan(ρ)
inline constexpr uint64_t ERR_MACH_EXCEEDED     = 1ULL << 2;  // |u|² ≥ cs²

err_mask |= ASSERT_LBM_STABLE_MASK(rho, u.norm_sq(), Lattice::cs_sq);
```

每个碰撞 Sweep 的 `err_mask` 在 `execute_step()` 末尾汇总——若任何节点触发违规，触发 CrashDump 并回滚/中止。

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
        OFFS["NeighborOffsets<D2Q9><br/>gather_offset[9]<br/>(预计算，纯查表)"]
        MAT["MaterialTable<br/>[{name:'water', density:1.0}, …]"]
    end

    subgraph HotRO["3️⃣ 热路径只读"]
        direction TB
        FLAG2["FlagField<br/>(查询邻居类型)"]
        IDXL2["IndexLists<br/>(遍历序)"]
        OFFS2["NeighborOffsets<br/>(inner 节点快速路径)"]
    end

    subgraph HotRW["4️⃣ 热路径读写（每时间步）"]
        direction LR
        subgraph Parity0["parity=0"]
            PDF0["PdfView<D2Q9><br/>SoA: 9×N 个 real_t"]
        end
        subgraph Parity1["parity=1"]
            PDF1["PdfView<D2Q9><br/>SoA: 9×N 个 real_t"]
        end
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
    IDXL -->|"build_inner_outer_lattice()"| OFFS
    YAML -->|"Materials section"| MAT

    SPEC -->|"LatticeFactory"| PDF0
    PDF0 <-->|"gather_then_collapse<br/>parity 翻转"| PDF1
    PDF0 -->|"compute_rho + compute_velocity"| MACRO
    MAT -->|"initialize_fields 密度赋值"| MACRO

    FLAG --> FLAG2
    IDXL --> IDXL2
    OFFS --> OFFS2

    IDXL2 -->|"遍历控制"| PDF0
    OFFS2 -->|"快速路径偏移"| PDF0
    FLAG2 -->|"邻居 FLUID 判定"| PDF0
    MAT -->|"温度壁面 / 局部粘度"| FORCE

    FORCE -->|"Guo 力偏移 (Phase B)"| PDF0
    MACRO -->|"Observer::process()"| CSV
    MACRO -->|"Exporter::write()"| VTI
    PDF0 -->|"CheckpointManager::save()"| CHKPT
    PDF1 -->|"CheckpointManager::save()"| CHKPT

    PDF0 -.->|"下一时间步"| PDF1
```

**内存布局要点**：

- `PdfView<L>` 的 SoA 布局意味着分量 `q` 的所有 `N` 个节点是连续存储的。当 GPU warp 处理相邻节点时，对同一分量 `f[q]` 的访问是**合并访问（coalesced access）**。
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

OpenCAL++ 实现了完全在 GPU 设备侧运行的热路径（无 PCIe 传输）。为此，框架引入了 `GpuCompiler` 模块和组件注册表，用于在初始化冷路径期间编译并上传设备资源。

> **核心文件**：
> - [gpu_compiler.hpp](../../include/OpenCAL/backend/gpu_compiler.hpp) — 设备编译装配器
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
* `GpuCompiler::build_collision_sweep` 根据配置中的碰撞模型名称（如 "BGK", "MRT"）从 `GpuCollisionRegistry` 中提取出对应的 GPU 启动句柄（`GpuCollisionLauncher`），避免在运行时进行类型擦除或多态开销。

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
