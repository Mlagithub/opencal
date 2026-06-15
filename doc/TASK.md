# GPU 后端优化实施方案

> 状态: 计划中 — 2026-06-14
> 上层设计: [gpu_backend_optimization.md](gpu_backend_optimization.md) — 两阶段架构演进方案
> 基础架构: [gpu_backend_design.md](gpu_backend_design.md) — 多节点多 GPU 设计

---

## 当前基线

**示例:** [cavity_2d.yaml](../examples/configs/cavity_2d.yaml) — 100×100 D2Q9, Re=100, 20k steps

**每一步的 GPU 数据流（GPU 边界已启用）:**

```
GPU:  clear force fields (cudaMemsetAsync)   ← 同 collision stream
GPU:  Phase B1 — boundary conditions (bounce-back, moving wall)  ← GPU kernel
GPU:  collision kernel       (inner nodes only, 同一 stream 自动保序)
GPU:  D2H copy: PDF array   (~1.44 MB)   ← 每步
GPU:  D2H copy: macro        (~0.32 MB)   ← 每步, 而 observer 每 100 步才读一次
GPU:  stream synchronize     (阻塞 CPU)
GPU:  D2H copy: err_mask     (8 bytes)
```

**每步 PCIe 传输总量: ~1.76 MB（仅 D2H）。** H2D 已消除（边界在 GPU 上执行）。

**已知问题:**
- GPU 边界支持列表**硬编码**在 `simulation.cpp:1107`（`if (zd.boundary_kind == "BounceBack" || "MovingWall" || "Periodic")`），新增边界类型需修改此处
- GPU collision 仅覆盖 D2Q9/D3Q19/D3Q27，D2Q5/D3Q7 缺失；**Central Moment** 碰撞模型仅在 CPU 实现，GPU 缺失
- TRT/MRT/Cumulant 的松弛参数使用硬编码默认值，与 CPU 版本不一致（正确性问题）
- 碰撞模型和边界条件在 CPU 和 GPU 上各有一份独立实现（代码重复）
- GPU 路径用硬编码 if/else 字符串匹配 + switch 分发，新增组件需修改多处
- `gpu_shan_chen.cu` 的 Shan-Chen 预碰撞内核存在**跨 block 同步缺陷**：`__syncthreads()` 无法跨 block 保证 ψ 可见性，需拆分为双 kernel（ψ 计算 → 力计算）以确保正确性

---

## 两阶段演进路线

```
Phase 1              Phase 2
消除 CPU/GPU 重复    扩展性框架

__host__ __device__  Device-side
共享数学库           Component
                    Registry

~200 行              ~400 行
风险: 中            风险: 中
```

| Phase | 包含 | 累积效果 | 风险 |
|-------|------|---------|------|
| 1 | `__host__ __device__` 数学库 + 删除 `gpu_lattice.hpp` + 碰撞/边界算子共享 | 消除 ~400 行重复代码，新增模型成本减半 | 中 |
| 2 | Device Boundary Registry + GpuCompiler 类 + D2H 按需传输 | 新增边界一行宏注册，99% 步无 PCIe 传输 | 中 |

> **已废弃:**
> - **原 Phase 2 统一 Flag-Field Kernel** — 因与通用框架的扩展性冲突移除，详见 `gpu_backend_optimization.md` §4。
> - **原 Phase 4 / Phase 3 A-A 单缓冲** — 仅适用于无任何非局部相互作用的单相层流（与多相流、SGS、FSI、热对流均不兼容），适用范围过窄，于 2026-06-15 废弃。其多相流不兼容性及 EVEN/ODD 约束分析保留在 backlog 中。

---

## Phase 1 — `__host__ __device__` 共享数学库 🔴

### 目标

消除 CPU 和 GPU 之间碰撞算子、边界算子、Lattice 常量的重复实现。新增一个碰撞模型或边界条件只需写**一份** `__host__ __device__` 代码。

### 1.1 统一 Lattice 常量访问

**问题:** CPU 用 `Lattice::c[i][d]`，GPU 用 `gpu::lattice_c<L>(i, d)`。`gpu_lattice.hpp` 中有 200+ 行 `constexpr` wrapper 函数为每种 lattice 手动展开。

**方案:** Lattice 类的常量访问函数标记 `OPENCAL_HOST_DEVICE`，CPU/GPU 通用。

```cpp
// core/lattice/lattice_macros.hpp — 新增
#ifdef __CUDACC__
#define OPENCAL_HOST_DEVICE __host__ __device__
#else
#define OPENCAL_HOST_DEVICE
#endif

// core/lattice/D2Q9.hpp — 改造
struct D2Q9 {
    static constexpr int Q = 9;
    static constexpr int D = 2;
    static constexpr core::real_t cs_sq = 1.0 / 3.0;

    static OPENCAL_HOST_DEVICE constexpr int c(int i, int d) {
        constexpr int values[9][2] = {
            { 0, 0}, { 1, 0}, { 0, 1}, {-1, 0}, { 0,-1},
            { 1, 1}, {-1, 1}, {-1,-1}, { 1,-1}
        };
        return values[i][d];
    }
    static OPENCAL_HOST_DEVICE constexpr core::real_t w(int i) { /* ... */ }
    static OPENCAL_HOST_DEVICE constexpr int opp(int i) { /* ... */ }
};
```

**影响:** 删除 `include/OpenCAL/backend/gpu_lattice.hpp`（~200 行）。GPU kernel 直接用 `Lattice::c(i, d)` 替代 `gpu::lattice_c<L>(i, d)`。

### 1.1.1 前置：数学原语标注 `OPENCAL_HOST_DEVICE`

MRT、Cumulant、SGS 等碰撞模型的矩空间变换依赖 `Tensor2`、`MomentTransform` 等底层数学工具类。Phase 1 必须在这些类的方法上标注 `OPENCAL_HOST_DEVICE`，否则 GPU 侧无法调用。

**需要标注的文件（Phase 1 前置）:**

| 文件 | 说明 |
|------|------|
| `core/math/tensor2.hpp` | 二阶张量运算（outer_add、trace、deviatoric 等） |
| `dynamics/relaxation/moment_transform.hpp` | 矩空间变换矩阵（D2Q9 raw moments, central moments） |

> ⚠️ **评审发现 (review.md):** 此为 MRT/SGS GPU 移植的**关键前置依赖**。若遗漏，Phase 1 完成后 MRT/Cumulant 的 GPU 碰撞仍无法通过编译。

### 1.2 统一碰撞算子

**问题:** 5 个碰撞模型的 `relax()` 逻辑在 CPU (`dynamics/relaxation/`) 和 GPU (`gpu_collision.cu` 的 `Device*Relax`) 中各实现一遍。

**方案:** 提取纯数学部分为 `__host__ __device__` 函数对象，CPU 和 GPU 共用。

```cpp
// dynamics/relaxation/bgk_relax_op.hpp — 新增
template <typename Lattice>
struct BgkRelaxOp {
    core::real_t omega;

    OPENCAL_HOST_DEVICE void relax(
        const core::real_t f_in[Lattice::Q],
        core::real_t rho,
        const core::real_t u[Lattice::D],
        core::real_t f_out[Lattice::Q]) const
    {
        for (int i = 0; i < Lattice::Q; ++i) {
            core::real_t feq = equilibrium<Lattice>(i, rho, u);
            f_out[i] = f_in[i] - omega * (f_in[i] - feq);
        }
    }
};
```

CPU 和 GPU 两侧都委托给 `BgkRelaxOp<L>{omega}.relax(f_in, rho, u, f_out)`。

**需要改造的碰撞模型:**

| 模型 | 新文件 | 说明 |
|------|--------|------|
| BGK | `dynamics/relaxation/bgk_relax_op.hpp` | 标准 BGK |
| TRT | `dynamics/relaxation/trt_relax_op.hpp` | 两松弛时间 |
| MRT | `dynamics/relaxation/mrt_relax_op.hpp` | 矩空间（D2Q9 完整，D3 近似） |
| Cumulant | `dynamics/relaxation/cumulant_relax_op.hpp` | 累积量空间 |
| Regularized | `dynamics/relaxation/regularized_relax_op.hpp` | 非平衡应力重构 |
| Central Moment | **Phase 1 暂不覆盖** | CPU 已有实现（`central_moment.hpp`, ~12KB），GPU 缺失；高 Re 数稳定性优于 BGK，列为 Phase 3+ backlog |

### 1.3 统一边界算子

**问题:** BounceBack 和 MovingWall 的数学逻辑在 CPU 和 GPU 中各实现一遍。

**方案:** 提取单方向处理逻辑为 `__host__ __device__` 函数对象。

```cpp
// boundaries/wall/bounce_back_op.hpp — 新增
template <typename Lattice>
struct BounceBackOp {
    OPENCAL_HOST_DEVICE core::real_t apply(
        int /*i*/, core::real_t f_opp_neighbor) const
    {
        return f_opp_neighbor;  // 标准 half-way bounce-back
    }
};

// boundaries/wall/moving_wall_op.hpp — 新增
template <typename Lattice>
struct MovingWallOp {
    core::real_t wall_u[3];

    OPENCAL_HOST_DEVICE core::real_t apply(
        int i, core::real_t f_opp_neighbor, core::real_t rho_neighbor) const
    {
        core::real_t cu = 0;
        for (int d = 0; d < Lattice::D && d < 3; ++d)
            cu += static_cast<core::real_t>(Lattice::c(i, d)) * wall_u[d];
        return f_opp_neighbor
             + core::real_t(2.0) * Lattice::w(i) * rho_neighbor * cu / Lattice::cs_sq;
    }
};
```

### 1.4 碰撞参数动态读取

**问题:** TRT/MRT/Cumulant 的松弛参数使用硬编码默认值（`simulation.cpp` 中 3 处 `TODO`），GPU 结果与 CPU 不一致。

**方案:** 每个 dynamics 类添加 `device_params()` 方法返回 POD 结构体。

```cpp
// trt.hpp
DeviceTrtParams device_params() const {
    return {omega_plus_, omega_minus_};
}

// mrt.hpp
DeviceMrtParams device_params() const {
    DeviceMrtParams p{};
    for (int k = 0; k < Lattice::Q; ++k) p.s[k] = s_[k];
    return p;
}
```

在 `compile()` 的 `dispatch_by_lattice` lambda 中通过 `dynamic_cast` 读取：
```cpp
if (collision_type == "TRT") {
    auto* trt = dynamic_cast<TrtDynamics<L>*>(d.dynamics.get());
    if (trt) upload_device_params(trt->device_params());
}
```

### 1.5 文件变更清单

| 操作 | 文件 | 说明 |
|------|------|------|
| **新增** | `core/lattice/lattice_macros.hpp` | `OPENCAL_HOST_DEVICE` 宏 |
| **修改** | `core/math/tensor2.hpp` | 标注 `OPENCAL_HOST_DEVICE`（MRT/SGS 前置） |
| **修改** | `dynamics/relaxation/moment_transform.hpp` | 标注 `OPENCAL_HOST_DEVICE`（MRT/SGS 前置） |
| **修改** | `core/lattice/D2Q9.hpp` 等 5 个 lattice | 常量访问加 `OPENCAL_HOST_DEVICE` |
| **新增** | `dynamics/relaxation/bgk_relax_op.hpp` | 共享 BGK 算子 |
| **新增** | `dynamics/relaxation/trt_relax_op.hpp` | 共享 TRT 算子 |
| **新增** | `dynamics/relaxation/mrt_relax_op.hpp` | 共享 MRT 算子 |
| **新增** | `dynamics/relaxation/cumulant_relax_op.hpp` | 共享 Cumulant 算子 |
| **新增** | `dynamics/relaxation/regularized_relax_op.hpp` | 共享 Regularized 算子 |
| **新增** | `boundaries/wall/bounce_back_op.hpp` | 共享 BounceBack 算子 |
| **新增** | `boundaries/wall/moving_wall_op.hpp` | 共享 MovingWall 算子 |
| **修改** | `dynamics/relaxation/bgk.hpp` 等 5 个 | CPU 侧委托给 RelaxOp |
| **修改** | `src/backend/gpu_collision.cu` | GPU 侧用 RelaxOp 替代 Device*Relax |
| **修改** | `src/backend/gpu_collision.cuh` | 删除 Device*Relax 声明 |
| **修改** | `src/backend/gpu_boundary.cu` | GPU 侧用 BoundaryOp 替代内联实现 |
| **删除** | `include/OpenCAL/backend/gpu_lattice.hpp` | 不再需要 |
| **修改** | `src/pipeline/simulation.cpp` | `device_params()` 动态读取 |
| **修改** | `dynamics/relaxation/trt.hpp` | 添加 `device_params()` getter |
| **修改** | `dynamics/relaxation/mrt.hpp` | 添加 `device_params()` getter |
| **修改** | `dynamics/relaxation/cumulant.hpp` | 添加 `device_params()` getter |

### 验证标准

- cavity_2d (D2Q9, BGK): CPU 和 GPU 结果与 Phase 1 前一致
- TRT/MRT/Cumulant: GPU 结果与对应 CPU 模型一致（不再有参数偏差）
- 编译通过: D2Q5/D3Q7 CPU 路径不受 `OPENCAL_HOST_DEVICE` 宏影响
- `compute-sanitizer` 无非法内存访问

### 工作量

~200 行

---

## ~~Phase 2 — 统一 Flag-Field Kernel~~（已废弃 🚫）

> **废弃日期:** 2026-06-15
> **废弃原因:** 统一 kernel 将 collision 和 boundary 合并为单一 kernel，以 `if (flag == SOLID) return;` 实现隐式 bounce-back。该方案在 cavity 等 wall-bounded 单相流中可获得 ~50% 步时优化，但与 OpenCAL 的**通用、可扩展 LBM 框架**定位存在根本冲突：
>
> 1. **违反开闭原则**：新增边界类型需修改 kernel 内部 if/else 分发，而非独立写 kernel + 注册
> 2. **边界类型受限**：仅能处理 SOLID 和 MovingWall，入口/出口/热边界/多相流边界均无法合并
> 3. **调试困难**：所有节点类型逻辑混在一起，无法独立做 `compute-sanitizer` 检查
> 4. **Warp divergence**：边界占比 > 10% 时性能退化，需要额外的回退路径
>
> **代替方案:** 保留独立 kernel 架构，通过 Phase 2（原 Phase 3）的 Device Boundary Registry 实现扩展性——每个边界 = 独立 kernel + 一行 `OPENCAL_REGISTER_GPU_BOUNDARY` 宏，遵循开闭原则。
>
> 详见 `gpu_backend_optimization.md` §4。

---

## Phase 2 — Device 端组件注册 + 按需传输 🟡

### 目标

将 CPU 的 `ComponentFactory` 自注册模式扩展到 GPU，实现新增 GPU 边界**一行宏注册**。同时完成按需 D2H 传输，消除 99% 的 PCIe 传输。

### 3.1 Device Boundary Registry

```cpp
// backend/gpu_boundary_registry.hpp — 新增

/// GPU 边界 kernel 的统一启动签名（函数指针，零开销）
struct GpuBoundaryLaunchArgs {
    core::real_t*       d_pdfs;
    core::real_t*       d_macro;
    const uint8_t*      d_flags;
    const core::Index*  d_indices;
    core::Index         N_indices;
    core::Index         N_total;
    const void*         d_params;   // per-zone 参数
    int                 parity;
};

using GpuBoundaryLauncher = void (*)(const GpuBoundaryLaunchArgs&, cudaStream_t);

class GpuBoundaryRegistry {
public:
    static GpuBoundaryRegistry& instance();

    void regist(const char* name, LatticeTag lattice, GpuBoundaryLauncher launcher);
    const GpuBoundaryEntry* find(const char* name, LatticeTag lattice) const;
    std::vector<const GpuBoundaryEntry*> find_all(const char* name) const;

private:
    std::vector<GpuBoundaryEntry> entries_;
};

// 注册宏：新增 GPU 边界只需一行
#define OPENCAL_REGISTER_GPU_BOUNDARY(Name, LatticeTag, Launcher) \
    namespace { \
        static const auto _gpu_bd_##Name##_##LatticeTag = []{ \
            opencal::backend::GpuBoundaryRegistry::instance() \
                .regist(Name, opencal::core::LatticeTag::LatticeTag, Launcher); \
            return 0; \
        }(); \
    }
```

> **设计说明: `GpuBoundaryLaunchArgs` 的扩展性**
>
> 当前 `GpuBoundaryLaunchArgs` 仅提供 `const void* d_params`（单一 POD 结构体指针），适用于**按 zone 统一的边界参数**（如全场匀速 MovingWall）。
> 若未来需要**空间非均匀边界条件**（如入口速度分布廓线、壁面剪切力场、热通量场），需扩展为：
> ```cpp
> struct GpuBoundaryLaunchArgs {
>     // ... 现有字段 ...
>     const void*         d_params;         // per-zone POD（现有）
>     const core::real_t* d_spatial_field;  // ★ 新增: per-node 空间变化场
>     const core::Index*  d_field_stride;   // ★ 新增: 场步长
> };
> ```
> 本节设计**暂不实现**此扩展，仅在 `GpuBoundaryLaunchArgs` 中预留 `d_spatial_field` 指针（初始化为 `nullptr`），确保未来扩展不破坏 ABI。当前阶段无需完整实现——仅预留扩展点即可。
>
> > ⚠️ **评审发现 (review.md):** 工业级入口边界（大气边界层风廓线）、热壁面函数等均依赖空间变化边界参数。当前的单一 POD 机制无法满足此类需求，但本节阶段无需完整实现——仅预留扩展点即可。

### 3.2 使用示例：新增 VelocityInlet GPU 支持

```cpp
// boundaries/inlet_outlet/velocity_inlet/gpu_nee.hpp — 新增

// Step 1: kernel 模板
template <typename Lattice>
__global__ void launch_nee_inlet_kernel(
    core::real_t* d_pdfs, core::real_t* d_macro,
    const uint8_t* d_flags, const core::Index* d_indices,
    core::Index N, core::Index N_total, const void* d_params, int parity)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= N) return;

    core::Index idx = d_indices[t];
    // ... 用 NeeVelocityInletOp<Lattice>::apply() ...
}

// Step 2: launcher wrapper
template <typename Lattice>
void launch_nee_inlet(const GpuBoundaryLaunchArgs& args, cudaStream_t stream) {
    int threads = (Lattice::Q <= 9) ? 128 : 256;
    int blocks = (args.N_indices + threads - 1) / threads;
    launch_nee_inlet_kernel<Lattice><<<blocks, threads, 0, stream>>>(
        args.d_pdfs, args.d_macro, args.d_flags,
        args.d_indices, args.N_indices, args.N_total,
        args.d_params, args.parity);
}

// Step 3: 注册（三行！不需要修改任何现有文件）
OPENCAL_REGISTER_GPU_BOUNDARY("VelocityInlet", D2Q9,  launch_nee_inlet<core::lattice::D2Q9>);
OPENCAL_REGISTER_GPU_BOUNDARY("VelocityInlet", D3Q19, launch_nee_inlet<core::lattice::D3Q19>);
OPENCAL_REGISTER_GPU_BOUNDARY("VelocityInlet", D3Q27, launch_nee_inlet<core::lattice::D3Q27>);
```

### 3.3 GpuCompiler 类 —— 重构 compile()

将 `simulation.cpp` 中 ~400 行的 GPU 初始化提取为独立类：

```cpp
// backend/gpu_compiler.hpp — 新增
class GpuCompiler {
public:
    GpuCompiler(const SimulationSpec& spec,
                const domain::IndexLists& index_lists,
                int gpu_count);

    // 一次性上传
    void upload_flag_field(const domain::FlagField& flags);
    template <typename L> void upload_gather_offsets();

    // Per-distribution
    struct DistributionGpuResources {
        DeviceFieldStorage pdf, macro;
        std::optional<DeviceFieldStorage> force;
        void* d_collision_params;
        std::unique_ptr<uint64_t> d_err_mask;
        std::unique_ptr<core::Index> d_inner_indices;
        core::Index N_inner;
    };
    DistributionGpuResources compile_distribution(const Distribution& d,
                                                   const DistributionSpec& spec);

    // Per-boundary（通过 Registry 查找 launcher）
    struct BoundaryGpuResources {
        std::unique_ptr<core::Index> d_indices;
        core::Index N_indices;
        void* d_boundary_params;
        GpuBoundaryLauncher launcher;  // 从 Registry 获取
    };
    BoundaryGpuResources compile_boundary(const preprocessing::ZoneDescriptor& zd,
                                           LatticeTag lattice_tag);

    // 组装 sweep
    std::shared_ptr<GpuCollisionSweep> build_collision_sweep(
        const DistributionGpuResources& res,
        LatticeTag lattice_tag, const std::string& collision_type,
        cudaStream_t stream);

    std::shared_ptr<GpuBoundarySweep> build_boundary_sweep(
        const std::vector<BoundaryGpuResources>& boundaries,
        cudaStream_t stream);
};
```

compile() 中 GPU 段简化为 ~50 行：
```cpp
GpuCompiler compiler(spec_, idx_lists, gpu_count);
compiler.upload_flag_field(*sim.flag_field);

for (auto& d : sim.distributions) {
    auto res = compiler.compile_distribution(d, dist_specs[i]);
    auto sweep = compiler.build_collision_sweep(res, d.lattice_tag, spec.collision_type, stream);
    scheduler->add_inner_collision(sweep, "gpu_collision");
}

for (auto& zd : prep.zones) {
    if (auto* entry = GpuBoundaryRegistry::instance().find(zd.boundary_kind, lattice_tag)) {
        auto bres = compiler.compile_boundary(zd, lattice_tag);
        gpu_boundaries.push_back(std::move(bres));
    } else {
        // fallback to CPU path
    }
}
auto b_sweep = compiler.build_boundary_sweep(gpu_boundaries, stream);
scheduler->add_boundary_sweep(b_sweep, "gpu_boundary");
```

### 3.4 GpuDataFetchPolicy 按需传输

**问题:** 当前每步执行 D2H 传输 macro (~0.32 MB) 和 PDF (~1.44 MB)，但 observer 每 100 步才读一次，99% 的传输浪费。

**方案:** `GpuDataFetchPolicy` 已在 `gpu_sweep.hpp` 中**完整实现**（脏标记 + fetch 回调 + 按需拉取）。Phase 2 需要完成的是 **observer 侧适配**——让各 observer 声明其需要哪些 host 端数据，并在实际读取前触发按需 D2H。

```cpp
// gpu_sweep.hpp — GpuDataFetchPolicy（已有类，补充完善）
struct GpuDataFetchPolicy {
    bool macros_dirty = false;
    bool pdfs_dirty   = false;

    std::function<void()> fetch_macro;  // D2H callback（compile() 中设置）
    std::function<void()> fetch_pdf;

    void mark_all_dirty();              // kernel 执行后调用

    bool fetch_macro_if_needed() {      // observer 前调用
        if (macros_dirty && fetch_macro) {
            fetch_macro();
            macros_dirty = false;
            return true;
        }
        return false;
    }

    bool fetch_pdf_if_needed() {        // checkpoint 前调用
        if (pdfs_dirty && fetch_pdf) {
            fetch_pdf();
            pdfs_dirty = false;
            return true;
        }
        return false;
    }
};
```

**Observer 需求声明:** 在 `IObserver` 中添加可选查询（默认兼容旧行为）：

```cpp
class IObserver {
public:
    virtual bool needs_host_macro() const { return true; }
    virtual bool needs_host_pdf()   const { return false; }
};
```

| Observer | needs_host_macro | needs_host_pdf |
|----------|:---:|:---:|
| KineticEnergy / Enstrophy / MassFlowRate / FlowRate | ✅ | ❌ |
| PointProbe / LineProbe / CuttingPlane | ✅ | ❌ |
| TimeAveragedField | ✅ | ❌ |
| ConvergenceMonitor / StatisticsConvergenceMonitor | ✅ | ❌ |
| PerformanceObserver | ❌ | ❌ |
| CheckpointWriter | ✅ | ✅ |

### 3.5 GPU 边界覆盖规划

| 优先级 | 边界类型 | 说明 |
|--------|---------|------|
| **P0** | BounceBack | 独立 kernel + Registry 注册 |
| **P0** | MovingWall | 独立 kernel + Registry 注册 |
| **P1** | Periodic | 已有 kernel，需验证 |
| **P2** | VelocityInlet (NEE) | 最常用入口边界 |
| **P3** | Pressure (Anti-BB + Zou-He) | 最常用出口边界 |
| **P4** | ConvectiveOutflow | 湍流模拟必需 |
| **P5** | Thermal BC | 热对流模拟 |
| **Backlog** | CurvedWall, SpecularReflection, PartialBounceBack | 高级几何 |

### 验证标准

- 新增 `OPENCAL_REGISTER_GPU_BOUNDARY` 注册的边界在 cavity_2d 上运行，结果与 CPU 版本一致
- compile() GPU 段从 ~400 行缩减到 ~50 行
- cavity_2d (logInterval=200): 99.5% 步无 macro D2H
- 正常步: 仅 err_mask 8 字节 D2H，无其他 PCIe 传输
- 所有 observer 输出正确，checkpoint 正常恢复

### 工作量

~400 行

---

## 验证策略总览

| 测试用例 | Phase 1 | Phase 2 |
|---------|:---:|:---:|
| cavity_2d (D2Q9, 100²) | CPU/GPU 结果一致性 | D2H 按需 + Registry |
| cavity_3d (D3Q19, 50³) | D3Q19 所有碰撞模型 | 入口/出口边界 GPU |
| cylinder_3d_turb (D3Q27) | D3Q27 编译通过 | 多 zone 复合边界 |
| `compute-sanitizer` | 无非法内存访问 | 无 race condition |
| `nvprof --metrics achieved_occupancy` | — | ≥ 60% |
| CPU 基线对比 | 误差 < 1e-12（相同算法） | 误差 < 1e-6 |

---

## 风险与缓解

| 风险 | 等级 | Phase | 缓解 |
|------|------|-------|------|
| `__host__ __device__` constexpr 与 nvcc/C++23 host 的兼容性 | 🟡 中 | 1 | `#ifdef __CUDACC__` 条件宏；C++23 host 端忽略 `__host__ __device__` |
| `Tensor2` / `MomentTransform` 遗漏 `OPENCAL_HOST_DEVICE` 标注 | 🟡 中 | 1 | Phase 1 前置检查清单显式列出；编译期验证可调用性 |
| `GpuBoundaryRegistry` 静态初始化顺序 | 🟢 低 | 2 | Meyer's Singleton（函数内 static），C++11 保证线程安全 |
| GpuCompiler 重构引入回归 | 🟡 中 | 2 | 保留旧 compile() 代码路径作为回退；分步替换 |
| `GpuBoundaryLaunchArgs` 无法表达空间非均匀 BC | 🟢 低（远期）| 2+ | 预留 `d_spatial_field` 指针（`nullptr`）；未来扩展不破坏 ABI |
| Phase 1→2 变更原子性 | 🟡 中 | 1→2 | Phase 1 独立可测试；Phase 2 独立展开 |

---

## 远期 backlog（不在 Phase 1-2 范围内）

以下领域是 review.md 识别的**长期架构扩展方向**，对工业级通用 LBM 框架至关重要，但因当前成熟度不足（需 Phase 1-3 稳定 + 物理模型验证），**暂不分配 Phase 编号**，仅作为设计预留记录。

### BL1: 动态几何与 Flag-Field 动态更新（FSI/IBM 前置）

**动机:** 流固耦合（FSI）和浸入边界法（IBM）涉及**移动边界**。流体域的 `NodeFlag`（SOLID ↔ FLUID）随结构运动而动态变化，新暴露的流体节点需要 PDF 重构（re-fill）。

**当前限制:** Phase 1-2 的设计是**静态几何**视角：`d_flags`、`d_inner_idx` 等在 `compile()` 阶段一次性上传。若每个时间步从 Host 重构 IndexLists 并通过 PCIe 重传，将彻底破坏 Phase 2 的按需传输收益。

**设计预留:**
- 为 GPU 后端预留 `DeviceAssembly::update_geometry()` 接口，允许 GPU 端就地修改 `d_flags`
- 支持轻量级 H2D 仅传输**发生变化的节点索引集合**（delta update），而非全量重传
- 新暴露流体节点的 PDF 填充 kernel（平衡态或外推）

### BL2: 拉格朗日粒子容器（IBM 前置）

**动机:** IBM 模拟需要拉格朗日网格（结构质点）与欧拉网格（流体格点）之间的力扩散（Force Spreading）和速度插值（Velocity Interpolation），通过 Dirac δ 函数实现。

**设计预留:**
- `GpuParticleAssembly` 类：在 GPU 显存中管理质点位置/速度/力
- 通用 `spread_force_kernel` 和 `interpolate_velocity_kernel`，可在 PreCollision / PostCollision sweep 中调度
- 与 `DeviceAssembly` 共享 compute stream，避免额外同步

### BL3: 壁面建模 LES (WMLES) 的射线采样 API

**动机:** 工业湍流模拟（汽车气动、风力机）使用壁面建模 LES。壁面函数需沿壁面法向向流体内部延伸数个格点，读取速度场，求解边界层代数方程（如 Musker 公式），计算壁面剪切应力并反作用于格点。

**当前限制:** 统一 Flag-Field kernel 的 gather 模式只能访问**1 跳邻居**。壁面函数的射线采样需要**沿法向跨越多格点**的非邻居访问。

**设计预留:**
- **Boundary Sensor API:** 在 `GpuBoundaryLaunchArgs` 中预留 `d_wall_normal`（壁面法向场）和 `d_sensor_dist`（采样距离数组）指针
- 边界 kernel 可沿法向执行 `for (int k = 1; k <= N_sensor; ++k)` 的非邻居宏量读取

> **注意:** BL1-BL3 均为 Phase 2+ 的远期方向，触发条件：
> - Phase 1-2 已在单相流 + 静态几何场景稳定
> - 有明确的 FSI/IBM 或工业湍流用户需求
> - GPU 侧动态数据结构（如 `thrust::device_vector` 或自定义 allocator）已具备

---

## 附录: 新旧 P 项对照

| 旧 TASK.md P 项 | 新 Phase | 说明 |
|----------------|---------|------|
| P6 (warp safety) | ✅ 已完成 | `__activemask()` 已修复 |
| P0 (GPU 边界) | Phase 2 | 独立 kernel + Device Boundary Registry 注册 |
| P5 (force 清零) | Phase 2 | GpuCompiler 中集成 |
| P1 (macro D2H) | Phase 2 | GpuDataFetchPolicy 按需传输 |
| P2 (PDF D2H) | Phase 2 | GpuDataFetchPolicy 按需传输 |
| P7 (observer 声明) | Phase 2 | `needs_host_macro/pdf()` 接口 |
| P3 (占用率) | Phase 2 | GpuCompiler 中集成线程配置 |
| P4 (pinned memory) | Phase 2 | GpuCompiler 中集成 PinnedMemoryGuard |
| P8 (性能监控) | Phase 2 | GpuCollisionSweep 添加 CUDA event 计时 |
| P9 (参数读取) | Phase 1 | `device_params()` getter + `__host__ __device__` |
