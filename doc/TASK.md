# GPU 后端优化实施方案

> 状态: 计划中 — 2026-06-14
> 上层设计: [gpu_backend_optimization.md](gpu_backend_optimization.md) — 四阶段架构演进方案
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

## 四阶段演进路线

```
Phase 1              Phase 2               Phase 3              Phase 4
消除 CPU/GPU 重复    统一 Flag-Field Kernel  扩展性框架            性能极致

__host__ __device__  Unified               Device-side          A-A pattern
共享数学库           Flag-Field            Component            (单缓冲)
                    Kernel                 Registry

~200 行              ~300 行                ~400 行              ~500 行
风险: 中            风险: 中               风险: 中             风险: 高
```

| Phase | 包含 | 累积效果 | 风险 |
|-------|------|---------|------|
| 1 | `__host__ __device__` 数学库 + 删除 `gpu_lattice.hpp` + 碰撞/边界算子共享 | 消除 ~400 行重复代码，新增模型成本减半 | 中 |
| 2 | 隐式 BounceBack + 统一 kernel + 线程数自适应 | 消除 BounceBack kernel + H2D，步时 **-50%** | 中 |
| 3 | Device Boundary Registry + GpuCompiler 类 + D2H 按需传输 | 新增边界一行宏注册，99% 步无 PCIe 传输 | 中 |
| 4 | A-A 单缓冲 (Esoteric Pull) + Code Generation | 显存 -50%，内核零运行时 dispatch | 高 |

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

## Phase 2 — 统一 Flag-Field Kernel 🟡

### 目标

利用 pull scheme 的**隐式 bounce-back** 属性消除 BounceBack kernel，将 MovingWall 内联到 collision kernel，实现单 kernel 覆盖所有节点。

### 2.1 隐式 Bounce-Back 原理

在 pull scheme 下，如果 wall 节点的 PDF **永远不被写入**（collision kernel 跳过 SOLID/BOUNCE_BACK 节点），fluid 节点 gather 时读到的就是 parity buffer 中的当前值——这**自动等价于 half-way bounce-back**，零代码、零开销。

**关键约束:** wall 节点在 `init_fields()` 时需有正确的 PDF 初始值（当前通过 `EquilibriumInitializer` 等设置，pull scheme 下自动成立）。

> 参考: Lehmann (2022), "Esoteric Pull and Esoteric Push". HemeLB 也将 Interior 和 Wall kernel 合并为统一 kernel。

### 2.2 统一 Kernel 实现

```cpp
template <typename Lattice, typename CollisionOp>
__global__ void launch_unified_kernel(
    core::real_t*       d_pdfs,
    core::real_t*       d_macro,
    const core::real_t* d_force,
    const uint8_t*      d_flags,           // ★ per-node 类型标记
    const void*         d_collision_params,
    const void*         d_boundary_params, // per-zone 参数（如 wall velocity）
    const uint8_t*      d_zone_ids,        // node → zone 映射 (0=fluid)
    uint64_t*           d_global_err_mask,
    core::Index         N,
    int                 parity)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    constexpr int Q = Lattice::Q;
    constexpr int D = Lattice::D;
    uint8_t flag = d_flags[idx];
    int next_parity = 1 - parity;

    // ═══ GATHER（所有节点统一执行） ═══
    core::real_t f_in[Q];
    #pragma unroll
    for (int i = 0; i < Q; ++i) {
        core::Index nei = idx + d_gather_offset<Lattice>(i);
        f_in[i] = d_pdfs[parity * Q * N + i * N + nei];
    }

    // ═══ 宏观量 + 稳定性守卫 ═══
    core::real_t rho = 0;
    core::real_t u[D] = {};
    #pragma unroll
    for (int i = 0; i < Q; ++i) {
        rho += f_in[i];
        for (int d = 0; d < D; ++d)
            u[d] += f_in[i] * Lattice::c(i, d);
    }
    for (int d = 0; d < D; ++d) u[d] /= rho;

    reduce_stability_err(rho, u, d_global_err_mask);  // warp shuffle OR

    // ═══ 根据 flag 分发 ═══
    if (flag == FLUID) {
        // ── 标准碰撞 ──
        core::real_t f_out[Q];
        CollisionOp::relax(f_in, rho, u, d_collision_params, f_out);
        apply_guo_force_shift(u, d_force, d_collision_params, idx, N, D);
        #pragma unroll
        for (int i = 0; i < Q; ++i)
            d_pdfs[next_parity * Q * N + i * N + idx] = f_out[i];
        write_macro(d_macro, idx, N, rho, u, D);

    } else if (flag == SOLID || flag == BOUNCE_BACK) {
        // ── 隐式 Bounce-Back：什么都不做 ──
        // PDF 保持当前值。Fluid 邻居 gather 时读取到 f_opp[i](上次碰撞写入的值)
        // → 自动等价于 half-way bounce-back。
        return;

    } else if (flag == MOVING_WALL) {
        // ── Moving Wall：需要动量修正 ──
        uint8_t zone = d_zone_ids[idx];
        const auto* bw = &reinterpret_cast<const DeviceMovingWallParams*>(
            d_boundary_params)[zone - 1];

        core::real_t f_out[Q];
        #pragma unroll
        for (int i = 0; i < Q; ++i) {
            core::Index nei = idx + d_gather_offset<Lattice>(i);
            if (d_flags[nei] == FLUID) {
                core::real_t f_bounce = f_in[Lattice::opp(i)];  // 已在 gather 中读取
                core::real_t rho_nei = d_macro[nei];
                f_out[i] = MovingWallOp<Lattice>{bw->velocity}
                    .apply(i, f_bounce, rho_nei);
            } else {
                f_out[i] = f_in[i];
            }
        }
        #pragma unroll
        for (int i = 0; i < Q; ++i)
            d_pdfs[next_parity * Q * N + i * N + idx] = f_out[i];
    }
    // INLET, OUTLET 等 — 此 kernel 不处理，走 CPU 回退
}
```

### 2.3 优势

| 维度 | 当前（分离 kernel） | Phase 2（统一 kernel） |
|------|-------------------|----------------------|
| BounceBack | 独立 kernel，~55 行 | **零代码**（隐式） |
| MovingWall | 独立 kernel，~58 行 | 内联，~20 行 |
| 每步 kernel launch | 1(collision) + N(boundary zones) | **1** |
| 全局内存读取 | 碰撞 1 轮 + boundary 1 轮 | **1 轮** |
| PDF H2D 传输 | 每步 ~1.44 MB | **消除** |
| Warp divergence | 无（分离遍历） | 有（<5% wall 占比时忽略不计） |

### 2.4 线程数自适应

利用 Phase 1 中 Lattice 常量可直接在 host 端使用的优势：

```cpp
// gpu_collision.cu — launch 函数中
template <typename Lattice>
struct GpuThreadConfig {
    static constexpr int threads = (Lattice::Q <= 9) ? 128 : 256;
    static constexpr int min_blocks_per_sm = (Lattice::Q <= 9) ? 4 : 2;
};

// 使用时
int threads = GpuThreadConfig<Lattice>::threads;
```

### 2.5 适用条件与回退

```cpp
// compile() 中自动选择
double boundary_fraction = static_cast<double>(N_boundary) / N_total;

if (boundary_fraction < 0.10) {
    // 统一 kernel（默认）
    launch_unified_kernel<<<...>>>(...);
} else {
    // Disaggregated：高 boundary 占比时分离 fluid/boundary kernel
    launch_fluid_kernel<<<...>>>(...);
    launch_boundary_kernel<<<...>>>(...);
}
```

> 参考: Meneghin & Mahmoud (2025) 的 disaggregated design 在 boundary > 10% 时获得 2× speedup。

### 2.6 隐式 Bounce-Back 正确性守卫 🔴

**问题:** 隐式 bounce-back 要求 SOLID 节点在 `init_fields()` 阶段拥有正确的 PDF 初始值（平衡态）。如果 SOLID 节点的显存未被初始化或残留脏数据，流体节点 gather 时将读取到非法值，导致流场污染且难以排查。

**方案:** 在 `init_fields()` 完成后、首步碰撞前，对 SOLID 节点执行一次显式平衡态初始化 kernel：

```cpp
// 新增: gpu_boundary_init.cu — Phase 2 前置
template <typename Lattice>
__global__ void launch_init_solid_pdfs_kernel(
    core::real_t* d_pdfs, const core::real_t* d_macro,
    const uint8_t* d_flags, core::Index N)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    if (d_flags[idx] == static_cast<uint8_t>(core::NodeFlag::FLUID)) return;

    constexpr int Q = Lattice::Q;
    core::real_t rho = d_macro[idx];  // 默认为 1.0（由 init_fields 设置）
    core::real_t u[3] = {0, 0, 0};
    for (int i = 0; i < Q; ++i) {
        core::real_t feq = equilibrium<Lattice>(i, rho, u);
        d_pdfs[i * N + idx] = feq;  // 也可写 entry 的 parity = 0
    }
}
```

在 debug 构建中附加 `compute-sanitizer` 断言的编译期守卫：

```cpp
#ifdef OPENCAL_DEBUG
    // 逐节点验证 SOLID PDF == equilibrium(rho, u=0)
    launch_validate_solid_pdfs<<<...>>>(...);
#endif
```

> ⚠️ **评审发现 (review.md):** 这是 Phase 2 的**必要前置**。若脏显存数据被流体邻居 gather，错误传播难以溯源。Phase 2 验收标准应包含 SOLID 节点 PDF 合法性校验。

### 2.7 实施前置

Phase 2 必须在 Phase 1 完成后实施——依赖 `OPENCAL_HOST_DEVICE` 标注的 Lattice 常量和共享边界算子。

### 验证标准

- cavity_2d: 隐式 BounceBack 结果 vs 显式 CPU bounce-back 逐节点一致，误差 < 1e-6
- cavity_2d MovingWall: 统一 kernel 结果 vs 分离 CPU boundary 一致
- `compute-sanitizer --tool racecheck` 无 race condition
- `nvprof --metrics achieved_occupancy` ≥ 60%
- 步时 vs Phase 1 减少 ≥ 40%（消除 H2D + 合并 kernel launch）

### 工作量

~300 行

---

## Phase 3 — Device 端组件注册 + 按需传输 🟡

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
> 本节设计**暂不实现**此扩展，仅在 `GpuBoundaryLaunchArgs` 中预留 `d_spatial_field` 指针（初始化为 `nullptr`），确保未来扩展不破坏 ABI。
>
> > ⚠️ **评审发现 (review.md):** 工业级入口边界（大气边界层风廓线）、热壁面函数等均依赖空间变化边界参数。当前的单一 POD 机制无法满足此类需求，但 Phase 3 阶段无需完整实现——仅预留扩展点即可。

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

**方案:** `GpuDataFetchPolicy` 已在 `gpu_sweep.hpp` 中**完整实现**（脏标记 + fetch 回调 + 按需拉取）。Phase 3 需要完成的是 **observer 侧适配**——让各 observer 声明其需要哪些 host 端数据，并在实际读取前触发按需 D2H。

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
| **P0** | BounceBack | Phase 2 隐式实现（零代码） |
| **P0** | MovingWall | Phase 2 内联实现 |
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

## Phase 4 — A-A 单缓冲模式（远期）🔵

### 目标

当 GPU 显存成为瓶颈时，实现 Esoteric Pull/Push 单缓冲，PDF 存储减半。

### 对比

| 维度 | A-B 双缓冲（当前） | A-A 单缓冲（Esoteric Pull） |
|------|-------------------|---------------------------|
| PDF 存储 | 2 × Q × N × sizeof(real_t) | **1 × Q × N × sizeof(real_t)** |
| 内存节省 | 0% | **~50%** |
| 隐式 bounce-back | 需显式处理（Phase 2 后自动） | **完全自动** |
| Kernel 变体 | 1 套 | 2 套（EVEN / ODD） |
| Moving wall | 内联（Phase 2 后） | 独立 kernel × 2 |

### 重要约束：A-A 单缓冲模式与多相流的不兼容性 🔴

A-A 单缓冲的本质是在原位覆写 PDF，邻居节点被 gather 读取时看到的是"部分已碰撞、部分未碰撞"的中间态。对于**仅依赖碰撞前 f_in 的单相流**，Esoteric Pull 通过 EVEN/ODD 两步交替保证了 reads-before-writes 顺序成立，因此正确。

但对于**需要在碰撞前计算非局部相互作用力的多相流**（如 Shan-Chen 伪势模型、Free Energy 模型），力计算需要读取邻居节点的密度/势能场 ψ(ρ)，而这些量是从**同步时刻的 PDF** 中推导出的：

```
Phase A: 遍历邻居 ψ → 计算相互作用力 F → 写入 ForceView
Phase B: 载入力场，执行碰撞
```

如果在 Phase B 中原位覆写 PDF，则 Phase A 读取到的邻居 ψ 可能来自已被覆写的 PDF——计算出的力是**时间错乱的**。

**因此，Phase 4 的 A-A 模式必须受以下编译期约束：**

```cpp
// compile() 中自动决策
if (physics_spec.has_multiphase() || physics_spec.has_nonlocal_force()) {
    // 强制 A-B 双缓冲（或 A-A + 辅助势能场暂存）
    use_aa_mode = false;
    OPENCAL_INFO("A-A single buffer disabled: multiphase/nonlocal-force simulation");
}
```

> ⚠️ **评审发现 (review.md):** 此为 A-A 单缓冲模式的**物理局限性**，而非实现缺陷。多相流场景下强制 A-B 双缓冲已被 waLBerla 和 HemeLB 的多相流实现验证为正确做法。

| 物理模型 | 是否兼容 A-A 单缓冲 | 原因 |
|---------|:---:|------|
| 单相流（BGK/TRT/MRT/…） | ✅ | reads-before-writes 成立 |
| 湍流 LES（Smagorinsky, WALE）| ✅ | 非平衡应力可从局部 f_in 估计，无需邻居场 |
| Shan-Chen 多相流 | ❌ | 力计算依赖邻居 ψ，约束见上文 |
| Free Energy 多相流 | ❌ | 化学势梯度计算需要同步邻居密度场 |
| 多组分流 | ❌ | 组分间相互作用力依赖同步邻居密度场 |

### 触发条件

1. 用户报告显存不足（大尺度 3D 模拟 > 10^8 节点）
2. 3D 模拟成为主要用例
3. Phase 2 稳定运行 3-6 个月

> 参考: Lehmann (2022), "Esoteric Pull and Esoteric Push: Two Simple In-Place Streaming Schemes for the Lattice Boltzmann Method on GPUs," Computation 10(6):92. Listing A5 提供了详细伪代码。

### 工作量

~500 行

---

## 验证策略总览

| 测试用例 | Phase 1 | Phase 2 | Phase 3 | Phase 4 |
|---------|:---:|:---:|:---:|:---:|
| cavity_2d (D2Q9, 100²) | CPU/GPU 结果一致性 | 隐式 BB + Unified kernel | D2H 按需 + Registry | A-A vs A-B 结果一致 |
| cavity_3d (D3Q19, 50³) | D3Q19 所有碰撞模型 | 占用率 + 线程自适应 | 入口/出口边界 GPU | — |
| cylinder_3d_turb (D3Q27) | D3Q27 编译通过 | 寄存器压力测试 | 多 zone 复合边界 | 显存节省验证 |
| `compute-sanitizer` | 无非法内存访问 | 无 race condition | 无 race condition | 无 race condition |
| `nvprof --metrics achieved_occupancy` | — | ≥ 60% | ≥ 60% | ≥ 60% |
| CPU 基线对比 | 误差 < 1e-12（相同算法） | 误差 < 1e-6 | 误差 < 1e-6 | 误差 < 1e-6 |

---

## 风险与缓解

| 风险 | 等级 | Phase | 缓解 |
|------|------|-------|------|
| `__host__ __device__` constexpr 与 nvcc/C++23 host 的兼容性 | 🟡 中 | 1 | `#ifdef __CUDACC__` 条件宏；C++23 host 端忽略 `__host__ __device__` |
| `Tensor2` / `MomentTransform` 遗漏 `OPENCAL_HOST_DEVICE` 标注 | 🟡 中 | 1 | Phase 1 前置检查清单显式列出；编译期 `static_assert` 在 GPU kernel 中验证可调用性 |
| 统一 kernel 的 warp divergence（高 boundary 占比） | 🟡 中 | 2 | 自动检测 boundary 占比 > 10% → 回退 disaggregated kernel |
| 隐式 bounce-back 的 PDF 初始化 | 🔴 高 | 2 | §2.6 显式初始化 kernel + debug 构建校验；单格点逐方向测试 |
| SOLID 节点脏显存污染流体域 | 🔴 高 | 2 | `compute-sanitizer --tool racecheck` + `initcheck`；debug 构建逐节点平衡态校验 |
| `GpuBoundaryRegistry` 静态初始化顺序 | 🟢 低 | 3 | Meyer's Singleton（函数内 static），C++11 保证线程安全 |
| GpuCompiler 重构引入回归 | 🟡 中 | 3 | 保留旧 compile() 代码路径作为回退；分步替换 |
| `GpuBoundaryLaunchArgs` 无法表达空间非均匀 BC | 🟢 低（远期）| 3+ | §3.1 设计说明中预留 `d_spatial_field` 指针（`nullptr`）；未来扩展不破坏 ABI |
| Phase 1→2 变更原子性 | 🟡 中 | 1→2 | Phase 1 独立可测试；Phase 2 在 Phase 1 稳定后实施 |
| A-A 单缓冲与多相流/非局部力不兼容 | 🔴 高 | 4 | Phase 4 编译期自动检测物理模型；多相流强制 A-B 双缓冲（详见 Phase 4 约束） |
| ESoteric Pull EVEN/ODD 两套逻辑的正确性 | 🟡 中 | 4 | 从 Phase 2 统一 kernel 派生；与 A-B 结果逐步对比验证 |

---

## 远期 backlog（不在 Phase 1-4 范围内）

以下领域是 review.md 识别的**长期架构扩展方向**，对工业级通用 LBM 框架至关重要，但因当前成熟度不足（需 Phase 1-3 稳定 + 物理模型验证），**暂不分配 Phase 编号**，仅作为设计预留记录。

### BL1: 动态几何与 Flag-Field 动态更新（FSI/IBM 前置）

**动机:** 流固耦合（FSI）和浸入边界法（IBM）涉及**移动边界**。流体域的 `NodeFlag`（SOLID ↔ FLUID）随结构运动而动态变化，新暴露的流体节点需要 PDF 重构（re-fill）。

**当前限制:** Phase 1-4 的设计是**静态几何**视角：`d_flags`、`d_inner_idx` 等在 `compile()` 阶段一次性上传。若每个时间步从 Host 重构 IndexLists 并通过 PCIe 重传，将彻底破坏 Phase 3 的按需传输收益。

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

> **注意:** BL1-BL3 均为 Phase 3+ 的远期方向，触发条件：
> - Phase 1-3 已在单相流 + 静态几何场景稳定
> - 有明确的 FSI/IBM 或工业湍流用户需求
> - GPU 侧动态数据结构（如 `thrust::device_vector` 或自定义 allocator）已具备

---

## 附录: 新旧 P 项对照

| 旧 TASK.md P 项 | 新 Phase | 说明 |
|----------------|---------|------|
| P6 (warp safety) | ✅ 已完成 | `__activemask()` 已修复 |
| P0 (GPU 边界) | Phase 2 | 统一 kernel 替代分离 boundary kernel |
| P5 (force 清零) | Phase 2 | 统一 kernel 中 force 清零合并 |
| P1 (macro D2H) | Phase 3 | GpuDataFetchPolicy 按需传输 |
| P2 (PDF D2H) | Phase 3 | GpuDataFetchPolicy 按需传输 |
| P7 (observer 声明) | Phase 3 | `needs_host_macro/pdf()` 接口 |
| P3 (占用率) | Phase 2 | 统一 kernel 自带线程数自适应 |
| P4 (pinned memory) | Phase 3 | GpuCompiler 中集成 PinnedMemoryGuard |
| P8 (性能监控) | Phase 3 | GpuCollisionSweep 添加 CUDA event 计时 |
| P9 (参数读取) | Phase 1 | `device_params()` getter + `__host__ __device__` |
