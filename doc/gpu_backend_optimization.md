# GPU Backend 架构优化方案

> 状态: 设计文档 — 2026-06-14
> 前置阅读: [gpu_backend_design.md](gpu_backend_design.md)、[TASK.md](TASK.md)
> 原则: 面向通用 LBM 框架的架构可扩展性、灵活性、性能优化

---

## 1. 当前架构诊断

当前 GPU backend（`gpu_collision.cu` + `gpu_boundary.cu` + `simulation.cpp` compile() GPU 段）是为 **cavity_2d 单一场景**快速验证而写的，存在以下框架级问题：

### 1.1 碰撞模型的双重实现

每个碰撞模型被实现了**两遍**——CPU `relax()` 和 GPU `Device*Relax`：

| 碰撞模型 | CPU 实现 | GPU 实现 |
|---------|---------|---------|
| BGK | `BgkDynamics<L>::relax()` | `DeviceBgkRelax<L>::operator()` |
| TRT | `TrtDynamics<L>::relax()` | `DeviceTrtRelax<L>::operator()` |
| MRT | `MrtDynamics<L>::relax()` | `DeviceMrtRelax<L>::operator()` |
| Cumulant | `CumulantDynamics<L>::relax()` | `DeviceCumulantRelax<L>::operator()` |
| Regularized | `RegularizedDynamics<L>::relax()` | `DeviceRegularizedRelax<L>::operator()` |

数学逻辑完全相同，区别仅在于 CPU 用 `Lattice::c[i][d]`，GPU 用 `gpu::lattice_c<L>(i, d)` wrapper。**新增一个碰撞模型 = 写两遍。**

### 1.2 边界条件的双重实现

| 边界类型 | CPU 实现 | GPU 实现 |
|---------|---------|---------|
| BounceBack | `BounceBack<L>::apply()` | `launch_bounce_back_kernel<L>` |
| MovingWall | `MovingWall<L>::apply()` | `launch_moving_wall_kernel<L>` |
| Periodic | `Periodic<L>::apply()` | `launch_periodic_kernel<L>` |

CPU 有 **15+ 种边界条件**（`include/OpenCAL/boundaries/`），GPU 只有 3 种。每新增一种 GPU 边界 = **写两遍**。

> 参考: 成熟框架（lbmpy、waLBerla）通过 `__host__ __device__` 标记或 code generation 避免此重复。

### 1.3 字符串 + switch 双重分发

`launch_gpu_collision()` 和 `launch_gpu_boundary()` 使用 **硬编码的 if/else 字符串匹配** + **switch(lattice_tag)**：

```
O(N_boundary_types × N_lattices) 代码膨胀
= 3 boundary types × 3 lattices = 9 个分支（boundary）
+ 5 collision types × 3 lattices = 15 个分支（collision）
─────────────────────────────────────────────────
= 24 个手动维护的 dispatch 分支
```

新增一个 lattice → 修改**所有** dispatch 函数。

> 参考: CPU 端使用 `ComponentFactory<IBoundaryProcessor>` 实现动态注册，新增边界类型只需 `OPENCAL_REGISTER` 宏，无需修改工厂代码。

### 1.4 compile() 中 GPU 状态管理混乱

`simulation.cpp:637-1064` 的 GPU 段（~400 行）存在：

- **平行数组**：`gpu_boundary_sweeps` / `gpu_boundary_dispatches` / `gpu_collision_sweeps` / `gpu_states` 通过 index 隐式关联
- **lambda capture 生命周期**：设备指针在多个 lambda 间共享，依赖 `shared_ptr` 管理
- **无统一抽象**：没有 "GPU compilation context" 类，所有状态散落在 compile() 局部变量中
- **单 GPU 假设**：boundary dispatch 硬编码使用 `gpu_states[0]`（GPU 0 only）

### 1.5 未利用 Pull Scheme 的隐式 Bounce-Back

当前设计中，`launch_bounce_back_kernel` 独立于 collision kernel 运行：

```
Step 1: boundary kernel 写 f_i(wall) = f_opp[i](fluid)  → parity buffer
Step 2: collision kernel 从 parity buffer 拉取邻居 PDF
```

但在 pull scheme 下，如果 wall 节点的 PDF **永远不写**，fluid 节点拉取时读到的就是上一步 parity buffer 中的值——这**自动等价于 half-way bounce-back**。

这是 Esoteric Pull（Lehmann 2022）方案的核心洞察，被 lbmpy 等框架采用。当前 OpenCAL 的设计没有利用这一特性。

> 参考: Lehmann, "Esoteric Pull and Esoteric Push: Two Simple In-Place Streaming Schemes for the Lattice Boltzmann Method on GPUs," Computation 2022.

### 1.6 缺少 Device 端组件注册机制

| 能力 | CPU 路径 | GPU 路径 |
|------|---------|---------|
| 边界条件注册 | `OPENCAL_REGISTER` 宏 → `ComponentFactory` | 硬编码 if/else + switch |
| 碰撞模型注册 | `OPENCAL_REGISTER` 宏 → `ComponentFactory` | 硬编码 if/else + switch |
| 新增组件 | 写类 + 一行宏 | 写类 + 改 dispatch + 加具名实例化 |
| Observer 注册 | `OPENCAL_REGISTER_PLAIN` | N/A（不涉及） |

---

## 2. 推荐架构：四阶段演进路线

```
┌──────────────────────────────────────────────────────────────┐
│  Phase 1          Phase 2           Phase 3       Phase 4    │
│  消除重复         统一 kernel        扩展性框架     性能极致   │
│                                                               │
│  __host__         Unified           Device-side    A-A pattern│
│  __device__       Flag-Field        Component      (单缓冲)   │
│  共享数学库       Kernel            Registry                  │
│                                                               │
│  ~200 行          ~300 行           ~400 行        ~500 行    │
│  风险: 中         风险: 中          风险: 中       风险: 高    │
└──────────────────────────────────────────────────────────────┘
```

### 2.1 与 TASK.md 的关系

本文档是 TASK.md 的上层设计，TASK.md 中的具体 P 项（P0-P9）是本方案的实施细节。两者的关系：

| TASK.md 项 | 本文档 Phase | 说明 |
|-----------|-------------|------|
| P6 warp safety | Phase 0（前置） | 已在 gpu_collision.cu 中修复 |
| P0 + P5 GPU 边界 | Phase 1→2 | Phase 1 统一数学库 + Phase 2 统一 kernel |
| P1 + P2 + P7 D2H | 独立优化 | 与架构无关的传输优化，保留 TASK.md 设计 |
| P3 占用率调优 | Phase 2 附带 | 统一 kernel 自带线程数自适应 |
| P4 Pinned Memory | 独立优化 | 保留 TASK.md 设计 |
| P9 参数读取 | Phase 1 附带 | `__host__ __device__` 后 getter 可被 GPU 侧直接调用 |

---

## 3. Phase 1：消除 CPU/GPU 代码重复

**核心思想**：将碰撞算子和边界条件的**纯数学部分**标记为 `__host__ __device__`，让 CPU 和 GPU 共享同一份实现。

### 3.1 统一 Lattice 常量访问

**当前问题**：CPU 用 `Lattice::c[i][d]`，GPU 用 `gpu::lattice_c<L>(i, d)`。原因是 `__constant__` 内存不能直接通过 `Lattice::` 的 `constexpr` 数组访问，需要 `gpu_lattice.hpp` 中的 200+ 行 wrapper。

**方案**：让 Lattice 类的常量访问函数标记 `__host__ __device__`：

```cpp
// core/lattice/D2Q9.hpp — 改造后
struct D2Q9 {
    static constexpr int Q = 9;
    static constexpr int D = 2;
    static constexpr core::real_t cs_sq = 1.0 / 3.0;

    // 标记为 __host__ __device__，CPU/GPU 通用
    static __host__ __device__ constexpr int c(int i, int d) {
        constexpr int values[9][2] = {
            { 0, 0}, { 1, 0}, { 0, 1}, {-1, 0}, { 0,-1},
            { 1, 1}, {-1, 1}, {-1,-1}, { 1,-1}
        };
        return values[i][d];
    }
    static __host__ __device__ constexpr core::real_t w(int i) { /* ... */ }
    static __host__ __device__ constexpr int opp(int i) { /* ... */ }
};
```

CUDA nvcc 对 `constexpr` 函数标记为 `__host__ __device__` 是良好支持的（C++14 起）。C++23 host 端代码忽略 `__host__ __device__`（通过 `#ifdef __CUDACC__` 条件定义宏）。

```cpp
// core/lattice/lattice_macros.hpp
#ifdef __CUDACC__
#define OPENCAL_HOST_DEVICE __host__ __device__
#else
#define OPENCAL_HOST_DEVICE
#endif
```

**影响**：
- **删除** `include/OpenCAL/backend/gpu_lattice.hpp`（200+ 行）
- **删除** `gpu_collision.cu` 和 `gpu_boundary.cu` 中对 `gpu::lattice_c/w/opp` 的所有调用
- GPU 和 CPU 使用相同的 `Lattice::c(i, d)` 语法

### 3.2 统一碰撞算子

将碰撞算子的纯数学逻辑提取为 `__host__ __device__` 函数对象：

```cpp
// dynamics/relaxation/bgk_relax.hpp — 改造后，CPU/GPU 共享
template <typename Lattice>
struct BgkRelaxOp {
    core::real_t omega;

    template <int D>
    OPENCAL_HOST_DEVICE void relax(
        const core::real_t f_in[Lattice::Q],
        core::real_t rho,
        const core::real_t u[D],
        core::real_t f_out[Lattice::Q]) const
    {
        for (int i = 0; i < Lattice::Q; ++i) {
            core::real_t feq = equilibrium<Lattice>(i, rho, u);
            f_out[i] = f_in[i] - omega * (f_in[i] - feq);
        }
    }
};
```

CPU `BgkDynamics<L>::relax()` 和 GPU kernel 都委托给同一个 `BgkRelaxOp::relax()`：

```cpp
// CPU 侧
template <typename L>
void BgkDynamics<L>::relax(/* ... */) {
    BgkRelaxOp<L>{omega_}.relax(f_in, rho, u, f_out);
}

// GPU 侧
template <typename Lattice>
__global__ void launch_generic_collision_kernel(/* ... */) {
    // ...
    BgkRelaxOp<Lattice>{omega}.relax(f_in, rho, u_eff, f_out);
    // ...
}
```

**影响**：
- 删除 `gpu_collision.cuh` 中的 5 个 `Device*Relax` 结构体定义
- 删除 `gpu_collision.cu` 中的 5 个 `Device*Relax::operator()` 实现
- 每个新碰撞模型只需写一个 `__host__ __device__` 函数对象 → CPU 和 GPU 自动可用

### 3.3 统一边界算子

```cpp
// boundaries/wall/bounce_back_op.hpp — CPU/GPU 共享
template <typename Lattice>
struct BounceBackOp {
    // 单方向处理：给定邻居的 f_opp[i]，计算 wall 节点的 f_i
    OPENCAL_HOST_DEVICE core::real_t apply(
        int /*i*/,
        core::real_t f_opp_neighbor) const
    {
        return f_opp_neighbor;  // 标准 half-way bounce-back
    }
};

template <typename Lattice>
struct MovingWallOp {
    core::real_t wall_u[3];

    OPENCAL_HOST_DEVICE core::real_t apply(
        int i,
        core::real_t f_opp_neighbor,
        core::real_t rho_neighbor) const
    {
        core::real_t cu = 0;
        for (int d = 0; d < Lattice::D && d < 3; ++d)
            cu += static_cast<core::real_t>(Lattice::c(i, d)) * wall_u[d];
        return f_opp_neighbor
             + core::real_t(2.0) * Lattice::w(i) * rho_neighbor * cu / Lattice::cs_sq;
    }
};
```

CPU `BounceBack<L>::apply()` 和 GPU `launch_bounce_back_kernel` 都调用同一个 `BounceBackOp::apply()`。

### 3.4 Phase 1 文件变更清单

| 操作 | 文件 | 说明 |
|------|------|------|
| 修改 | `core/lattice/D2Q9.hpp` 等 5 个 lattice 文件 | 常量访问函数加 `OPENCAL_HOST_DEVICE` |
| 新增 | `core/lattice/lattice_macros.hpp` | `OPENCAL_HOST_DEVICE` 宏定义 |
| 修改 | `dynamics/relaxation/bgk.hpp` | 提取 `BgkRelaxOp` |
| 修改 | `dynamics/relaxation/trt.hpp` | 提取 `TrtRelaxOp` |
| 修改 | `dynamics/relaxation/mrt.hpp` | 提取 `MrtRelaxOp` |
| 修改 | `dynamics/relaxation/cumulant.hpp` | 提取 `CumulantRelaxOp` |
| 修改 | `dynamics/relaxation/regularized.hpp` | 提取 `RegularizedRelaxOp` |
| 新增 | `boundaries/wall/bounce_back_op.hpp` | 共享 BounceBack 算子 |
| 新增 | `boundaries/wall/moving_wall_op.hpp` | 共享 MovingWall 算子 |
| 新增 | `boundaries/periodic/periodic_op.hpp` | 共享 Periodic 算子 |
| 修改 | `src/backend/gpu_collision.cu` | 用共享 RelaxOp 替代 Device*Relax |
| 修改 | `src/backend/gpu_boundary.cu` | 用共享边界算子替代内联实现 |
| 删除 | `include/OpenCAL/backend/gpu_lattice.hpp` | 不再需要 |
| 修改 | `include/OpenCAL/backend/gpu_collision.cuh` | 删除 Device*Relax 声明 |

---

## 4. Phase 2：统一 Flag-Field Kernel

**核心思想**：利用 pull scheme 的隐式 bounce-back 属性，将 BounceBack 从独立 kernel 消除，并向统一 kernel 演进。

### 4.1 隐式 Bounce-Back 原理

在 pull scheme （A-B 双缓冲）下，时间步的数据流是：

```
Step N:
  1. Fluid 节点从 parity buffer 拉取邻居 PDF  → f_in
  2. 碰撞 → f_out
  3. f_out 写入 (1-parity) buffer

Step N+1:
  parity flip → 原来的 (1-parity) 变成新的 parity
  1. Fluid 节点从新 parity buffer 拉取邻居 PDF
```

如果 **wall 节点的 PDF 永远不写入**（碰撞 kernel 跳过 wall 节点）：
- Wall 节点的 parity buffer 中保存的是初始值
- Fluid 节点 pull 时从 wall 读取 `f_i`（即上一步 parity 中的值）
- 初始时 wall 节点的 `f_i` 来自流体侧的初始化填充

这等价于 **half-way bounce-back**，且完全不需要显式的 boundary kernel。

**关键约束**：wall PDF 的初始值必须正确设置。在 `init_fields()` 阶段，wall 节点的 PDF 应被初始化为其流体邻居的 `f_opp[i]` 值（或等价的平衡态分布）。

> 参考: Lehmann (2022) 在 Esoteric Pull 方案中首次系统化描述了此特性，并被 lbmpy 框架采用。HemeLB 也从最初的 6 种独立 kernel 合并为统一的 flag-field kernel。

### 4.2 统一 Kernel 设计

```cpp
template <typename Lattice, typename CollisionOp>
__global__ void launch_unified_kernel(
    core::real_t*       d_pdfs,
    core::real_t*       d_macro,
    const core::real_t* d_force,
    const uint8_t*      d_flags,           // ★ per-node 类型标记
    const void*         d_collision_params,
    const void*         d_boundary_params, // per-zone 参数数组
    const uint8_t*      d_zone_ids,        // node → boundary zone 映射 (0 = fluid)
    uint64_t*           d_global_err_mask,
    core::Index         N,
    int                 parity)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    constexpr int Q = Lattice::Q;
    constexpr int D = Lattice::D;
    uint8_t flag = d_flags[idx];

    // ═══ GATHER：所有节点统一执行 ═══
    core::real_t f_in[Q];
    #pragma unroll
    for (int i = 0; i < Q; ++i) {
        core::Index nei = idx + d_gather_offset<Lattice>(i);
        f_in[i] = d_pdfs[parity * Q * N + i * N + nei];
    }

    // ═══ 宏观量计算：所有节点统一执行 ═══
    core::real_t rho = 0;
    core::real_t u[D] = {};
    #pragma unroll
    for (int i = 0; i < Q; ++i) {
        rho += f_in[i];
        for (int d = 0; d < D; ++d)
            u[d] += f_in[i] * Lattice::c(i, d);
    }
    for (int d = 0; d < D; ++d) u[d] /= rho;

    // ═══ 稳定性守卫 ═══
    uint64_t err = 0;
    err |= (rho <= 0) ? GPU_ERR_NEGATIVE_DENSITY : 0;
    err |= isnan(rho) ? GPU_ERR_NAN_DENSITY : 0;
    err |= (u_norm_sq(u, D) >= Lattice::cs_sq) ? GPU_ERR_MACH_EXCEEDED : 0;
    reduce_err_mask(err, d_global_err_mask);

    // ═══ 根据 flag 分发 ═══
    int next_parity = 1 - parity;

    if (flag == FLUID) {
        // ── 标准碰撞 ──
        core::real_t f_out[Q];
        CollisionOp::relax(f_in, rho, u, d_collision_params, f_out);

        // Guo force shift
        apply_guo_force_shift(u, d_force, d_collision_params, idx, N, D);

        // 写入
        #pragma unroll
        for (int i = 0; i < Q; ++i)
            d_pdfs[next_parity * Q * N + i * N + idx] = f_out[i];
        write_macro(d_macro, idx, N, rho, u, D);

    } else if (flag == SOLID || flag == BOUNCE_BACK) {
        // ── 隐式 Bounce-Back：什么都不做 ──
        // PDF 保持当前值，fluid 邻居 pull 时自动读到
        // f_opp[i](上次碰撞写入的值)，等价于 half-way bounce-back。
        return;

    } else if (flag == MOVING_WALL) {
        // ── Moving Wall：需要动量修正 ──
        uint8_t zone = d_zone_ids[idx];
        const auto* bw = &static_cast<const DeviceMovingWallParams*>(
            d_boundary_params)[zone - 1];

        core::real_t f_out[Q];
        #pragma unroll
        for (int i = 0; i < Q; ++i) {
            core::Index nei = idx + d_gather_offset<Lattice>(i);
            uint8_t nei_flag = d_flags[nei];

            if (nei_flag == FLUID) {
                // 从 gather 阶段已读取的 f_in[opp(i)] 获取 bounce-back 项
                core::real_t f_bounce = f_in[Lattice::opp(i)];
                core::real_t rho_nei = d_macro[0 * N + nei];

                core::real_t cu = 0;
                for (int d = 0; d < D; ++d)
                    cu += Lattice::c(i, d) * bw->velocity[d];
                core::real_t correction = core::real_t(2.0)
                    * Lattice::w(i) * rho_nei * cu / Lattice::cs_sq;

                f_out[i] = f_bounce + correction;
            } else {
                f_out[i] = f_in[i];  // wall-to-wall: no change
            }
        }
        #pragma unroll
        for (int i = 0; i < Q; ++i)
            d_pdfs[next_parity * Q * N + i * N + idx] = f_out[i];
    }
    // 其他 flag（INLET, OUTLET, etc.）—— 此 kernel 不处理，走 CPU 回退
}
```

### 4.3 优势分析

| 维度 | 当前（分离 kernel） | 统一 kernel |
|------|-------------------|------------|
| BounceBack | 独立 kernel（遍历 wall nodes） | **零代码**（隐式） |
| MovingWall | 独立 kernel | 内联在碰撞 kernel 中 |
| 每步 kernel launch | 1(碰撞) + N(boundary zones) | **1** |
| 全局内存读取 | 碰撞读 1 次 + boundary 读 1 次 | **1 次**（共享 gather） |
| Warp divergence | 无（分离遍历） | 有（<5% wall 占比时可忽略） |
| 代码行数 | ~260 行 (boundary) | ~80 行 |

### 4.4 适用条件与回退策略

统一 kernel 在 **boundary 占比 < 10%** 时最优。当 boundary 占比高或 boundary 计算复杂时，使用 disaggregated 策略：

```cpp
// compile() 中的自动选择
double boundary_fraction = static_cast<double>(N_boundary) / N_total;
bool has_complex_boundary = has_moving_wall || has_inlet || has_outlet;

if (boundary_fraction < 0.10 && !has_complex_boundary) {
    // 方案 A：统一 kernel
    launch_unified_kernel<<<...>>>(...);
} else {
    // 方案 B：disaggregated kernels
    launch_fluid_kernel<<<...>>>(...);      // 高 occupancy
    launch_boundary_kernel<<<...>>>(...);   // 复杂 BC，低 occupancy
}
```

> 参考: HemeLB 最初使用 6 种独立 kernel（Interior/Wall/Inlet/Outlet/InletWall/OutletWall），后期将 Interior 和 Wall 合并为统一 kernel。Meneghin & Mahmoud (2025) 的 disaggregated design 在 boundary > 10% 时获得 2× speedup。

---

## 5. Phase 3：Device 端组件注册机制

**核心思想**：将 CPU 的 `ComponentFactory` 模式扩展到 GPU，让边界条件和碰撞模型**自注册**到 GPU dispatch 系统。

### 5.1 Device Boundary Registry

```cpp
// backend/gpu_boundary_registry.hpp

/// GPU 边界 kernel 的统一启动签名
struct GpuBoundaryLaunchArgs {
    core::real_t*       d_pdfs;
    core::real_t*       d_macro;
    const uint8_t*      d_flags;
    const core::Index*  d_indices;
    core::Index         N_indices;
    core::Index         N_total;
    const void*         d_params;   // per-zone 参数（如 wall velocity）
    int                 parity;
};

using GpuBoundaryLauncher = void (*)(const GpuBoundaryLaunchArgs&, cudaStream_t);

struct GpuBoundaryEntry {
    const char*         name;       // "BounceBack", "MovingWall", ...
    LatticeTag          lattice;
    GpuBoundaryLauncher launcher;   // 函数指针，零开销
};

class GpuBoundaryRegistry {
public:
    static GpuBoundaryRegistry& instance();

    void regist(const char* name, LatticeTag lattice, GpuBoundaryLauncher launcher);
    const GpuBoundaryEntry* find(const char* name, LatticeTag lattice) const;

    // 查询某 boundary kind 的所有 lattice 支持
    std::vector<const GpuBoundaryEntry*> find_all(const char* name) const;

private:
    std::vector<GpuBoundaryEntry> entries_;
};
```

### 5.2 注册宏

```cpp
// backend/gpu_boundary_registry.hpp

#define OPENCAL_REGISTER_GPU_BOUNDARY(Name, Lattice, Launcher) \
    namespace { \
        static const auto _gpu_bd_##Name##_##Lattice = []{ \
            opencal::backend::GpuBoundaryRegistry::instance() \
                .regist(Name, opencal::core::LatticeTag::Lattice, Launcher); \
            return 0; \
        }(); \
    }
```

### 5.3 使用示例

新增 GPU 边界只需三步（不需要修改任何现有文件）：

```cpp
// boundaries/inlet_outlet/velocity_inlet/gpu_nee.hpp

// Step 1: 写 kernel（调用 Phase 1 的共享算子）
template <typename Lattice>
__global__ void launch_nee_velocity_inlet_kernel(
    const GpuBoundaryLaunchArgs& args, int /*unused*/)  // 匹配 GpuBoundaryLauncher 签名
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= args.N_indices) return;

    core::Index idx = args.d_indices[t];
    // ... 使用 NeeVelocityInletOp<Lattice>::apply() ...
}

// Step 2: 写 host-side launcher wrapper
template <typename Lattice>
void launch_nee_velocity_inlet(const GpuBoundaryLaunchArgs& args, cudaStream_t stream) {
    int threads = Lattice::Q <= 9 ? 128 : 256;
    int blocks = (args.N_indices + threads - 1) / threads;
    launch_nee_velocity_inlet_kernel<Lattice><<<blocks, threads, 0, stream>>>(
        args.d_pdfs, args.d_macro, args.d_flags,
        args.d_indices, args.N_indices, args.N_total,
        static_cast<const DeviceNeeParams*>(args.d_params),
        args.parity);
}

// Step 3: 注册（一行！）
OPENCAL_REGISTER_GPU_BOUNDARY("VelocityInlet", D2Q9,  launch_nee_velocity_inlet<core::lattice::D2Q9>);
OPENCAL_REGISTER_GPU_BOUNDARY("VelocityInlet", D3Q19, launch_nee_velocity_inlet<core::lattice::D3Q19>);
OPENCAL_REGISTER_GPU_BOUNDARY("VelocityInlet", D3Q27, launch_nee_velocity_inlet<core::lattice::D3Q27>);
```

### 5.4 compile() 中的调用简化

**当前**（硬编码 dispatch）：
```cpp
if (info.kind == "BounceBack") {
    switch (lattice_tag) {
        case LatticeTag::D2Q9:  launch_bounce_back_kernel<D2Q9><<<...>>>(...); break;
        case LatticeTag::D3Q19: launch_bounce_back_kernel<D3Q19><<<...>>>(...); break;
        case LatticeTag::D3Q27: launch_bounce_back_kernel<D3Q27><<<...>>>(...); break;
    }
} else if (info.kind == "MovingWall") { /* ... */ }
// ... 每个 boundary kind 重复
```

**Phase 3 后**（注册表查找）：
```cpp
auto* entry = GpuBoundaryRegistry::instance().find(info.kind, lattice_tag);
if (entry) {
    GpuBoundaryLaunchArgs args = {d_pdfs, d_macro, d_flags, d_wall, N, N_total, d_params, parity};
    entry->launcher(args, stream);
} else {
    // 回退到 CPU 路径
}
```

### 5.5 GpuCompiler 类——重构 compile()

将 `simulation.cpp` 中的 ~400 行 GPU 初始化逻辑提取为独立类：

```cpp
// backend/gpu_compiler.hpp
namespace opencal::backend {

class GpuCompiler {
public:
    GpuCompiler(const SimulationSpec& spec,
                const domain::IndexLists& index_lists,
                const std::vector<Distribution>& distributions,
                int gpu_count);

    // ── 一次性上传 ──
    void upload_flag_field(const domain::FlagField& flags);
    template <typename L> void upload_gather_offsets();

    // ── Per-distribution ──
    struct DistributionGpuResources {
        std::unique_ptr<DeviceFieldStorage> pdf;
        std::unique_ptr<DeviceFieldStorage> macro;
        std::unique_ptr<DeviceFieldStorage> force;
        void*                                d_collision_params;
        std::unique_ptr<uint64_t>           d_err_mask;
        std::unique_ptr<core::Index>        d_inner_indices;
        core::Index                         N_inner;
    };
    DistributionGpuResources compile_distribution(const Distribution& d,
                                                   const DistributionSpec& spec);

    // ── Per-boundary ──
    struct BoundaryGpuResources {
        std::unique_ptr<core::Index> d_indices;
        core::Index                  N_indices;
        void*                        d_boundary_params;
        GpuBoundaryLauncher          launcher;
    };
    BoundaryGpuResources compile_boundary(const preprocessing::ZoneDescriptor& zd,
                                           LatticeTag lattice_tag);

    // ── 组装 sweep ──
    std::shared_ptr<GpuCollisionSweep> build_collision_sweep(
        const DistributionGpuResources& res,
        LatticeTag lattice_tag,
        const std::string& collision_type,
        cudaStream_t stream);

    std::shared_ptr<GpuBoundarySweep> build_boundary_sweep(
        const std::vector<BoundaryGpuResources>& boundaries,
        cudaStream_t stream);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace opencal::backend
```

compile() 中的 GPU 段简化为：
```cpp
if (s.execution.backend == Backend::Cuda) {
    GpuCompiler compiler(s, idx_lists, sim.distributions, gpu_count);
    compiler.upload_flag_field(*sim.flag_field);

    for (auto& d : sim.distributions) {
        auto res = compiler.compile_distribution(d, dist_specs[i]);
        auto sweep = compiler.build_collision_sweep(res, d.lattice_tag, spec.collision_type, stream);
        sim.scheduler->add_inner_collision(sweep, "gpu_collision");
    }

    for (auto& zd : prep.zones) {
        auto bres = compiler.compile_boundary(zd, lattice_tag);
        gpu_boundaries.push_back(std::move(bres));
    }
    auto boundary_sweep = compiler.build_boundary_sweep(gpu_boundaries, stream);
    sim.scheduler->add_boundary_sweep(boundary_sweep, "gpu_boundary");
}
```

---

## 6. Phase 4：A-A 单缓冲模式（远期）

当 GPU 显存成为瓶颈时（大尺度 3D 模拟），实现 Esoteric Pull/Push 单缓冲方案。

### 6.1 对比

| 维度 | A-B 双缓冲（当前） | A-A 单缓冲（Esoteric Pull） |
|------|-------------------|---------------------------|
| PDF 存储 | 2 × Q × N × sizeof(real_t) | **1 × Q × N × sizeof(real_t)** |
| 内存节省 | 0% | **~50%** |
| 隐式 bounce-back | 需显式 kernel 或 flag dispatch | **完全自动**（跳过 boundary 节点即可） |
| Kernel 变体 | 1 套 | 2 套（EVEN / ODD time step） |
| Moving wall 等复杂 BC | 独立 kernel | 仍需独立 kernel（EVEN/ODD 各一套） |
| 指针 swap | 每步 swap parity | swap 正/负方向指针 |

### 6.2 实施策略

Phase 4 的触发条件：
1. 用户报告显存不足
2. 3D 模拟成为主要用例
3. 超大 domain（>10^8 节点）

建议先实现 Phase 2（统一 kernel），在其稳定运行 3-6 个月后再启动 Phase 4。届时 Esoteric Pull 的 EVEN/ODD 两套逻辑可以基于 Phase 2 的统一 kernel 改进。

> 参考: Lehmann (2022) 的详细算法伪代码见 "Esoteric Pull and Esoteric Push" 论文 Listing A5。

---

## 7. GPU 边界条件覆盖规划

### 7.1 当前状态

| 边界类型 | CPU | GPU 现状 | Phase 1 | Phase 2 | Phase 3 |
|---------|:---:|:-------:|:------:|:------:|:------:|
| BounceBack | ✅ | ⚠️ 禁用 | ✅ 共享算子 | ✅ **隐式（零代码）** | ✅ |
| MovingWall | ✅ | ⚠️ 禁用 | ✅ 共享算子 | ✅ 内联 | ✅ |
| Periodic | ✅ | ⚠️ 未测试 | ✅ 共享算子 | ✅ 独立 kernel | ✅ |
| VelocityInlet (NEE) | ✅ | ❌ | ✅ 共享算子 | — | ✅ 注册 |
| VelocityInlet (Zou-He) | ✅ | ❌ | — | — | ✅ 注册 |
| VelocityInlet (Regularized) | ✅ | ❌ | — | — | ✅ 注册 |
| VelocityInlet (Equilibrium) | ✅ | ❌ | — | — | ✅ 注册 |
| Pressure (Zou-He) | ✅ | ❌ | — | — | ✅ 注册 |
| Pressure (NEE) | ✅ | ❌ | — | — | ✅ 注册 |
| Pressure (Anti-BB) | ✅ | ❌ | — | — | ✅ 注册 |
| ConvectiveOutflow | ✅ | ❌ | — | — | ✅ 注册 |
| SpecularReflection | ✅ | ❌ | — | — | ✅ 注册 |
| CurvedWall | ✅ | ❌ | — | — | ✅ 注册 |
| PartialBounceBack | ✅ | ❌ | — | — | ✅ 注册 |
| Thermal BC | ✅ | ❌ | — | — | ✅ 注册 |

### 7.2 实现优先级

按使用频率和实现难度排序：

1. **P0**: BounceBack + MovingWall（已有代码，修复 bug）
2. **P1**: Periodic（已有代码，验证测试）
3. **P2**: VelocityInlet (NEE) — 最常用的入口边界
4. **P3**: Pressure (Anti-BB + Zou-He) — 最常用的出口/压力边界
5. **P4**: ConvectiveOutflow — 湍流模拟必需
6. **P5**: Thermal BC — 热对流模拟
7. **Backlog**: CurvedWall, PartialBounceBack, SpecularReflection（高级几何）

---

## 8. 多 Lattice 支持规划

### 8.1 当前状态

| Lattice | CPU | GPU Collision | GPU Boundary |
|---------|:---:|:------------:|:------------:|
| D2Q5 | ✅ | ❌ | ❌ |
| D2Q9 | ✅ | ✅ | ✅ |
| D3Q7 | ✅ | ❌ | ❌ |
| D3Q19 | ✅ | ✅ | ✅ |
| D3Q27 | ✅ | ✅ | ✅ |

### 8.2 Phase 1 后的改进

Phase 1（`__host__ __device__` 共享）后，lattice 常量直接来自 Lattice 类，不再需要 `gpu_lattice.hpp` 中手动为每种 lattice 添加 wrapper。新增 lattice 支持只需：

1. 确保 `Lattice::c(i,d)`、`Lattice::w(i)` 等方法标记 `OPENCAL_HOST_DEVICE`
2. 在 `gpu_collision.cu` 底部加一行显式实例化
3. 在 `dispatch_by_lattice` 中加一个 case（已有 X-macro，自动支持）

---

## 9. 与现有文档和代码的关系

| 文件 | 关系 | 本文档的影响 |
|------|------|------------|
| [gpu_backend_design.md](gpu_backend_design.md) | 总体架构设计 | 本文档是 GPU backend 的**上层优化设计**，不改变四层抽象结构 |
| [TASK.md](TASK.md) | 具体实施计划（P0-P9） | 本文档的 Phase 1-4 **替代和扩展** TASK.md 的部分 P 项 |
| [framework_design.md](framework_design.md) | 12 模块架构 | 本文档仅影响 `backend/` 和 `dynamics/` 模块的 GPU 部分 |
| `gpu_collision.cu` | 碰撞 kernel 实现 | Phase 1→2 重构，共享 RelaxOp |
| `gpu_boundary.cu` | 边界 kernel 实现 | Phase 1→2 重构，共享边界算子 |
| `gpu_lattice.hpp` | Lattice wrapper | Phase 1 删除 |
| `simulation.cpp` | compile() GPU 段 | Phase 3 提取为 GpuCompiler |

### 9.1 对 TASK.md 的变更

| TASK.md 原项 | 变更 | 原因 |
|-------------|------|------|
| P0 (GPU 边界) | **被 Phase 1→2 覆盖** | Phase 2 统一 kernel 替代分离的 boundary kernel |
| P1+P2+P7 (D2H) | 保留不变 | 传输优化与架构无关 |
| P3 (占用率) | **被 Phase 2 覆盖** | 统一 kernel 自带线程数自适应 |
| P4 (Pinned) | 保留不变 | 独立优化 |
| P5 (force 清零) | **被 Phase 2 覆盖** | 统一 kernel 中 force 清零合并 |
| P6 (warp safety) | 已完成 | — |
| P9 (参数读取) | **被 Phase 1 覆盖** | `__host__ __device__` 后 getter 可被 GPU 侧直接调用 |

---

## 10. 风险与缓解

| 风险 | 等级 | 缓解 |
|------|------|------|
| `__host__ __device__` constexpr 与 nvcc 兼容性 | 🟡 中 | CUDA 10+ 完整支持 `__host__ __device__ constexpr`；用 `#ifdef __CUDACC__` 条件宏 |
| 统一 kernel 的 warp divergence | 🟡 中 | 自动检测 boundary 占比；超过 10% 回退 disaggregated |
| 隐式 bounce-back 的 PDF 初始化 | 🟡 中 | `init_fields()` 中 wall 节点需设置正确的初始值；单元测试逐方向验证 |
| `GpuBoundaryRegistry` 静态初始化顺序 | 🟢 低 | 使用函数内 static 变量（Meyer's Singleton），C++11 保证线程安全 |
| 重构期间回归 | 🟡 中 | Phase 1→2→3 各自独立可测试；每个 Phase 有独立的验证标准 |
| MovingWall 内联到碰撞 kernel 的寄存器压力 | 🟢 低 | MovingWall 只在 boundary 节点上执行额外计算；fluid 节点不受影响 |

---

## 11. 验证策略

| Phase | 测试用例 | 验证内容 |
|-------|---------|---------|
| 1 | cavity_2d (D2Q9) | 共享 RelaxOp 结果与重构前一致 |
| 1 | cavity_3d (D3Q19) | D3Q19/D3Q27 所有碰撞模型结果不变 |
| 1 | 编译测试 | D2Q5/D3Q7 CPU 路径不受影响 |
| 2 | cavity_2d (D2Q9) | 隐式 bounce-back vs 显式结果逐节点一致 |
| 2 | cavity_2d + MovingWall | 统一 kernel MovingWall vs 分离 kernel 结果一致 |
| 2 | `compute-sanitizer` | 无非法内存访问 |
| 2 | `nvprof --metrics achieved_occupancy` | 占用率 ≥ 60% |
| 3 | 新边界类型注册 | NeeVelocityInlet GPU 结果 vs CPU 一致 |
| 3 | D3Q27 + all boundaries | 所有注册的 GPU 边界可用 |
| 4 | 大尺度 3D | A-A 模式内存使用减少 ~50%，结果无退化 |

---

## 12. 实施建议

1. **Phase 1 可以立即开始**——低风险，高回报（消除代码重复），与当前 bug 修复并行
2. **Phase 2 应在 Phase 1 完成后实施**——依赖共享算子
3. **Phase 3 与 Phase 2 有一定独立性**——Device Registry 可以先用于 boundary，后扩展到 collision
4. **Phase 4 是远期目标**——等到显存真正成为瓶颈时再启动
