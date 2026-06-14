# 多节点多 GPU 后端设计方案

> 状态：设计文档 — 2026-06-13（已整合两轮架构评审修正）
>
> 原则：一步到位支持多节点多 GPU，不渐进演进。与 `compi` 通信库协同设计。

---

## 1. 可行性总结

**结论：可行。** 现有架构中有四个关键设计已经对标工业级多 GPU LBM 求解器（HemeLB、walberla）的核心模式：

| 现有设计 | GPU 收益 |
|----------|---------|
| SoA 内存布局（`FieldStorage`） | 合并访问（coalesced access），完美 GPU |
| Inner/Outer 节点分离（`IndexLists`） | >90% 节点走快速路径，零 warp 分支发散 |
| `dispatch_by_lattice` + X-macro | 编译期类型恢复，消除 GPU kernel 内的虚函数 |
| Scheduler 阶段回调（`halo_begin`/`halo_end`） | 通信-计算重叠的精确插入点 |

不需要推翻重来。需要新增 4 个隔离良好的抽象层（~15 个新文件），每个都不破坏现有 CPU pipeline。

---

## 2. 整体架构：四层抽象

```
                          ┌─────────── Scheduler ───────────┐
                          │  (不变 — 仍然调度 Phase A→B→C)   │
                          └──────────────┬───────────────────┘
                                         │
               ┌─────────────────────────┼─────────────────────────┐
               │                         │                         │
     ┌─────────▼─────────┐   ┌──────────▼──────────┐   ┌─────────▼─────────┐
     │ ① DeviceMemory    │   │ ② GpuSweep          │   │ ③ DistributedTopo │
     │ 独立 device 存储   │   │ 非虚函数 kernel      │   │ 多节点 + 多 GPU     │
     │ (domain/ 无 CUDA)  │   │ 启动器 (类型擦除在    │   │ 域分解 + Halo      │
     │ DeviceFieldStorage  │   │ Sweep 边界完成)      │   │ 拓扑感知            │
     └─────────┬─────────┘   └──────────┬──────────┘   └─────────┬─────────┘
               │                        │                        │
               └────────────────────────┼────────────────────────┘
                                        │
                          ┌─────────────▼─────────────┐
                          │ ④ DeviceDynamics          │
                          │ 碰撞参数在 device 端的     │
                          │ POD 镜像 (IDeviceSyncable) │
                          └───────────────────────────┘
```

---

## 3. 通信栈分层与 `compi` 的位置

`compi`（`contrib/compi`）是一个 CPU 端 MPI 抽象库，提供类型安全的 P2P、集体通信、拓扑管理和 TLV 帧协议。它**不涉及 GPU 概念**——设计上正确地位于通信栈的 MPI 传输层。

```
┌──────────────────────────────────────────────────────────┐
│  OpenCAL 通信模块  (需新建)                               │
│  ┌────────────────────────────────────────────────────┐  │
│  │  gpu_halo.cu         LBM 特有: halo 面打包/解包 GPU │  │
│  │                      内核, 通信-计算重叠编排         │  │
│  ├────────────────────────────────────────────────────┤  │
│  │  distributed.hpp     多 GPU 拓扑, device 分配,      │  │
│  │                      CUDA IPC / cudaMemcpyPeer      │  │
│  ├────────────────────────────────────────────────────┤  │
│  │  halo_exchange.hpp   统一 halo 交换接口             │  │
│  │                      (对接 Scheduler 回调)          │  │
│  └────────────────────┬───────────────────────────────┘  │
│                       │                                   │
│                       ▼                                   │
│  ┌────────────────────────────────────────────────────┐  │
│  │              compi  ← 复用, 从 contrib/compi        │  │
│  │  ┌──────────┐ ┌──────────┐ ┌──────────────────┐   │  │
│  │  │ Channel  │ │Collectiv │ │ Topology         │   │  │
│  │  │ Isend/   │ │ broadcast│ │ CartCreateParams │   │  │
│  │  │ Irecv    │ │ gather   │ │ cart_coords      │   │  │
│  │  │ any_tag  │ │ alltoall │ │ graph_neighbors  │   │  │
│  │  └──────────┘ └──────────┘ └──────────────────┘   │  │
│  └────────────────────┬───────────────────────────────┘  │
│                       │                                   │
└───────────────────────┼───────────────────────────────────┘
                        ▼
              ┌──────────────────┐
              │  libmpi / libfabric │
              └──────────────────┘
```

> **与现有骨架的关系**：`communication/halo_exchange.hpp` 当前的 `HaloExchange` 类是空壳占位（`beginExchange` / `endExchange` 空函数体）。本方案**替换**该空壳，用 GPU-aware 的 `halo_exchange.hpp` 实现上述编排层。

### `compi` 覆盖的职责

| 职责 | compi API | 之前（手写 MPI） |
|------|----------|-----------------|
| MPI 生命周期 | `Environment` 类 RAII 管理 `MPI_Init`/`MPI_Finalize` | 手动调用 |
| 非阻塞 P2P | `Channel::isend_frame_async` / `irecv_frame_async` | `MPI_Isend`/`MPI_Irecv` + 手动 tag |
| 标签管理 | `TagNamespace` + `TagLease` 自动分配/回收 | 硬编码常量，易冲突 |
| 3D Cartesian 拓扑 | `topology::create_cartesian` + `cart_coords` + `cart_rank` | `MPI_Cart_create` + `MPI_Cart_shift` |
| 图拓扑（多 GPU 间） | `topology::create_graph` + `graph_neighbors` | 手写邻接表 |
| 集体归约 | `collectives::allreduce(ctx, local_err, MPI_BOR)` | `MPI_Allreduce` |
| 帧完整性 | TLV 帧协议（魔数 + 版本 + 数据类型 + 长度 + 可选 CRC/xxHash） | 无 |
| 固定类型检测 | `is_fixed_type_v<T>` + `mpi_datatype_of<T>()` | `sizeof` + 手动映射 |

### `compi` 不覆盖的职责（需 OpenCAL 侧实现）

| 职责 | 原因 |
|------|------|
| CUDA-aware MPI（device pointer 直传） | compi 只接受 host 端 `std::vector<std::byte>` 和固定类型指针 |
| GPU peer-to-peer（`cudaMemcpyPeer` / CUDA IPC） | 纯 GPU 概念 |
| LBM halo 面打包/解包 GPU kernel | 需要了解 SoA + parity 双缓冲 + NeighborOffsets |
| 通信-计算重叠编排（stream 管理） | LBM 特有的 Phase B2/Halo 重叠调度 |

---

## 4. ① DeviceMemory — 独立 device 存储

### 设计原则

**保持 `domain/` 模块和 `core/` 模块对 CUDA 完全透明。** 现有 `FieldStorage` 是纯 host 类——`std::vector<real_t>` + `data()` / `component()` 访问器。不在其中混入 CUDA 内存管理。

### `DeviceFieldStorage`（新增于 `backend/gpu_memory.hpp`）

```cpp
namespace opencal::backend {

class DeviceFieldStorage {
public:
    DeviceFieldStorage(Index num_nodes, Index num_components, int device_id = 0);
    ~DeviceFieldStorage();  // cudaFree

    // 禁止拷贝，允许移动
    DeviceFieldStorage(const DeviceFieldStorage&) = delete;
    DeviceFieldStorage& operator=(const DeviceFieldStorage&) = delete;
    DeviceFieldStorage(DeviceFieldStorage&&) noexcept;
    DeviceFieldStorage& operator=(DeviceFieldStorage&&) noexcept;

    // 工厂：从 host FieldStorage 上传
    static DeviceFieldStorage from_host(
        const domain::FieldStorage& src, int device_id, cudaStream_t stream = 0);

    // 下载到 host
    void copy_to_host(domain::FieldStorage& dst, cudaStream_t stream = 0) const;

    // 直接 device-device 传输
    void copy_to_peer(DeviceFieldStorage& dst, cudaStream_t stream = 0) const;

    // 访问器（与 host FieldStorage 保持一致的接口语义）
    real_t* data() { return ptr_; }
    const real_t* data() const { return ptr_; }
    real_t* component(Index c) { return ptr_ + c * num_nodes_; }
    const real_t* component(Index c) const { return ptr_ + c * num_nodes_; }

    Index num_nodes() const { return num_nodes_; }
    Index num_components() const { return num_components_; }
    int device_id() const { return device_id_; }

private:
    real_t* ptr_ = nullptr;
    Index num_nodes_ = 0, num_components_ = 0;
    int device_id_ = 0;
};

} // namespace opencal::backend
```

### NeighborOffsets 的 device 端镜像（`backend/gpu_memory.hpp`）

`NeighborOffsets<L>` 是 host 端结构体（[neighbor_offsets.hpp](../include/OpenCAL/domain/neighbor_offsets.hpp)）。由于 `__constant__` 不能是模板变量，每种格子需要独立的常量变量：

```cpp
// ── backend/gpu_memory.hpp ──
// 每种格子对应一个 __constant__ 数组（Q 值不同）
__constant__ core::Index d_gather_offsets_D2Q5[5];
__constant__ core::Index d_gather_offsets_D2Q9[9];
__constant__ core::Index d_gather_offsets_D3Q7[7];
__constant__ core::Index d_gather_offsets_D3Q19[19];
__constant__ core::Index d_gather_offsets_D3Q27[27];

// upload 辅助函数（在 compile() 中通过 dispatch_by_lattice 调用）
template <typename L>
void upload_gather_offsets(const domain::NeighborOffsets<L>& host_offsets) {
    constexpr auto* dst = constant_ptr_for_lattice<L>();  // constexpr 选择正确变量
    cudaMemcpyToSymbol(dst, host_offsets.gather_offset.data(),
                       L::Q * sizeof(core::Index));
}
```

### 多 GPU 场景：`DeviceAssembly`

每个 GPU 拥有独立的 device 端场副本。`UntypedSimulationAssembly` 新增：

```cpp
struct DeviceAssembly {
    int gpu_id;
    cudaStream_t stream;
    // 每个 distribution 的 device 端场
    struct DeviceDistribution {
        DeviceFieldStorage pdf_storage;    // 2*Q*N_local, Device
        DeviceFieldStorage macro_storage;  // 4*N_local
        DeviceFieldStorage force_storage;  // 3*N_local (optional)
        std::unordered_map<std::string, DeviceFieldStorage> scalar_storages;
    };
    std::vector<DeviceDistribution> distributions;
};
```

---

## 5. ② GpuSweep — 类型擦除在 Sweep 边界的 Kernel 启动器

**核心问题**：`IDynamics::collide_one()` 是虚函数——GPU kernel 不能调用。但编译期类型在 `compile()` 中是已知的。

**方案**：在 `compile()` 时用 `dispatch_by_lattice` 恢复编译期类型，将其捕获到 `std::function` 中，在 Sweep 边界完成类型擦除。GPU kernel 内部完全不经过虚函数——格子常量（`Q`, `c[i][d]`, `w[i]`, `cs_sq`）全部 `constexpr`。

### GpuCollisionSweep（运行期 GPU 数量）

```cpp
class GpuCollisionSweep : public core::ISweep {
public:
    using KernelLauncher = std::function<void(int parity, cudaStream_t)>;

    void add_gpu(KernelLauncher launcher, cudaStream_t stream) {
        launchers_.push_back(std::move(launcher));
        streams_.push_back(stream);
    }

    /// 设置关联的 dynamics 引用（供 IDeviceSyncable 检查，参见 §8）
    void set_dynamics(std::shared_ptr<core::IDynamics> dynamics) {
        dynamics_ = std::move(dynamics);
        // 尝试获取 IDeviceSyncable 接口（仅 GPU 构建可见）
        // compile() 时检查一次，缓存结果，避免每步 dynamic_cast
        #ifdef OPENCAL_ENABLE_CUDA
        syncable_ = dynamic_cast<backend::IDeviceSyncable*>(dynamics_.get());
        #else
        syncable_ = nullptr;
        #endif
    }

    void execute(int parity, Index) override {
        // 检查 device 参数是否需要同步（参见 §8 IDeviceSyncable）
        if (syncable_ && syncable_->device_params_dirty()) {
            upload_params();  // 重新上传 POD 参数到 device
            syncable_->clear_device_params_dirty();
            // 注意：只对 GPU 0 的 stream 做一次上传；所有 GPU 共享相同的碰撞参数
        }
        for (size_t g = 0; g < launchers_.size(); ++g)
            launchers_[g](parity, streams_[g]);
    }

private:
    std::vector<KernelLauncher> launchers_;  // per-GPU
    std::vector<cudaStream_t>   streams_;
    std::shared_ptr<core::IDynamics> dynamics_;
    backend::IDeviceSyncable* syncable_ = nullptr;  // 缓存，compile() 时设置，可为 null
};
```

> **设计决策**：将 `IDeviceSyncable*` 在 `compile()` 时通过 `dynamic_cast` 解析一次并缓存，避免每步执行 `dynamic_cast`。GPU 数量使用运行期 `std::vector`（非编译期模板参数），支持异构集群。

### `compile()` 中的构造逻辑

```cpp
auto make_gpu_launcher = [&]<typename L>(std::type_identity<L>) {
    // 1. 上传 NeighborOffsets 到 __constant__ memory（仅一次，所有 GPU 共享）
    upload_gather_offsets<L>(host_offsets);

    // 2. 上传 DeviceDynamics 参数
    auto* d_params = upload_dynamics_params(*dynamics);

    // 3. 分配全局 err_mask buffer（每 GPU 一个 uint64_t，初始化为 0）
    uint64_t* d_global_err_mask;
    cudaMalloc(&d_global_err_mask, sizeof(uint64_t));
    cudaMemset(d_global_err_mask, 0, sizeof(uint64_t));

    return [
        d_pdfs   = device.distributions[0].pdf_storage.data(),
        d_macro  = device.distributions[0].macro_storage.data(),
        d_force  = device.distributions[0].force_storage.data(),
        d_params = d_params,
        d_global_err_mask = d_global_err_mask,  // ★ 显式 kernel 参数
        inner_N  = index_lists.inner_nodes().size()]
       (int parity, cudaStream_t stream) {
        launch_collision_kernel<L><<<grid, block, 0, stream>>>(
            d_pdfs, d_macro, d_force, d_params, d_global_err_mask, inner_N, parity);
    };
};
```

### GPU 碰撞 kernel

```cpp
template <typename L>
__global__ void launch_collision_kernel(
    const real_t* d_pdfs, real_t* d_macro, const real_t* d_force,
    const DeviceBgkParams* d_params,
    uint64_t* d_global_err_mask,       // ★ 显式参数：全局 err_mask buffer
    Index N, int parity)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    constexpr int Q = L::Q;
    constexpr int D = L::D;
    int next_parity = 1 - parity;
    real_t omega = d_params->omega;
    real_t tau   = d_params->tau;

    // ── GATHER: 纯加法（快速路径, inner 节点）──
    // 引用对应格子的 __constant__ 偏移数组（由 upload_gather_offsets 上传）
    std::array<real_t, Q> f_in;
    #pragma unroll
    for (int i = 0; i < Q; ++i) {
        Index nei = idx + d_gather_offsets_for<L>(i);
        // d_gather_offsets_for<L>(i) → 编译期选择正确 __constant__ 变量，纯加法
        f_in[i] = d_pdfs[parity * Q * N + i * N + nei];
        // ↑ SoA: 分量 i 的 N 个节点连续 → 合并访问
    }

    // ── COLLAPSE: 寄存器内计算 ──
    real_t rho = 0;
    Vector<real_t, D> u{};
    #pragma unroll
    for (int i = 0; i < Q; ++i) { rho += f_in[i]; u += f_in[i] * L::c[i]; }
    u /= rho;

    // 稳定性守卫: warp shuffle 归约（零 shared memory）
    uint64_t err = 0;
    err |= (rho <= 0) ? ERR_NEGATIVE_DENSITY : 0;
    err |= isnan(rho) ? ERR_NAN_DENSITY : 0;
    err |= (u.norm_sq() >= L::cs_sq) ? ERR_MACH_EXCEEDED : 0;

    // uint64_t 拆分为高低 32 位进行 warp shuffle OR 归约
    uint32_t err_lo = static_cast<uint32_t>(err & 0xFFFFFFFFULL);
    uint32_t err_hi = static_cast<uint32_t>(err >> 32);
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        err_lo |= __shfl_down_sync(0xFFFFFFFF, err_lo, offset);
        err_hi |= __shfl_down_sync(0xFFFFFFFF, err_hi, offset);
    }
    if ((threadIdx.x & 31) == 0) {  // 仅 lane 0
        uint64_t warp_err = (static_cast<uint64_t>(err_hi) << 32) | err_lo;
        atomicOr(d_global_err_mask, warp_err);  // ★ 显式参数
    }

    // 写入 MacroView (SoA)
    real_t u_force[3] = {0, 0, 0};
    #pragma unroll
    for (int d = 0; d < D; ++d)
        u_force[d] = u[d] + tau * d_force[d * N + idx] / rho;

    d_macro[0 * N + idx] = rho;
    #pragma unroll
    for (int d = 0; d < D; ++d)
        d_macro[(1 + d) * N + idx] = u_force[d];

    // BGK relax + WRITE: next_parity
    #pragma unroll
    for (int i = 0; i < Q; ++i) {
        real_t feq = compute_feq<L>(i, rho, u_force);
        real_t f_out = f_in[i] - omega * (f_in[i] - feq);
        d_pdfs[next_parity * Q * N + i * N + idx] = f_out;
    }
}
```

### 稳定性检测策略

`err_mask` 的全局归约采用**降频 + 独立检测**策略：

- **局部检测**：每个 GPU kernel 执行 warp shuffle err_mask 归约 → `atomicOr` → D2H copy 到 host（每步，~8 bytes per GPU）
- **独立中止**：任一 rank 检测到非零 err_mask → 通过 crash_handler 写入 CrashDump → `MPI_Abort` 终止所有进程。在 LBM 中，发散总是全局灾难性的（NaN 通过 halo 快速传播），独立中止是正确且更快的策略
- **周期性全局归约**：每 `N_safety` 步（默认 100）调用 `compi::collectives::allreduce(err_mask, MPI_BOR)`，仅用于统计/日志

```cpp
void execute_step() {
    // ... Phase A/B/C ...

    global_err_mask = 0;
    for (auto& gpu : gpu_sweeps_)
        gpu.collect_err_mask(global_err_mask);  // D2H copy, ~8 bytes per GPU

    if (global_err_mask) {
        crash_handler_(global_err_mask);     // 写入 CrashDump → MPI_Abort
    }

    // 降频全局归约（仅诊断）
    if (step % safety_interval == 0) {
        uint64_t diag_err = compi::collectives::allreduce(
            ctx_, global_err_mask, MPI_BOR);
        if (diag_err) log_warning("stability violation detected across cluster");
    }
}
```

---

## 6. ③ DistributedTopology — 多节点多 GPU 拓扑

```
    MPI_COMM_WORLD (P 个 rank)
    │
    ├── Rank 0 ──────────────────────────────────────────
    │   ├── GPU 0: nodes [0 .. Nz_0-1]     ← Z 方向切片
    │   ├── GPU 1: nodes [Nz_0 .. Nz_1-1]
    │   └── GPU 2: nodes [Nz_1 .. Nz_2-1]
    │   │
    │   │   Intra-node Halo: GPU peer-to-peer (cudaMemcpyPeer)
    │   │
    ├── Rank 1 ──────────────────────────────────────────
    │   ├── GPU 0: ...
    │   └── GPU 1: ...
    │
    │   Inter-node Halo: compi (MPI transport)
    │
    └── Rank P-1 ────────────────────────────────────────
```

```cpp
struct DistributedTopology {
    // ── MPI 层（通过 compi）──
    int mpi_rank, mpi_size;
    compi::TopologyHandle cart_topo;    // compi 封装的 Cartesian 拓扑
    std::vector<int> cart_neighbors;     // 6 个邻居的 rank

    // ── 每 rank 的 GPU 层 ──
    int gpus_per_node;
    std::vector<int> local_gpu_ids;

    // ── 域分解 ──
    Index global_Nx, global_Ny, global_Nz;
    Index local_Nx,  local_Ny,  local_Nz;
    Index halo_radius = 1;

    // ── Halo 面映射 ──
    struct FaceMap {
        std::vector<Index> send_nodes;  // 此面上发送的局部节点索引
        std::vector<Index> recv_nodes;  // 接收数据写入的局部节点索引
        int neighbor_rank;
        int neighbor_gpu;               // 对端 GPU（同节点时有效）

        // 多组分扩展：buffer 大小 = num_distributions × Q × face_nodes
        Index buffer_size_bytes(Index num_distributions, int Q) const {
            return num_distributions * Q * send_nodes.size() * sizeof(real_t);
        }
    };
    std::array<FaceMap, 6> faces;       // ±X, ±Y, ±Z

    // ── 工厂 ──
    static DistributedTopology from_yaml(cfg::View root_view);
};
```

> **多组分扩展说明**：`FaceMap::buffer_size_bytes(num_distributions, Q)` 根据分布数量自动计算 halo buffer 大小。N 种分布 → N × Q × face_nodes × sizeof(real_t)。`compile()` 从 `model->distribution_specs()` 获取分布数量。

### YAML 拓扑参数规范

`cfg::View` 是现有 `contrib/paramweave` 的视图类型（已在 `core/config_utils.hpp` 中使用）。`from_yaml()` 从 YAML 中读取：

```yaml
Execution:
  Backend: "Cuda"
  GpusPerNode: 4

Domain:
  Decomposition:
    Dims: [2, 2, 1]       # MPI Cartesian 分解 (Px × Py × Pz)
    Periodic: [false, false, false]
```

`gpus_per_node` 通过运行时 `cudaGetDeviceCount()` 验证；`Dims` 与 `MPI_Dims_create` 交叉验证。

---

## 7. Halo 交换的双流设计

### 双流 + CUDA Event 方案

```cpp
class GpuHaloExchange {
public:
    void begin(int parity) {
        // 记录 pack kernel 完成事件
        cudaEventRecord(pack_done_event_, compute_stream_);

        for (int face = 0; face < 6; ++face) {
            auto& fm = topo_.faces[face];
            if (fm.neighbor_rank < 0) continue;  // 域边界

            // Halo stream 等待对应 face 的 pack 完成
            cudaStreamWaitEvent(halo_stream_, pack_done_event_, 0);

            if (topo_.is_same_node(fm.neighbor_rank)) {
                // ── 路径 A: Intra-node GPU peer-to-peer ──
                cudaMemcpyPeerAsync(d_recv_buf_, devices_[fm.neighbor_gpu].gpu_id,
                                    d_send_buf_, devices_[current_gpu_].gpu_id,
                                    buf_bytes, halo_stream_);
            } else {
                // ── 路径 B: Inter-node via compi ──
                // D2H 在 halo_stream 上异步进行
                cudaMemcpyAsync(h_send_buf_, d_send_buf_, buf_bytes,
                                cudaMemcpyDeviceToHost, halo_stream_);

                // halo_stream 完成 D2H 后 → 后台线程发起 compi MPI
                cudaLaunchHostFunc(halo_stream_,
                    [](void* arg) {
                        auto* self = static_cast<GpuHaloExchange*>(arg);
                        auto req = self->channel_.isend_serialized(
                            self->ctx_, self->neighbor_rank_, self->h_send_bytes_, self->halo_ns_);
                        {
                            std::lock_guard<std::mutex> lk(self->pending_mutex_);
                            self->pending_sends_.push_back(std::move(req));
                        }
                    }, this);
            }
        }
    }

    void end() {
        // 安全地取出所有 pending sends（与回调互斥）
        std::vector<TransportRequest> sends;
        {
            std::lock_guard<std::mutex> lk(pending_mutex_);
            sends.swap(pending_sends_);
        }
        for (auto& req : sends) req.wait();

        // H2D + unpack kernel 在 halo_stream 上
        for (int face = 0; face < 6; ++face) {
            cudaMemcpyAsync(d_recv_buf_, h_recv_buf_, buf_bytes,
                            cudaMemcpyHostToDevice, halo_stream_);
            launch_unpack_halo_kernel<L><<<..., halo_stream_>>>(
                face_maps_[face], d_recv_buf_, d_pdfs_, parity);
        }
        cudaStreamSynchronize(halo_stream_);
    }

private:
    cudaStream_t compute_stream_;  // collision kernel 使用
    cudaStream_t halo_stream_;     // pack/D2H/MPI/H2D/unpack 使用
    cudaEvent_t  pack_done_event_;

    std::mutex pending_mutex_;     // ★ 保护 pending_sends_（cudaLaunchHostFunc 在后台线程）
    std::vector<TransportRequest> pending_sends_;
    // ...
};
```

> **`pending_mutex_` 是必须的**：`cudaLaunchHostFunc` 的回调运行在 CUDA 驱动管理的后台线程，而 `end()` 在主线程执行。`mutex` + `swap` 消除了对 `pending_sends_` 的并发读写竞态。

### Halo 三路径传输

| 场景 | 机制 | 典型延迟 |
|------|------|---------|
| 同 GPU 内（inner 节点） | 不需要 halo — 直接内存访问 | 0 |
| 同节点 GPU 间 | `cudaMemcpyPeerAsync` in halo_stream | ~5 μs |
| 跨节点 MPI（CUDA-aware） | `compi::Channel` + device pointer | ~2-10 μs (NVLink/IB) |
| 跨节点 MPI（无 CUDA-aware） | halo_stream D2H → `cudaLaunchHostFunc` → compi → H2D | ~50 μs |

---

## 8. ④ DeviceDynamics — GPU 端碰撞参数 POD

### 设计原则

**保持 `core/` 模块对 GPU 概念零感知。** 不在 `IDynamics` 中添加 GPU 相关虚函数。脏位同步通过 `backend/` 模块内的独立接口完成。

### `IDeviceSyncable`（置于 `backend/gpu_dynamics.hpp`，仅 CUDA 构建可见）

```cpp
namespace opencal::backend {

/// 混入接口：标记碰撞模型需要 device 参数同步。
/// 仅 GPU 构建时可见——core/ 模块不感知此接口。
class IDeviceSyncable {
public:
    virtual bool device_params_dirty() const = 0;
    virtual void clear_device_params_dirty() = 0;
    virtual ~IDeviceSyncable() = default;
};

} // namespace opencal::backend
```

### 碰撞模型的条件继承

```cpp
// ── bgk.hpp（简化示意）──
#ifdef OPENCAL_ENABLE_CUDA
#include <OpenCAL/backend/gpu_dynamics.hpp>
#endif

template <typename L>
class BgkDynamics : public core::IDynamics
#ifdef OPENCAL_ENABLE_CUDA
                  , public backend::IDeviceSyncable
#endif
{
    void set_body_force(const Vector<real_t, 3>& F) override {
        body_force_ = F;
        params_dirty_ = true;
    }
    bool device_params_dirty() const override { return params_dirty_; }
    void clear_device_params_dirty() override { params_dirty_ = false; }

private:
    mutable bool params_dirty_ = false;
};
```

### `GpuCollisionSweep` 中的同步逻辑

同步指针在 `compile()` 时通过 `dynamic_cast` 解析一次并缓存（参见 §5 类定义）：

```cpp
void execute(int parity, Index) override {
    // syncable_ 在 compile() 时解析并缓存（为 nullptr 若模型不支持）
    if (syncable_ && syncable_->device_params_dirty()) {
        upload_params();
        syncable_->clear_device_params_dirty();
    }
    for (size_t g = 0; g < launchers_.size(); ++g)
        launchers_[g](parity, streams_[g]);
}
```

> **设计要点**：`dynamic_cast` 仅在 `compile()` 中执行一次（`set_dynamics()` 中），不在每步执行。`core/` 中的 `IDynamics` 不受任何 GPU 概念污染。

### 碰撞模型的 device 参数 POD 清单

| 碰撞模型 | Host 类 | Device POD | 运行时值（需上传） | 编译期常量（kernel 内 constexpr） |
|---------|---------|-----------|-------------------|----------------------------------|
| BGK | `BgkDynamics<L>` | `DeviceBgkParams` | `omega`, `tau`, `body_force` | `Q`, `c[i][d]`, `w[i]`, `cs_sq` |
| TRT | `TrtDynamics<L>` | `DeviceTrtParams` | `omega_plus`, `omega_minus` | `Q`, `c[i][d]`, `w[i]`, `cs_sq`, `opp[i]` |
| MRT | `MrtDynamics<L>` | `DeviceMrtParams` | `s[Q]`（松弛率数组） | `Q`, `M` 矩阵, `c[i][d]`, `w[i]`, `cs_sq` |
| Cumulant | `CumulantDynamics<L>` | `DeviceCumulantParams` | `omega` | `Q`, `c[i][d]`, `w[i]`, `cs_sq` |
| Regularized | `RegularizedDynamics<L>` | `DeviceRegularizedParams` | `omega` | `Q`, `c[i][d]`, `w[i]`, `cs_sq` |
| Pseudopotential | `PseudopotentialDynamics<L,E>` | `DevicePseudopotentialParams` | `G`, `wall_psi`, `gravity`, `gravity_dir`, `BgkParams` | `Q`, `c[i][d]`, `w[i]`, EOS 的 `psi()` 需 `__device__` |
| SGS Smagorinsky | `SgsDecorator<L, SmagorinskySgs>` | `DeviceSmagorinskyParams` | `Cs` | —（见 §9.1） |

### TRT 参数说明

[trt.hpp](../include/OpenCAL/dynamics/relaxation/trt.hpp#L98) 的实际成员是 `omega_plus_` 和 `omega_minus_`：

```cpp
struct DeviceTrtParams {
    real_t omega_plus;   // = 1/tau_plus，与 lambda 无关
    real_t omega_minus;  // = (lambda/(tau_plus-0.5) + 0.5)⁻¹，由 host 端预计算
};
// kernel 内直接使用 omega_plus / omega_minus 进行 relax，不需要 lambda
```

`opp[i]` 数组是 `constexpr`，通过 `Lattice::opp[i]` 在 kernel 中编译期访问，不需要上传到 device。

### MRT 参数说明

[mrt.hpp](../include/OpenCAL/dynamics/relaxation/mrt.hpp#L92) 的 `s_[Lattice::Q]` 是运行时数组，构造时从 `omega` 计算：

```cpp
struct DeviceMrtParams {
    real_t s[27];  // 最大 Q=27，实际使用前 Lattice::Q 个元素
    // M 变换矩阵本身是 constexpr（MomentTransform<L>），不需要上传
};
```

---

## 9. 非 BGK 碰撞模型的 GPU 移植策略

### 9.1 模型分类与实现路径

碰撞模型根据 device 端复杂度分为三组，采用不同策略：

#### 第一组：TRT、Cumulant、Regularized — 与 BGK 共享 kernel 模板

这些模型的 `relax()` 方法与 BGK 具有相同的 GATHER 阶段（纯加法，每方向读一次）。不同之处仅在于 COLLAPSE 阶段的 `relax_op` 逻辑。使用 **kernel 模板 + relax_op 函数对象** 模式：

```cpp
template <typename L, typename RelaxOp>
__global__ void launch_generic_collision_kernel(
    const real_t* d_pdfs, real_t* d_macro, const real_t* d_force,
    const Index* d_params,    // 指向 model-specific POD（如 DeviceTrtParams）
    uint64_t* d_global_err_mask, Index N, int parity)
{
    // GATHER 阶段：与 BGK 完全相同（纯加法，SoA 合并访问）
    // ...

    // COLLAPSE 阶段：调用具体模型的 relax
    auto f_out = relax_op.relax(f_in, rho, u, d_params);
    // ...
}
```

`RelaxOp` 为每个模型定义设备端 `__device__ relax()` 方法。此策略覆盖：TRT、Cumulant、Regularized、MRT。

#### 第二组：MRT — 需要额外 M 矩阵，但仍在同一模板内

MRT 的独特性在于 COLLAPSE 阶段：矩变换 `m = M · f_in`、松弛 `m[k] -= s[k] * (m[k] - m_eq[k])`、逆矩变换 `f_out = M⁻¹ · m`。`MomentTransform<L>` 是 `constexpr` 矩阵，但在 GPU kernel 内需要显式声明为 `__device__` 可访问。

需要将 `MomentTransform<L>` 的访问函数标记为 `__host__ __device__`（现有代码中它们是纯 `constexpr`，天然兼容），同时将 `s[Q]` 通过 `DeviceMrtParams` 上传。

#### 第三组：SGS 装饰器 — 需要独立 kernel 模板

SGS 模型（Smagorinsky、WALE）的 `relax()` 在每个节点执行 `Tensor2` 运算计算非平衡应力、调用 `compute_nu_t(S)` 获得局部涡粘系数、最终计算每节点不同的 `omega_eff`。这要求：

1. `Tensor2<D, real_t>` 的所有运算标记为 `__host__ __device__`
2. `compute_nu_t` 声明为 `__host__ __device__`
3. 独立的 kernel 模板 `launch_sgs_collision_kernel<L, SgsModelDevice>`（GATHER 相同，COLLAPSE 完全不同）

```cpp
// ── SGS Smagorinsky device 端 relax ──
template <typename L>
struct DeviceSmagorinskyRelax {
    real_t Cs;

    template <typename D>
    __device__
    std::array<real_t, L::Q> relax(
        const std::array<real_t, L::Q>& f_in, real_t rho,
        const Vector<real_t, D>& u, const real_t*) const
    {
        // 1. 计算非平衡应力张量 Pi（各向异性部分）
        Tensor2<D, real_t> Pi;
        for (int i = 0; i < L::Q; ++i) {
            Vector<real_t, D> c_i = L::c[i];
            real_t feq = compute_feq<L>(i, rho, u);
            Pi.outer_add(c_i, c_i, f_in[i] - feq);
        }

        // 2. 应变率张量 S = Pi * scale
        real_t scale = 1.0 / (2.0 * rho * L::cs_sq);
        Tensor2<D, real_t> S = Pi * scale;

        // 3. 涡粘系数 nu_t = (Cs·Δ)² · |S|
        real_t S_mag = S.norm();
        real_t nu_t = Cs * Cs * S_mag;  // Cs 已吸收 Δx

        // 4. 有效 omega_eff = 1 / (3*(nu0+nu_t) + 0.5)
        real_t tau_eff = 3.0 * (tau0 + nu_t) + 0.5;
        real_t omega_eff = 1.0 / tau_eff;

        // 5. BGK relax with omega_eff
        std::array<real_t, L::Q> f_out;
        for (int i = 0; i < L::Q; ++i) {
            real_t feq = compute_feq<L>(i, rho, u);
            f_out[i] = f_in[i] - omega_eff * (f_in[i] - feq);
        }
        return f_out;
    }
};
```

### 9.2 各模型所需的 device 端常量总结

| 模型 | device 端 POD | 额外 device 端常量（`__constant__` 或 kernel 参数） | 需要 `__device__` 标记的函数 |
|------|-------------|--------------------------------------------------|---------------------------|
| BGK | `omega`, `tau`, `body_force` | `d_gather_offsets_[L]` | 无额外 |
| TRT | `omega_plus`, `omega_minus` | 同 BGK | 无额外（`opp[i]` 是 `constexpr`） |
| MRT | `s[Q]` | 同 BGK + `M` 矩阵（`constexpr`，`MomentTransform<L>` 已有） | `moment_transform()` 需验证 `__host__ __device__` |
| Cumulant | `omega` | 同 BGK | `cumulant_transform()` 需验证 |
| Regularized | `omega` | 同 BGK | `compute_Pi()` 需验证 |
| Pseudopotential | `G`, `wall_psi`, `gravity`, `gravity_dir`, `DeviceBgkParams` | 同 BGK | `eos.psi()` → `__device__` |
| SGS Smagorinsky | `Cs` | 同 BGK | `Tensor2::outer_add`, `Tensor2::norm`, `compute_nu_t` → `__device__` |
| SGS WALE | `Cw` | 同 BGK | 同 Smagorinsky + `WaleSgs::compute_nu_t` → `__device__` |

### 9.3 实施分期

| 阶段 | 模型 | 理由 |
|------|------|------|
| **Phase 1** | BGK | 基础 kernel 模板验证；双流 halo 验证 |
| **Phase 2** | TRT, MRT, Regularized, Cumulant | GATHER 阶段与 BGK 完全相同，复用 `launch_generic_collision_kernel<L, RelaxOp>` |
| **Phase 3** | Pseudopotential (Shan-Chen) | 新增 Phase A pre-collision GPU kernel + EOS `__device__` |
| **Phase 4** | SGS (Smagorinsky, WALE) | `Tensor2` + `compute_nu_t` `__device__` 化；独立 kernel 模板 |

---

## 10. 完整时间步数据流

```mermaid
sequenceDiagram
    participant S as Scheduler (CPU)
    participant CS as compute_stream
    participant HS as halo_stream
    participant C as compi (MPI)

    S->>CS: 🔹 Clear ForceView (memset kernel)
    S->>CS: 🔵 Phase A: SC pre-collision kernel

    S->>S: 🟢 Phase B1: Boundaries (CPU)

    S->>CS: 📡 Halo Pack kernel
    S->>CS: cudaEventRecord(pack_done)
    S->>HS: cudaStreamWaitEvent(pack_done)

    par Overlap: Inner Collision (CS) ⟷ Halo (HS + MPI)
        S->>CS: 🟡 Phase B2: Inner Collision kernel
        Note over CS: 纯加法, 零分支, 完美 GPU warp
        HS-->>HS: cudaMemcpyPeerAsync (GPU P2P)
        HS-->>HS: D2H → cudaLaunchHostFunc → compi
        C-->>C: MPI 数据传输进行中...
    end

    S->>C: WaitAll (compi, mutex 保护)
    S->>HS: H2D + Halo Unpack kernel
    S->>HS: cudaStreamSynchronize(halo_stream)

    S->>CS: 🟠 Phase B3: Outer Collision (安全路径)
    S->>CS: 🔴 Phase C: Post-collision

    S->>CS: 🛡️ err_mask D2H copy (~8 bytes per GPU)
    Note over S: 非零 → CrashDump + MPI_Abort

    S->>S: ⏭️ parity flip
    S->>S: 📊 Observer (D2H copy macro, 每 ~100 步)
```

---

## 11. 平台抽象预留

当前仅实现 CUDA 路径。`gpu_hip.hpp` 占位文件表明已有 AMD GPU 预期。**不在当前阶段引入过早平台宏抽象**（避免推测性工程）。待 CUDA 路径实现并稳定后，在实现 HIP 路径时提取共性：

```cpp
// 未来方向（不在当前阶段实现）：
#if defined(OPENCAL_ENABLE_CUDA)
  using GpuStream = cudaStream_t;
  #define GPU_MALLOC  cudaMalloc
  #define GPU_FREE    cudaFree
  // ...
#elif defined(OPENCAL_ENABLE_HIP)
  using GpuStream = hipStream_t;
  // ...
#endif
```

---

## 12. 实现文件规划

```
include/OpenCAL/
├── backend/
│   ├── gpu_memory.hpp          # ① DeviceFieldStorage + __constant__ offsets 声明
│   ├── gpu_executor.hpp        # stream pool, kernel launch helpers
│   ├── gpu_sweep.hpp           # ② GpuCollisionSweep (运行期 GPU 数量)
│   └── gpu_dynamics.hpp        # ④ IDeviceSyncable + DeviceXxxParams POD 清单
│
├── communication/
│   ├── distributed_topology.hpp # ③ 多节点 + 多 GPU 拓扑 (替换现有空壳)
│   ├── halo_pack.hpp           # GPU kernel 声明: 打包 face → send_buf
│   └── halo_exchange.hpp       # 双流编排 (使用 compi, mutex 保护, 替换现有空壳)

src/
├── backend/
│   ├── gpu_memory.cu
│   ├── gpu_collision.cu         # launch_generic_collision_kernel<L, RelaxOp> + BGK
│   ├── gpu_collision_inst.cu    # 显式模板实例化 (D2Q9, D2Q5, D3Q19, D3Q27 × BGK/TRT/MRT/...)
│   ├── gpu_sgs_collision.cu     # launch_sgs_collision_kernel<L, SgsModel> (独立模板)
│   ├── gpu_boundary.cu          # BounceBack / Periodic GPU kernel
│   └── gpu_halo.cu              # 打包/解包 kernel
│
└── communication/
    └── distributed_topology.cpp  # 拓扑构建 (使用 compi topology API)

contrib/
└── compi/                        # ★ git submodule, MPI 传输层
```

---

## 13. 构建系统设计

```cmake
option(OPENCAL_ENABLE_CUDA "Enable CUDA GPU backend" OFF)
option(OPENCAL_ENABLE_MPI  "Enable MPI support via compi" OFF)

if(OPENCAL_ENABLE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_ARCHITECTURES "70;75;80;86;89;90" CACHE STRING "CUDA architectures")

    add_library(OpenCAL_Cuda STATIC
        src/backend/gpu_memory.cu
        src/backend/gpu_collision.cu
        src/backend/gpu_collision_inst.cu
        src/backend/gpu_sgs_collision.cu
        src/backend/gpu_boundary.cu
        src/backend/gpu_halo.cu
    )
    target_include_directories(OpenCAL_Cuda PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    target_link_libraries(OpenCAL_Cuda PUBLIC
        OpenCAL++
        CUDA::cudart
    )
    # 不链接 CUDA::cublas — MRT 矩阵和 SGS 张量运算直接在寄存器/共享内存中完成
    target_compile_definitions(OpenCAL_Cuda PUBLIC OPENCAL_ENABLE_CUDA)
endif()

if(OPENCAL_ENABLE_MPI)
    set(COMPI_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    add_subdirectory(contrib/compi EXCLUDE_FROM_ALL)
    # PRIVATE — 防止 MPI 依赖泄漏到下游用户
    target_link_libraries(OpenCAL++ PRIVATE compi)
    target_compile_definitions(OpenCAL++ PUBLIC OPENCAL_ENABLE_MPI)
    message(STATUS "MPI support: ENABLED (via compi)")
else()
    message(STATUS "MPI support: DISABLED")
endif()
```

### CUDA C++17 与主体 C++23 的边界管理

- **`.cu` 文件**：以 C++17 编译（`CMAKE_CUDA_STANDARD 17`），兼容 nvcc
- **host 端 C++23 代码**：通过 `.cuh` 头文件声明 kernel 模板 + `.cu` 显式模板实例化连接

```cpp
// ── gpu_collision.cuh (host 和 device 均可包含) ──
template <typename L, typename RelaxOp>
__global__ void launch_generic_collision_kernel(
    const real_t* d_pdfs, real_t* d_macro, const real_t* d_force,
    const void* d_params, uint64_t* d_global_err_mask, Index N, int parity);

// ── gpu_collision_inst.cu (仅 .cu 编译, C++17) ──
// 显式模板实例化 — 所有需要的格子 × 碰撞组合
template __global__ void launch_generic_collision_kernel<
    core::lattice::D2Q9, DeviceBgkRelax<core::lattice::D2Q9>>(...);
template __global__ void launch_generic_collision_kernel<
    core::lattice::D3Q19, DeviceBgkRelax<core::lattice::D3Q19>>(...);
// ...
```

---

## 14. 风险与缓解

| 风险 | 等级 | 缓解 |
|------|------|------|
| **虚函数在 GPU kernel 中不可用** | 🔴 阻塞 | `compile()` 时 `dispatch_by_lattice` 恢复编译期类型；kernel 内零虚函数 |
| **CUDA nvcc 不支持 C++23** | 🟡 中等 | `.cu` 用 C++17；host C++23 通过 `.cuh` + 显式实例化连接 |
| **多 GPU cudaMemcpyPeer 饱和 PCIe** | 🟡 中等 | 优先 CUDA IPC 映射，kernel 内直接读写远端 GPU 显存 |
| **`compi` 不接受 device pointer** | 🟡 中等 | 跨节点：halo_stream D2H → `cudaLaunchHostFunc` → compi；同节点 GPU P2P 绕过 MPI |
| **cudaLaunchHostFunc 后台线程数据竞争** | 🟡 中等 | `std::mutex` + `swap` 保护 `pending_sends_`（§7） |
| **DeviceDynamics 参数过期** | 🟡 中等 | `IDeviceSyncable` 混入接口 + `dynamic_cast` 缓存（§8） |
| **SGS 模型 `Tensor2` 运算 `__device__` 化** | 🟡 中等 | 现有 `Tensor2` 运算需逐一标记 `__host__ __device__`；Phase 4 独立实现（§9） |
| **HIP/ROCm 扩展** | 🟢 低 | 预留意图，先完整实现 CUDA 路径后再抽象 |

---

## 15. 与现有文档的关系

| 文档 | 内容 | 关系 |
|------|------|------|
| [framework_design.md](framework_design.md) | 12 个模块的架构设计 | 本方案新增 `communication/` 的 GPU 实现 + `backend/` 的 CUDA 特化，替换现有占位空壳 |
| [component_centric_architecture.md](component_centric_architecture.md) | 分布中心化架构 | `UntypedSimulationAssembly` + `dispatch_by_lattice` 是本方案的基石 |
| [theory_manual/07_Execution_Pipeline.md](theory_manual/07_Execution_Pipeline.md) | 执行管线与数据流 | 本方案新增 GPU 化三阶段调度和双流 halo 重叠时序 |
| [theory_manual/03_Collision_Streaming.md](theory_manual/03_Collision_Streaming.md) | 碰撞与迁移 | GPU 版 `gather_then_collapse` 是直接映射 |
