# OpenCAL++ 多节点 CPU-MPI 并行计算方案
 
> 状态: 已完成 (并行文件 I/O、观测器全局归约与检查点重启逻辑均已成功实现并通过单元测试 — 2026-06-16)
> 目标: 基于现有 BlockForest 基础设施实现纯 CPU 的多节点 block 级 MPI 域分解并行
> 前置条件: 单节点 CpuOmp 已验证通过 (cavity_2d, cylinder_3d_wale_cpu)
> 关联文档:
>   - [GPU Backend Design](gpu_backend_design.md) — GPU 多节点架构 (可复用通信模式)
>   - [cylinder3d_re3900_plan.md](cylinder3d_re3900_plan.md) — 目标验证案例

---

## 目录

1. [架构概览](#一架构概览)
2. [BlockForest 域分解](#二blockforest-域分解)
3. [Halo 交换](#三halo-交换)
4. [通信抽象层](#四通信抽象层)
5. [管道集成](#五管道集成)
6. [并行 I/O 与观测器](#六并行-io-与观测器)
7. [检查点与重启](#七检查点与重启)
8. [实现阶段与任务分解](#八实现阶段与任务分解)
9. [性能模型](#九性能模型)
10. [测试与验证策略](#十测试与验证策略)
11. [AMR 迁移路径](#十一amr-迁移路径)

---

## 一、架构概览

### 1.1 设计决策：基于 BlockForest 而非 Cartesian

本方案使用框架已有的 **block 级分解** (`BlockDomain` + `BlockForest`)，而非 MPI Cartesian communicator。原因：

| | Cartesian 分解 | Block 分解 |
|---|---|---|
| 邻居表达 | `MPI_Cart_shift` 隐式 6 面 | `BlockForest::adjacency_` 显式 velocity-direction 邻接 |
| 多维分解 | 固定均匀切分 | 任意 block 大小和分布 |
| AMR 支持 | 不可能 | 天然 (八叉树已预留) |
| 每 rank 多 block | 不支持 | 支持 |
| 与现有代码关系 | 新增平行抽象 | 复用已有 `BlockDomain/BlockForest/CacheBlockMapper` |

已有基础设施：

```
domain::
    BlockDomain        ✅ 矩形块: block_id, Nx,Ny,Nz, halo_radius, inner range
    BlockForest        ✅ 块集合 + velocity-direction 邻接表 + 八叉树
    CacheBlockMapper   ✅ Morton Z-order 重排, cache-blocked 遍历

communication::
    DistributedTopology ❌ 将被废弃 (Cartesian face map, 与 BlockForest 冗余)
    GpuHaloExchange     ⏸️  GPU 专用, 暂时保留
    Decomposition       ⏸️  stub, 将被 BlockForest 生成逻辑替代
```

### 1.2 新增组件

```
opencal::domain::
    BlockForest (瘦身)        ✏️ 纯数据容器: blocks_, adjacency_, 八叉树
    DomainDecomposer           🆕 从全局网格生成 blocks + adjacency_

opencal::decomposition::
    ILoadBalancer              🆕 blocks → ranks 映射接口
    ├── GreedyBalancer         🆕 按权重降序 + 贪婪分配
    ├── MortonBalancer         🆕 空间填充曲线排序 + 连续切分 (空间局部性)
    └── MetisBalancer          🔵 图划分最小边切割 (Phase 4+, 依赖 libmetis)
    HaloTopologyBuilder        🆕 分析 BlockForest → MpiBlockInfo 列表

opencal::communication::
    MpiHaloExchange            🆕 基于 BlockForest 的 CPU halo 交换
    IHaloTransport             🆕 通信抽象 (MPI / 共享内存)
    ├── MpiTransport           🆕 跨节点 MPI send/recv
    ├── IntraNodeTransport     🆕 同节点共享内存 (MPI-3 RMA)
    └── IntraRankTransport     🆕 同 rank 多 block 直接指针
    HaloPackStrategy           🆕 Pack 策略多态
    ├── FullPdfPack            🆕 全 PDF 传输 (保守, 默认)
    └── MacroscopicPack        🆕 仅传 ρ,u (通信量缩减 5-7×)
    IGridTransferOperator      🆕 AMR 插值接口 (接口预留, 远期实现)
    ├── LinearProlongation     (远期)
    └── LinearRestriction      (远期)

opencal::pipeline::
    LocalDomain                🆕 每 rank 的 block 聚合层 (接口预留 Phase 1)
    Scheduler                  ✅ 已有, halo 回调已预留
```

**设计原则**：`BlockForest` 瘦身为纯数据结构（SRP），生成/分配/分析职责拆分为独立类。`IGridTransferOperator` 将 AMR 插值从通信层解耦。

### 1.3 与 Scheduler 的集成点

```
Scheduler::execute_step():
  Phase A:  Pre-collision
  Phase B1: Boundaries
           ┌─ halo_begin_(parity) ─┐
           │  pack + Isend/Irecv   │
  Phase B2: Inner collision        │ ← 通信与计算重叠
           │  MPI_Waitall          │
           │  unpack ghost         │
           └─ halo_end_() ─────────┘
  Phase B3: Outer collision  (使用更新后的 halo)
  Phase C:  Post-collision
  Stability check → MPI_Allreduce
  Periodic observers
```

**关键设计**：halo 交换位于 B1 之后、B2 之前。B2 执行内部节点碰撞期间，MPI 在后台传输数据。当 B2 完成时 halo 已就绪，B3 直接使用。

---

## 二、BlockForest 域分解

### 2.1 Block 模型

每个 block 是一个独立的矩形子域，拥有自己的网格、存储和 IndexLists：

```
全局网格: 301 × 121 × 65 (D3Q27, WALE LES)
Block 网格: Bx × By × Bz = 4 × 1 × 1 (1D 分解, 4 blocks)

Block 0             Block 1             Block 2             Block 3
┌────────────────┬──┬──────────────┬──┬──────────────┬──┬────────────────┐
│  inner (76×…  │gh│  inner (75×… │gh│  inner (75×… │gh│  inner (75×…   │
│  = 597K nodes) │os│  = 590K)    │os│  = 590K)    │os│  = 590K)       │
│                │t │             │t │             │t │                │
└────────────────┴──┴──────────────┴──┴──────────────┴──┴────────────────┘
      ← halo →           ← halo →          ← halo →          ← halo →

Block 0: offset_x=0,  inner [1..76],  halo: ix=77 (ghost)
Block 1: offset_x=76, inner [1..75],  halo: ix=0 (ghost), ix=76 (ghost)
Block 2: offset_x=151,inner [1..75],  halo: ix=0 (ghost), ix=76 (ghost)
Block 3: offset_x=226,inner [1..75],  halo: ix=0 (ghost)
```

### 2.2 域分解组件（SRP 拆分）

`BlockForest` 瘦身为**纯数据容器**——只存储 blocks、邻接表和八叉树关系。网格生成、负载均衡、halo 分析分别由独立类负责：

```cpp
// ── BlockForest: 纯数据, 不包含生成/分配/分析逻辑 ──
class BlockForest {
public:
    void add_block(std::shared_ptr<BlockDomain> block);
    void set_neighbor(core::Index block_id, int lattice_dir, core::Index neighbor_id);
    void set_parent(core::Index child_id, core::Index parent_id);

    const std::vector<std::shared_ptr<BlockDomain>>& blocks() const;
    core::Index get_neighbor_block(core::Index block_id, int lattice_dir) const;
    core::Index parent(core::Index child_id) const;
    const std::vector<core::Index>& children(core::Index parent_id) const;
    size_t num_blocks() const;

private:
    std::vector<std::shared_ptr<BlockDomain>> blocks_;
    std::map<std::pair<core::Index, int>, core::Index> adjacency_;
    std::unordered_map<core::Index, core::Index> parent_;
    std::unordered_map<core::Index, std::vector<core::Index>> children_;
};

// ── DomainDecomposer: 从全局网格规格生成 BlockForest ──
struct BlockDecompositionSpec {
    std::array<int, 3> blocks;       // Bx × By × Bz block 网格
    core::Index halo_radius = 1;
};

class DomainDecomposer {
public:
    /// 从全局网格生成均匀 block 集合 + 完整 adjacency_
    static BlockForest generate_uniform(
        core::Index global_Nx, core::Index global_Ny, core::Index global_Nz,
        const BlockDecompositionSpec& spec);
};

// ── ILoadBalancer: blocks → ranks 映射策略 ──
class ILoadBalancer {
public:
    virtual ~ILoadBalancer() = default;
    /// @return rank_to_blocks[rank] = {block_ids...}
    virtual std::vector<std::vector<core::Index>> assign(
        const BlockForest& forest, int mpi_size,
        const domain::FlagField* flag_field = nullptr) const = 0;
};

// ── HaloTopologyBuilder: 分析邻接表 → 通信元数据 ──
class HaloTopologyBuilder {
public:
    /// 遍历 BlockForest::adjacency_, 为每个跨 rank 邻接构建 DirectionalHalo
    static std::vector<MpiBlockInfo> build(
        const BlockForest& forest,
        const std::vector<std::vector<core::Index>>& rank_to_blocks);
};
```

**generate_uniform() 逻辑**：

```
输入: global_Nx=301, Ny=121, Nz=65, blocks=[4,1,1]
输出: BlockForest (4 个 BlockDomain + 完整 adjacency_)

1. 计算每个 block 的内部网格尺寸:
   Block 0: inner_Nx = 301/4 + (0 < 301%4 ? 1 : 0) = 76
   Block 1: inner_Nx = 75 + (1 < 1 ? 1 : 0) = 75
   Block 2: 75, Block 3: 75

2. 创建 BlockDomain (local_Nx = inner_Nx + 2*halo):
   Block 0: Nx=78, global_offset_x=0
   Block 1: Nx=77, global_offset_x=76
   Block 2: Nx=77, global_offset_x=151
   Block 3: Nx=77, global_offset_x=226

3. 填充 adjacency_:
   // 对 D3Q27, c[1]=(1,0,0) 是 +X 方向
   forest.set_neighbor(0, lattice_dir_of(+1,0,0), 1);
   forest.set_neighbor(1, lattice_dir_of(-1,0,0), 0);
   forest.set_neighbor(1, lattice_dir_of(+1,0,0), 2);
   ...
   // domain boundary: 无邻居方向保持默认 -1
```

### 2.3 负载均衡策略

#### GreedyBalancer（简单, 默认）

按权重降序 + 贪婪分配。适合 block 数量少 (< 20) 的场景：

```cpp
class GreedyBalancer : public ILoadBalancer {
    std::vector<std::vector<core::Index>> assign(
        const BlockForest& forest, int mpi_size,
        const domain::FlagField* flag_field) const override
    {
        // 1. 计算每个 block 的流体节点权重
        // 2. 按权重降序排序 (大块优先)
        // 3. 每次将下一个块分配给当前总权重最小的 rank
    }
};
```

**局限性**：完全无视空间局部性。两个空间相邻的 block 可能被分到不同 rank → 通信面增加。

#### MortonBalancer（推荐, 空间感知）

按 Morton code 排序 → 连续切分。保证同一 rank 的 blocks 在空间上聚集，最小化通信面：

```cpp
class MortonBalancer : public ILoadBalancer {
    std::vector<std::vector<core::Index>> assign(
        const BlockForest& forest, int mpi_size,
        const domain::FlagField* flag_field) const override
    {
        // 1. 计算每个 block 的 Morton code
        //    (使用 block 的 global_offset 缩放为整数坐标)
        // 2. 按 Morton code 排序 → 空间局部性
        // 3. 计算每个 rank 的目标权重 = total_weight / mpi_size
        // 4. 沿 Morton 曲线连续切分, 使每份权重接近目标
        //
        // 结果: 相邻 block 大概率被分到同一 rank
        //       通信面数接近理论最小值
    }
};
```

**Morton 编码复用**：`CacheBlockMapper::morton3()` 已有完整实现。

#### MetisBalancer（远期, 最小边切割）

METIS 将分区问题建模为**图划分**——以 blocks 为顶点，邻接关系为边，直接以最小化边切割（通信量）为目标求解。与 Morton 的 SFC 间接空间近似不同，METIS 精确建模通信代价：

```cpp
class MetisBalancer : public ILoadBalancer {
    std::vector<std::vector<core::Index>> assign(
        const BlockForest& forest, int mpi_size,
        const domain::FlagField* flag_field) const override
    {
        // 1. 从 BlockForest 构建邻接图 G=(V,E)
        //    V = blocks, 每顶点权重 = fluid 节点数
        //    E = 每对相邻 block 之间一条边
        //    边权重 = 面的通信量 (分辨率比 × 面节点数 × Q × sizeof(real_t))
        //
        // 2. 调用 METIS_PartGraphKway:
        //    nparts = mpi_size
        //    objval = 最小化边切割 (总通信量)
        //
        // 3. 返回 rank_to_blocks
    }
};
```

**多级划分流程**（METIS 内部）：

```
原始图 G₀ (200 blocks, 600 edges)
       │ 粗化: 合并相邻顶点, 保留边切割信息
       ▼
粗图 G₁ (100 blocks, 350 edges)
       │ 粗化
       ▼
粗图 G₂ (50 blocks, 180 edges)
       │ 粗化 (直到 < 100 顶点)
       ▼
粗图 Gₖ (30 blocks, 90 edges)
       │ 初始分割: 在粗图上用递归二分法
       ▼
粗图分割
       │ 细化: 逐级还原, 每级用 Kernighan-Lin 在边界上局部优化
       ▼
精细分割 (G₀ 上的最终分配)
```

**METIS vs Morton 的量化差异**：

| 指标 | MortonBalancer | MetisBalancer |
|------|:---:|:---:|
| 优化目标 | 空间邻近性 (proxy) | 边切割最小化 (直接) |
| 均匀网格 (64 blocks, 8 ranks) | 切割 ~12 条边 | 切割 ~10 条边 (差距 < 10%) |
| 30% 随机空洞 | 切割 ~18 条边 | 切割 ~12 条边 (显著优势) |
| AMR 4× 局部细化 | 切割 ~22 条边 | 切割 ~14 条边 (显著优势) |
| 异构通信感知 | 不支持 | 边权重 = 通信量, 自然倾向避免切割高代价边 |
| 分区耗时 (200 blocks) | ~0.1 ms | ~5 ms (含图构建 + METIS) |
| 确定性 | 是 | 否 (默认随机种子, 可固定) |
| 外部依赖 | 无 | `libmetis` (~2 MB, BSD 许可) |
| 代码量 | ~50 行 | ~200 行 (图构建 + METIS 调用) |

**METIS 的独特能力——异构通信代价建模**：

当集群中存在混合互连（如 InfiniBand + 1GbE）时，METIS 可以利用边权重区分通信代价：

```
图构建:
  block A 和 block B 之间的边:
    基础通信量 = Ny × Nz × (D+1) × sizeof(real_t) = 7,865 × 4 × 8 = 252 KB

    如果 A 和 B 被分配到:
      - 同一 InfiniBand 交换机下的两个节点 → 边权重 = 252 (低)
      - 跨交换机 (经过 spine) → 边权重 = 252 × 2 = 504 (中)
      - 1GbE 连接的节点 → 边权重 = 252 × 10 = 2,520 (高)

METIS 自然倾向:
  将大通信量的 block 对放在 InfiniBand 连接的节点上
  将小通信量的 block 对放在 1GbE 连接的节点上
```

Morton 无法感知这种差异——它只能按空间坐标排序，不知道互连拓扑。

#### 选择指南

| 场景 | 推荐 | 理由 |
|------|------|------|
| 均匀网格, blocks ≈ ranks | GreedyBalancer | Morton/Greedy 此时无差异 |
| 均匀网格, blocks ≫ ranks | MortonBalancer | 快速, 无外部依赖, 空间局部性好 |
| 复杂几何 (多孔介质) | MortonBalancer | 流体占比低时 Morton 仍有效 |
| AMR, < 200 blocks | MortonBalancer | 规则细化场景下 Morton 差距不大 |
| AMR, ≥ 200 blocks, 非均匀细化 | **MetisBalancer** | 空洞和跨分辨率面导致 Morton 退化 |
| 异构互连拓扑 (IB + 1GbE) | **MetisBalancer** | 唯一边权重感知能力 |
| 调试/确定性复现 | MortonBalancer | 确定性输出, METIS 随机种子可控但默认非确定性 |

### 2.4 MpiBlockInfo — Block 的 MPI 视图

```cpp
// 每个 block 的 MPI 通信元数据 (不修改 BlockDomain 本身)

struct MpiBlockInfo {
    core::Index block_id;
    int owner_rank;

    // ── 全局位置 ──
    core::Index global_offset_x, global_offset_y, global_offset_z;
    core::Index local_Nx, local_Ny, local_Nz;
    core::Index halo_radius;

    // ── 通信 halo: 按 lattice velocity direction 组织 ──
    struct DirectionalHalo {
        int direction;               // lattice velocity index (0..Q-1)
        int neighbor_block = -1;     // -1 = 域边界
        int neighbor_rank  = -1;     // -1 = 同 rank
        core::Index resolution_ratio = 1;  // AMR: neighbor_res / my_res

        // 显式索引 (通用, 支持非规则面)
        std::vector<core::Index> send_nodes;
        std::vector<core::Index> recv_nodes;

        // 可选: 规则面描述 (当 fluid 占比 > 99% 时自动启用)
        // pack/unpack 可走 stride 路径, 避免显式索引遍历
        bool is_regular_face = false;
        struct RegularFace {
            core::Index start_idx;     // 面起始节点
            core::Index stride_i;      // 第一遍历方向步长
            core::Index stride_j;      // 第二遍历方向步长
            core::Index count_i;       // 第一方向节点数
            core::Index count_j;       // 第二方向节点数
        } regular_face;
    };

    // 只存储需要通信的方向 (同 rank 邻接且共享内存的不需要 MPI)
    std::unordered_map<int, DirectionalHalo> communication_halos;
};
```

### 2.5 Halo 节点识别

与 Cartesian face map 不同，这里按 **velocity direction** 识别面节点：

```cpp
// 为每个 block 构建 communication_halos
void BlockForest::build_communication_halos(
    const std::vector<std::vector<core::Index>>& rank_blocks,
    std::vector<MpiBlockInfo>& out) const
{
    // 建立 block_id → owner_rank 映射
    std::unordered_map<core::Index, int> block_to_rank;
    for (int r = 0; r < (int)rank_blocks.size(); ++r)
        for (auto bid : rank_blocks[r])
            block_to_rank[bid] = r;

    for (auto& b : blocks_) {
        MpiBlockInfo info;
        info.block_id = b->block_id();
        info.owner_rank = block_to_rank.at(b->block_id());
        info.local_Nx = b->nx();
        info.local_Ny = b->ny();
        info.local_Nz = b->nz();
        info.halo_radius = b->halo_radius();

        // 遍历所有 lattice 方向
        int Q = 27;  // 或从 BlockForest 元数据获取
        for (int dir = 0; dir < Q; ++dir) {
            core::Index neighbor = get_neighbor_block(info.block_id, dir);
            if (neighbor == (core::Index)-1) continue;  // 域边界

            int nbr_rank = block_to_rank.at(neighbor);
            MpiBlockInfo::DirectionalHalo halo;
            halo.direction = dir;
            halo.neighbor_block = neighbor;
            halo.neighbor_rank = nbr_rank;

            // 识别此方向上的面节点
            identify_face_nodes(*b, dir, halo.send_nodes, halo.recv_nodes);

            // 同 rank: 暂存但不走 MPI (由 IntraRankTransport 处理)
            // 跨 rank: 加入 communication_halos
            if (nbr_rank != info.owner_rank) {
                info.communication_halos[dir] = std::move(halo);
            }
        }

        out.push_back(std::move(info));
    }
}
```

---

## 三、Halo 交换

### 3.1 MpiHaloExchange

```cpp
// include/OpenCAL/communication/mpi_halo_exchange.hpp

namespace opencal::communication {

class MpiHaloExchange {
public:
    /// @param block_infos  本 rank 持有的所有 block 的 MPI 元数据
    /// @param sim          模拟装配体 (访问 PDF 等数据)
    /// @param transport    通信后端 (MPI / intra-node SHM)
    void init(std::vector<MpiBlockInfo> block_infos,
              SimulationAssembly& sim,
              std::unique_ptr<IHaloTransport> transport,
              std::unique_ptr<HaloPackStrategy> pack_strategy);

    /// Scheduler 回调: 开始 halo 交换
    void begin(int parity);

    /// Scheduler 回调: 完成 halo 交换
    void end();

private:
    // 每个通信条目的缓冲区
    struct HaloBuffer {
        int target_rank;
        int tag;
        std::vector<core::real_t> send_buf;
        std::vector<core::real_t> recv_buf;
        MPI_Request send_req;
        MPI_Request recv_req;
    };

    std::vector<MpiBlockInfo> block_infos_;
    SimulationAssembly* sim_ = nullptr;
    std::unique_ptr<IHaloTransport> transport_;
    std::unique_ptr<HaloPackStrategy> pack_strategy_;
    std::vector<HaloBuffer> buffers_;
    int current_parity_ = 0;
};

} // namespace opencal::communication
```

### 3.2 Pack/Unpack 策略

#### 策略 A: FullPdfPack (默认, 保守)

每个面节点发送全部 Q 个 PDF 分量，接收方直接写入 ghost 层：

```cpp
// FullPdfPack: 直接传输全部分布
// 通信量 = Q × N_face × sizeof(real_t)
// 接收方无需额外计算

template <typename Lattice>
void pack_full_pdf(
    const domain::PdfView<Lattice>& pdfs,
    const std::vector<core::Index>& send_nodes,
    core::real_t* send_buf, int parity)
{
    constexpr int Q = Lattice::Q;
    const core::Index N = send_nodes.size();
    #pragma omp parallel for collapse(2)
    for (int q = 0; q < Q; ++q)
        for (core::Index i = 0; i < N; ++i)
            send_buf[q * N + i] = pdfs.f(send_nodes[i], q, parity);
}
```

#### 策略 B: MacroscopicPack (推荐)

仅发送 ρ + u (D+1 个标量)，接收方本地重建 f = f_eq + f_neq：

```cpp
// MacroscopicPack: 传输宏观量, 接收方本地重建
// 通信量 = (D+1) × N_face × sizeof(real_t)
// 缩减比: D3Q27 → 6.75×, D3Q19 → 5.3×

template <typename Lattice>
void pack_macroscopic(
    const domain::PdfView<Lattice>& pdfs,
    const domain::MacroView& macro,
    const std::vector<core::Index>& send_nodes,
    core::real_t* send_buf, int parity)
{
    constexpr int D = Lattice::D;
    const core::Index N = send_nodes.size();
    // 对每个面节点: 先计算 ρ,u, 再写入发送缓冲区
    #pragma omp parallel for
    for (core::Index i = 0; i < N; ++i) {
        core::Index idx = send_nodes[i];
        send_buf[0 * N + i] = macro.rho(idx);        // ρ
        for (int d = 0; d < D; ++d)
            send_buf[(1 + d) * N + i] = macro.velocity_component(idx, d);
    }
}

template <typename Lattice>
void unpack_macroscopic(
    domain::PdfView<Lattice>& pdfs,
    domain::MacroView& macro,
    const std::vector<core::Index>& recv_nodes,
    const core::real_t* recv_buf,
    int parity)
{
    constexpr int Q = Lattice::Q;
    constexpr int D = Lattice::D;
    const core::Index N = recv_nodes.size();

    #pragma omp parallel for
    for (core::Index i = 0; i < N; ++i) {
        core::Index idx = recv_nodes[i];
        core::real_t rho = recv_buf[0 * N + i];
        core::Vector<core::real_t, D> u;
        for (int d = 0; d < D; ++d)
            u[d] = recv_buf[(1 + d) * N + i];

        // 本地重建: f[q] = f_eq(rho,u) + f_neq (非平衡部分保持不变)
        // Level 1 (纯平衡态): f[q] = f_eq(rho,u)
        // Level 2 (非平衡外推, 可选): f[q] = f_eq(rho,u) + f_neq_from_local
        for (int q = 0; q < Q; ++q) {
            pdfs.f(idx, q, parity) = compute_feq<Lattice>(q, rho, u);
        }
    }
}
```

### 3.3 begin() / end() 流程

```
begin(parity):
  for each block in this rank:
    for each DirectionalHalo in block.communication_halos:
      1. pack_halo(buffer.send_buf, pdfs, macro, halo.send_nodes, parity)
      2. MPI_Isend(buffer.send_buf, neighbor_rank, tag)
      3. MPI_Irecv(buffer.recv_buf, neighbor_rank, tag)

  // begin() 返回, B2 开始执行, MPI 在后台传输

end():
  1. MPI_Waitall(all_requests)
  2. for each block in this rank:
       for each DirectionalHalo:
         unpack_halo(buffer.recv_buf, pdfs, macro, halo.recv_nodes, parity)
  3. // halo 已就绪, B3 可以安全访问 ghost 层
```

### 3.4 缓冲区大小估算

```
单 block, D3Q27, MacroscopicPack:
  面方向数 ≈ 2-6 (取决于分解维度和 block 位置)
  每面节点数 ≈ Ny×Nz (1D) 或 Nz×Nxblock (2D) 或 Nxblock×Nyblock (3D)
  每节点: (D+1) × 8 = 32 bytes
  总缓冲 ≈ 面数 × 面节点数 × 32 bytes

1D 分解 (4 blocks, Bx=4):
  每 block 2 面 ≈ 2 × 121×65 × 32 = 0.5 MB

2D 分解 (16 blocks, Bx=4, By=4):
  每 block ~4 面 ≈ 4 × 65×75 × 32 = 0.6 MB

3D 分解 (64 blocks, Bx=4, By=4, Bz=4):
  每 block ~6 面 ≈ 6 × 30×30 × 32 = 0.17 MB
```

---

## 四、通信抽象层

### 4.1 IHaloTransport — 统一通信接口

```cpp
// 通信后端抽象: 自动选择最优传输路径

class IHaloTransport {
public:
    virtual ~IHaloTransport() = default;

    /// 异步发送
    virtual void isend(int target_rank, const void* buf, size_t bytes,
                       int tag, void* request) = 0;

    /// 异步接收
    virtual void irecv(int source_rank, void* buf, size_t bytes,
                       int tag, void* request) = 0;

    /// 等待所有请求完成
    virtual void wait_all(std::vector<void*>& requests) = 0;
};
```

### 4.2 三种传输实现

```
┌────────────────────────────┐
│     MpiHaloExchange         │
│                             │
│  neighbor_rank != my_rank ? │
│    ├── 同节点 ?              │
│    │   └── IntraNodeTransport (MPI-3 RMA window, memcpy + barrier)
│    └── 跨节点                │
│        └── MpiTransport      (MPI_Isend / MPI_Irecv)
│                             │
│  neighbor_rank == my_rank ?  │
│    └── IntraRankTransport    (同 rank 多 block, 直接指针访问 ghost)
└────────────────────────────┘
```

**IntraRankTransport** (同 rank 多 block): ghost 层节点和源节点在同一虚拟地址空间 → 直接 memcpy，零延迟。

**IntraNodeTransport** (同节点多 rank): 使用 `MPI_Win_allocate_shared` 创建共享内存窗口，接收方直接 memcpy 发送方的 ghost 数据，然后用 `MPI_Barrier` 同步。

**MpiTransport** (跨节点): 标准 `MPI_Isend`/`MPI_Irecv`。

---

## 五、管道集成

### 5.1 compile() 流程

```
Simulation::compile() 中的完整流程:

1. 预处理 (compute_grid + preprocessing)
   → 确定 global_Nx, global_Ny, global_Nz

2. ═══ MPI: 域分解 (DomainDecomposer) ═══
   BlockForest forest = DomainDecomposer::generate_uniform(
       global_Nx, global_Ny, global_Nz, decomp_spec);
   // forest 是纯数据: blocks + adjacency_ + 八叉树

3. ═══ MPI: 负载均衡 (ILoadBalancer) ═══
   auto balancer = create_balancer(config);  // Greedy / Morton
   auto rank_to_blocks = balancer->assign(forest, mpi_size, flag_field);
   auto my_block_ids  = rank_to_blocks[mpi_rank];

4. ═══ MPI: Halo 拓扑分析 (HaloTopologyBuilder) ═══
   auto all_mpi_infos = HaloTopologyBuilder::build(forest, rank_to_blocks);
   // 过滤出本 rank 的 block
   std::vector<MpiBlockInfo> my_mpi_infos;
   for (auto& info : all_mpi_infos)
       if (info.owner_rank == mpi_rank)
           my_mpi_infos.push_back(std::move(info));

5. ═══ MPI: 创建 LocalDomain (聚合层) ═══
   // Phase 1 (均匀网格, blocks ≈ ranks): 每 block 一个 Assembly
   // 接口预留: LocalDomain 聚合多个 block
   LocalDomain local_domain{mpi_rank, std::move(my_mpi_infos)};

6. ═══ MPI: 装配 SimulationAssembly ═══
   // Phase 1: 每 block 独立装配 (GridSpec, FlagField, IndexLists, Storage)
   // 远期为多 block 聚合

7. 现有: init_fields, dynamics creation, collision sweeps, boundaries...

8. ═══ MPI: 创建 MpiHaloExchange ═══
   auto transport = create_transport(local_domain);
   auto pack_strategy = create_pack_strategy(config);
   auto halo_xchg = std::make_shared<MpiHaloExchange>();
   halo_xchg->init(std::move(local_domain), sim, transport, pack_strategy);

9. ═══ MPI: 注册到 Scheduler ═══
   sim.scheduler->set_halo_exchange(
       [halo_xchg](int p) { halo_xchg->begin(p); },
       [halo_xchg]()     { halo_xchg->end(); });

10. 现有: observers, convergence, dashboard
```

### 5.2 LocalDomain — 每 Rank 的 Block 聚合层

```cpp
// 一个 rank 持有的全部 block 的聚合视图
// Phase 1: 通常 1 个 block (均匀网格, blocks ≈ ranks)
// AMR:    可持有多个 block (不同分辨率的细块)
struct LocalDomain {
    int owner_rank;
    std::vector<MpiBlockInfo> blocks;

    // Phase 1: 每 block 独立 Assembly (简单, 直接)
    std::vector<std::unique_ptr<SimulationAssembly>> per_block_assemblies;

    // 远期: 合并装配 (一个 Scheduler 遍历所有 block)
    // std::unique_ptr<SimulationAssembly> merged_assembly;
    // std::unique_ptr<Scheduler> scheduler;
};
```

**设计决策**：Phase 1 保持每 block 一个 `SimulationAssembly` 的简单映射。当 AMR 引入且 block 数量激增时，`LocalDomain` 接口已预留，可以切换为合并装配模式。

### 5.3 Scheduler 中的稳定性全局归约

每步 `MPI_Allreduce` 会引入全局同步屏障，在大规模并行时破坏 B2 阶段的计算-通信重叠。稳定性归约应**按可配置的间隔执行**，而非每步：

```cpp
// scheduler.cpp execute_step() 末尾:
#ifdef OPENCAL_ENABLE_MPI
    if (mpi_size > 1 && (step % stability_check_interval == 0)) {
        uint64_t global_err = 0;
        MPI_Allreduce(&global_err_mask, &global_err, 1,
                      MPI_UINT64_T, MPI_BOR, MPI_COMM_WORLD);
        global_err_mask = global_err;
    }
#endif
```

默认间隔 100 步——在单步 < 1ms 的开销下，每 100 步一次全局同步完全可接受。

---

## 六、并行 I/O 与观测器

### 6.1 观测器全局归约

| 观测器 | 归约操作 | 写出策略 |
|--------|---------|---------|
| KineticEnergy | `Allreduce(SUM)` | rank 0 写出 |
| Enstrophy | `Allreduce(SUM)` | rank 0 写出 |
| ForceCoefficients | `Allreduce(SUM)` 每个矢量分量 | rank 0 写出 |
| StrouhalNumber | 依赖全局力 | rank 0 写出 |
| TimeAveragedField | 无需 (每 block 独立) | 每 block 写出 `.vti` |
| ConvergenceMonitor | `Allreduce(MAX)` 残差 | rank 0 判断 |

### 6.2 VTI 输出

**Phase 1 (blocks ≤ ranks)**：每个 block 写出独立 `.vti`，rank 0 生成 `.pvti`。在 < 64 个 block 的规模下文件数完全可接受。

**Phase 3+ (blocks ≫ ranks, AMR)**：引入 **per-rank 聚合**——同 rank 的多个 block 拼接为一个 `.vti`（去除 ghost 层重叠），大幅减少文件数：

```cpp
class ParallelVtkWriter {
    // 将同 rank 的所有 block 拼接为单个 .vti
    void write_aggregated(const LocalDomain& domain, int step);
};
```

**远期**：对于数千 rank 的规模，HDF5 (MPI-IO) 是正确方案，但不是当前优先。

```xml
<VTKFile type="PImageData" version="1.0">
  <PImageData WholeExtent="0 300 0 120 0 64" GhostLevel="1"
              Origin="0 0 0" Spacing="0.005 0.005 0.005">
    <Piece Extent="0 77 0 120 0 64"   Source="field_b0.vti"/>
    <Piece Extent="75 152 0 120 0 64" Source="field_b1.vti"/>
    <Piece Extent="150 227 0 120 0 64" Source="field_b2.vti"/>
    <Piece Extent="225 300 0 120 0 64" Source="field_b3.vti"/>
  </PImageData>
</VTKFile>
```

### 6.3 全局归约工具

```cpp
namespace opencal::communication {

// 标量: MPI_Allreduce
core::real_t global_sum(core::real_t local_val);
core::real_t global_max(core::real_t local_val);

// 矢量: 每分量 Allreduce
core::Vector<core::real_t, 3> global_sum_vec(
    const core::Vector<core::real_t, 3>& local);

} // namespace opencal::communication
```

---

## 七、检查点与重启

### 7.1 检查点布局

```
checkpoints/step_010000/
    metadata.yaml          ← 全局: 网格, block 分解, step, parity
    block_0/
        pdf.bin  macro.bin  force.bin  flags.bin
    block_1/
        pdf.bin  macro.bin  force.bin  flags.bin
    ...
```

每个 block 只写出其 inner 节点（不含 ghost 层）。重启时按 metadata 重建 BlockForest 和 MPI 分配，各 rank 加载对应 block。

### 7.2 metadata.yaml

```yaml
step: 10000
parity: 0
global_grid: [301, 121, 65]
decomposition:
  blocks: [4, 1, 1]
  halo_radius: 1
block_assignments:
  rank_0: [0]
  rank_1: [1]
  rank_2: [2]
  rank_3: [3]
```

---

## 八、实现阶段与任务分解

### Phase 1: 域分解基础 (~2.5 天)

| 任务 | 文件 | 行数 | 说明 |
|------|------|:---:|------|
| 1.1 `DomainDecomposer::generate_uniform()` | `src/domain/domain_decomposer.cpp` (新) | ~100 | 从全局网格生成 blocks + adjacency_ |
| 1.2 `GreedyBalancer` | `src/decomposition/greedy_balancer.cpp` (新) | ~50 | 按权重贪婪分配 |
| 1.3 `MortonBalancer` | `src/decomposition/morton_balancer.cpp` (新) | ~80 | Morton 排序 + 连续切分 |
| 1.4 `MetisBalancer` (stub) | `src/decomposition/metis_balancer.cpp` (新) | ~30 | 接口占位, 抛出 "not yet implemented" |
| 1.5 `MpiBlockInfo` + `DirectionalHalo` | `include/OpenCAL/communication/mpi_block_info.hpp` (新) | ~130 | 通信元数据结构 (含 regular_face 可选优化) |
| 1.6 `HaloTopologyBuilder::build()` | `src/communication/halo_topology_builder.cpp` (新) | ~120 | 分析 adjacency_ → MpiBlockInfo 列表 |
| 1.7 `LocalDomain` 结构 | `include/OpenCAL/pipeline/local_domain.hpp` (新) | ~40 | 接口预留 |
| 1.8 单元测试 | `tests/communication/` | ~80 | DomainDecomposer, Balancer, HaloTopologyBuilder |

### Phase 2: Halo 交换核心 (~3 天)

| 任务 | 文件 | 行数 | 说明 |
|------|------|:---:|------|
| 2.1 `IHaloTransport` 接口 | `include/OpenCAL/communication/halo_transport.hpp` (新) | ~35 | 抽象通信接口 + 工厂 |
| 2.2 `MpiTransport` | `src/communication/mpi_transport.cpp` (新) | ~60 | MPI_Isend/Irecv |
| 2.3 `IntraNodeTransport` | `src/communication/intra_node_transport.cpp` (新) | ~80 | MPI-3 RMA |
| 2.4 `IntraRankTransport` | `src/communication/intra_rank_transport.cpp` (新) | ~40 | 同 rank 多 block 直接指针 |
| 2.5 `FullPdfPack` + `MacroscopicPack` | `include/OpenCAL/communication/halo_pack.hpp` (重写) | ~120 | Pack 策略多态 |
| 2.6 `MpiHaloExchange` 声明 + 实现 | `include/OpenCAL/communication/mpi_halo_exchange.hpp` + `.cpp` (新) | ~300 | `init()`, `begin()`, `end()` |
| 2.7 `IGridTransferOperator` 接口 | `include/OpenCAL/communication/grid_transfer.hpp` (新) | ~30 | AMR 插值接口预留 |

### Phase 3: 管道集成 (~2 天)

| 任务 | 文件 | 行数 | 说明 |
|------|------|:---:|------|
| 3.1 `compile()` — 域分解 + 负载均衡 | `src/pipeline/simulation.cpp` | ~50 | DomainDecomposer + LoadBalancer |
| 3.2 `compile()` — halo 拓扑 + LocalDomain | `src/pipeline/simulation.cpp` | ~50 | HaloTopologyBuilder + LocalDomain 创建 |
| 3.3 `compile()` — MpiHaloExchange 集成 | `src/pipeline/simulation.cpp` | ~30 | 注册到 Scheduler |
| 3.4 可配间隔稳定性归约 | `src/pipeline/scheduler.cpp` | ~15 | Allreduce on interval |
| 3.5 YAML 配置解析 | `src/pipeline/simulation.cpp` | ~25 | `Blocks`, `AssignMode`, `PdfMode` |

### Phase 4: 并行观测器 + 检查点 (~2 天)

| 任务 | 文件 | 行数 | 说明 |
|------|------|:---:|------|
| 4.1 全局归约工具 | `src/communication/global_reduce.cpp` (新) | ~40 | global_sum/max/vec |
| 4.2 观测器 MPI 归约 | `src/observers/*.cpp` | ~60 | KE, Enstrophy, Forces, Conv |
| 4.3 并行 VTI 输出 (per-rank 聚合) | `src/io/vtk_xml_writer.cpp` | ~100 | per-block `.vti` + `.pvti` (Phase 1); per-rank 聚合 (Phase 3+) |
| 4.4 分布式检查点 | `src/io/checkpoint.cpp` | ~100 | per-block 写出/读取 + metadata.yaml |

### Phase 5: 测试与验证 (~3 天)

| 测试 | 说明 |
|------|------|
| 5.1 串行等效性 | `mpirun -np 4` vs 串行逐位对比 (cavity_2d) |
| 5.2 质量守恒 | `|M(t)-M(0)|/M(0) < 1e-10` 每 rank 检查 |
| 5.3 对称性 | cavity centerline velocity profile 并行一致 |
| 5.4 弱扩展 | 1/2/4 节点, 固定每节点 ~600K 流体节点 |
| 5.5 强扩展 | 固定 2.3M 节点, 测试 1→2→4 加速比 |
| 5.6 检查点往返 | 写出 → 重启 → 运行 100 步 → 对比 |

### Phase 6: MetisBalancer 完整实现 (~2 天, 远期)

> **前置条件**: AMR 就绪, block 数量 ≥ 200, 或集群有异构互连
> **触发时机**: 当 MortonBalancer 的边切割数超出 METIS 理论最优 30% 以上时启用

| 任务 | 文件 | 行数 | 说明 |
|------|------|:---:|------|
| 6.1 图构建 | `src/decomposition/metis_balancer.cpp` | ~80 | BlockForest::adjacency_ → CSR 格式邻接图 |
| 6.2 边权重计算 | 同上 | ~60 | 面通信量估计 (含 resolution_ratio 感知) |
| 6.3 METIS 集成 | 同上 | ~50 | `METIS_PartGraphKway` 调用 + 结果解析 |
| 6.4 拓扑感知权重 (可选) | 同上 | ~40 | 基于互连拓扑的边权重缩放 |
| 6.5 测试: Morton vs METIS 对比 | `tests/decomposition/` | — | 边切割数 + 分区负载效率对比 |

---

## 九、性能模型

### 9.1 通信量对比 (D3Q27)

```
每面节点每步通信量:

            FullPdfPack    MacroscopicPack   缩减比
D3Q27 (Q=27)   216 bytes       32 bytes       6.75×
D3Q19 (Q=19)   152 bytes       32 bytes       4.75×
D2Q9  (Q=9)     72 bytes       24 bytes       3.00×

1D 分解 (2 面, Ny×Nz=7,865):
  FullPdf:       2 × 7,865 × 216 = 3.4 MB/步
  Macroscopic:   2 × 7,865 × 32  = 0.5 MB/步
```

### 9.2 扩展性预估 (cylinder_3d, 2.3M nodes, MacroscopicPack)

```
每步通信时间:
  InfiniBand (10 GB/s): 0.5 MB / 10 GB/s = 0.05 ms
  1GbE       (1 Gbps):  0.5 MB / 0.125 GB/s = 4 ms

单步计算时间 (CpuOmp, 8 核): ~2 s/步

通信占比:
  InfiniBand: 0.05 ms / 2000 ms ≈ 0.003% (忽略)
  1GbE:       4 ms    / 2000 ms ≈ 0.2%   (忽略)

强扩展预估 (InfiniBand):
  P=1:  1.00×  (基准)
  P=2:  1.90×  (95% 效率)
  P=4:  3.55×  (89% 效率)
  P=8:  6.20×  (78% 效率)
  
  限制: 1D 分解下面节点数不随 P 减小
        P>=8 时建议启用 2D 分解
```

### 9.3 YAML 配置参考

```yaml
Domain:
  Resolution: 20
  Decomposition:
    Blocks: [4, 1, 1]         # Bx × By × Bz block 网格
    AssignMode: "Morton"      # "Uniform" | "Weighted" | "Morton"
    HaloRadius: 1

Execution:
  Backend: "CpuOmp"
  Communication:
    PdfMode: "Macroscopic"    # "FullPdf" | "Macroscopic"
    IntraNode: "Shm"          # "Shm" | "Mpi"
  StabilityCheck:
    Interval: 100             # 全局 Allreduce 间隔 (0 = 每步)
```

**运行**：`mpirun -np 4 ./opencal_examples config.yaml -o output/`

---

## 十、测试与验证策略

（与修订前一致，见原方案第十章。新增：block 邻接图正确性测试，每个 direction 的 neighbor block id 与预期一致。）

---

## 十一、AMR 迁移路径

当 AMR 就绪时，通信层**零修改**即可适配。插值逻辑通过 `IGridTransferOperator` 从通信层解耦：

```
均匀模式 (Phase 1-5):
  DomainDecomposer::generate_uniform() → 统一分辨率 blocks
  resolution_ratio = 1 for all halos
  GridTransferOperator = nullptr (不需要)

AMR 模式 (Phase 6):
  BlockForest: 八叉树细化
    forest.set_parent(fine_block, coarse_block)

  HaloTopologyBuilder::build() 自动检测:
    if (forest.parent(neighbor) == my_block):
      DirectionalHalo::resolution_ratio = 2  (粗→细 prolongation)
    elif (forest.children(my_block).contains(neighbor)):
      DirectionalHalo::resolution_ratio = 0.5  (细→粗 restriction)

  MpiHaloExchange::end() unpack 时:
    if (halo.resolution_ratio == 1):
        standard_unpack(recv_buf, recv_nodes);
    elif (halo.resolution_ratio > 1):
        transfer_op_->prolongate(recv_buf, pdfs, halo);
    else:
        transfer_op_->restrict(recv_buf, pdfs, halo);
```

**关键设计**：`IGridTransferOperator` 接口在 Phase 1 预留——通信层只负责搬运数据到目标 rank，插值/抽取算子与通信逻辑完全解耦：

```cpp
class IGridTransferOperator {
public:
    virtual ~IGridTransferOperator() = default;

    /// 粗 → 细: 将 coarse_buf 插值到 ghost 层
    virtual void prolongate(
        const core::real_t* coarse_buf,
        domain::PdfView auto& pdfs,
        const MpiBlockInfo::DirectionalHalo& halo,
        int parity) const = 0;

    /// 细 → 粗: 将 fine_buf 抽取到 ghost 层
    virtual void restrict(
        const core::real_t* fine_buf,
        domain::PdfView auto& pdfs,
        const MpiBlockInfo::DirectionalHalo& halo,
        int parity) const = 0;
};
```

BlockForest 的八叉树 `parent_[]` / `children_[]` 已在当前代码中预留。`HaloTopologyBuilder` 遍历 `adjacency_` 时自动检测跨分辨率邻接，设置 `resolution_ratio`。AMR 引入时只需实现 `IGridTransferOperator` 的具体插值策略。

---

## 附录: 文件清单

| 文件 | 状态 | 说明 |
|------|:---:|------|
| `include/OpenCAL/domain/block_forest.hpp` | ✏️ 瘦身 | 纯数据容器: 移除生成/分配/分析逻辑 |
| `src/domain/domain_decomposer.cpp` | 🆕 | DomainDecomposer::generate_uniform() |
| `include/OpenCAL/decomposition/load_balancer.hpp` | 🆕 | ILoadBalancer + GreedyBalancer + MortonBalancer + MetisBalancer |
| `src/decomposition/greedy_balancer.cpp` | 🆕 | 贪婪分配 |
| `src/decomposition/morton_balancer.cpp` | 🆕 | Morton SFC 分配 |
| `src/decomposition/metis_balancer.cpp` | 🆕 远期 | METIS 图划分 (Phase 6) |
| `include/OpenCAL/communication/mpi_block_info.hpp` | 🆕 | MpiBlockInfo + DirectionalHalo (含 regular_face) |
| `src/communication/halo_topology_builder.cpp` | 🆕 | 分析 BlockForest → MpiBlockInfo 列表 |
| `include/OpenCAL/pipeline/local_domain.hpp` | 🆕 | LocalDomain 聚合层 (接口预留) |
| `include/OpenCAL/communication/halo_transport.hpp` | 🆕 | IHaloTransport + MpiTransport + IntraNodeTransport + IntraRankTransport |
| `src/communication/mpi_transport.cpp` | 🆕 | MPI transport 实现 |
| `src/communication/intra_node_transport.cpp` | 🆕 | Intra-node SHM 实现 |
| `src/communication/intra_rank_transport.cpp` | 🆕 | 同 rank 多 block 直接指针 |
| `include/OpenCAL/communication/halo_pack.hpp` | ✏️ 重写 | HaloPackStrategy: FullPdfPack + MacroscopicPack |
| `include/OpenCAL/communication/mpi_halo_exchange.hpp` | 🆕 | MpiHaloExchange 声明 |
| `src/communication/mpi_halo_exchange.cpp` | 🆕 | MpiHaloExchange 实现 |
| `include/OpenCAL/communication/grid_transfer.hpp` | 🆕 | IGridTransferOperator 接口 (AMR 预留) |
| `src/communication/global_reduce.cpp` | 🆕 | 全局归约工具 |
| `src/pipeline/simulation.cpp` | ✏️ | compile() MPI 集成 |
| `src/pipeline/scheduler.cpp` | ✏️ | 可配间隔 Allreduce 稳定性 |
| `src/io/vtk_xml_writer.cpp` | ✏️ | 并行 VTI (Phase 1 per-block, Phase 3 per-rank 聚合) |
| `src/io/checkpoint.cpp` | ✏️ | 分布式检查点 |
| `src/observers/kinetic_energy.cpp` | ✏️ | MPI 归约 |
| `src/observers/enstrophy.cpp` | ✏️ | MPI 归约 |
| `src/pipeline/convergence_monitor.cpp` | ✏️ | MPI 归约 |
| `include/OpenCAL/communication/distributed_topology.hpp` | ❌ 废弃 | 被 DomainDecomposer + HaloTopologyBuilder 替代 |
| `src/communication/distributed_topology.cpp` | ❌ 废弃 | 同上 |
| `tests/communication/test_domain_decomposer.cpp` | 🆕 | DomainDecomposer + LoadBalancer + HaloTopologyBuilder 测试 |
| `tests/communication/test_halo_exchange.cpp` | 🆕 | Halo 交换单元测试 |
