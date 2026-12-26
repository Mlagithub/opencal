# 01. 离散速度集 (Lattice & Geometry)

## 理论基础

LBM 的基础是将连续的速度空间离散化为有限个方向。常用的离散格式被命名为 $DdQ_q$，其中 $d$ 代表空间维度（Dimension），$q$ 代表离散速度的个数（Quantities）。

例如，在三维空间中最常用的 **D3Q19** 模型中，包含了 19 个离散速度 $\mathbf{c}_i$（$i=0,1,\dots,18$）：
- 1 个静止中心粒子，对应权重 $w_0 = 1/3$。
- 6 个面心（Face）方向，对应权重 $w_{1-6} = 1/18$。
- 12 个边心（Edge）方向，对应权重 $w_{7-18} = 1/36$。

离散速度必须满足各向同性条件，以确保可以正确恢复宏观的 Navier-Stokes 方程。

每个方向还对应一个相反的方向，称为**反向方向 (Opposite direction)**。在处理反弹边界条件（Bounce-Back）时，我们需要通过取反操作找到从墙壁反弹回来的分布函数。

---

## 💻 代码映射 (Code Mapping)

> **核心文件**：[lattice_defs.hpp](../../include/OpenCAL/core/lattice_defs.hpp)

在 OpenCAL++ 中，离散速度集被实现为一系列静态模板类（Traits）。框架高度依赖 C++ 模板编程，使得在编译期就完全确定所有离散向量和权重，从而实现极致性能。

### 1. 静态结构体定义
在 `lattice_defs.hpp` 中，`D3Q19` 是一个结构体，里面定义了：
```cpp
struct D3Q19 {
    static constexpr int D = 3;
    static constexpr int Q = 19;

    // 离散速度向量 c_i
    static constexpr int c[19][3] = {
        {0, 0, 0}, {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, ...
    };

    // 对应的权重 w_i
    static constexpr double w[19] = { 1.0/3.0, 1.0/18.0, ... };

    // 反向索引：例如 c[1] 是 {1,0,0}，则 opp[1] 会指向 {-1,0,0} 的索引 2
    static constexpr int opp[19] = { 0, 2, 1, 4, 3, ... };
};
```

### 2. 泛型物理模型
由于所有速度集共享相同的数据结构约定（`D`, `Q`, `c`, `w`, `opp`），后期的物理模型（如计算宏观量、碰撞函数）均能以 `<typename Lattice>` 作为模板参数编写。这种**基于 Policy 的设计 (Policy-based design)** 让一套代码就能无缝切换 2D 与 3D。

```cpp
// 例如在宏观量计算中：
template<typename Lattice>
void compute_rho(const double* f, double& rho) {
    rho = 0.0;
    for(int i = 0; i < Lattice::Q; ++i) {
        rho += f[i];
    }
}
```

这不仅极大提升了代码复用率，还能让编译器自动展开固定大小的循环。

---

## 3. BlockForest 与网格分解 (Domain Decomposition)

在处理大规模计算（特别是 MPI 并行）时，OpenCAL++ 放弃了 Cartesian 均匀切分，引入了以块（Block）为核心的 **BlockForest** 基础设施。

* **Block 结构**：每个 Block 拥有局部的网格维度、幽灵层半径 `halo_radius` 以及局部的内存偏移量。
* **BlockForest 邻接表**：基于八叉树，使用 `blocks_` 和邻接表 `adjacency_` 显式维护三维空间中块与块之间的邻近方向连接，从而支持未来的自适应网格细化 (AMR)。

---

## 4. 网格分类器与点归属 (Grid Classifier & Point Class)

在初始化（冷路径）编译阶段，网格点分类器 `GridClassifier` 执行单次空间扫描，为每个内存索引划分点归属类别 `PointClass`。这一机制将边界处理逻辑集中化：

当前实现实际产出三类节点归属（`PointClass` 中保留的历史枚举值不再由分类器写入）：

1. **`InteriorPhysical`**：本 rank 拥有的物理内部节点，参与物理计算并加入本地 `IndexLists`（inner/outer 列表）。
2. **`MpiHaloCell`**：跨 rank MPI 分解时由邻居块提供数据的 Halo 数据层，经 halo 交换填充。
3. **`PhysicalEnvelope`**：物理边界外侧的包络层，永不读写，节点不进入任何索引列表；壁面闭合统一采用半程反弹规则。

周期边界不再构造独立的 `PeriodicGhost` 节点和 `ghost_sync_map`：单块且无 halo 的周期轴由内核按局部尺寸直接回绕（`BlockTransform::wraps_within_block`），分解后的周期轴则由跨块 halo 交换提供 ghost 数据。物理域外或分解角部的包络节点按 `PhysicalEnvelope` 处理，因此单 rank 与多 rank 的物理面离散规则保持一致。

---

## 5. 幽灵层域扩展 (Ghost Layers) 与邻居快速寻址

为使 GPU 碰撞内核能够无需任何分支判断、安全地使用邻居偏移读取周围节点分布函数，OpenCAL++ 采用了**幽灵层域扩展 (Ghost Layers)** 机制：

* **按需扩展维度**：块内存在分解 halo 或物理包络时，内区在每个方向两侧扩展 `halo` 层；单块无 halo 的周期轴不分配额外幽灵层，而是由 `BlockTransform::wraps_within_block` 标记为块内可回绕（要求该轴开启周期、halo 为 0 且局部尺寸等于全局尺寸）。分解后的周期轴由跨块 halo 交换提供邻居数据，内核不得按局部尺寸回绕。
* **统一邻居寻址**：宿主与设备共用 `core::lattice_neighbor_index`：周期轴越界时回绕，非周期轴越界时返回失败；`GridGeometry::neighbor_index` 与设备壁面/碰撞内核都委托这一份规则，避免散装坐标换算。
* **快速邻居寻址 (NeighborOffsets)**：对于内部流体节点（其 Q 个邻居都在合法内存空间中），通过 `NeighborOffsets::compute` 预计算线性索引偏移：
  $$\text{neighbor\_idx} = \text{idx} + \text{gather\_offset}[i]$$
  这免除了三维坐标转换与越界分支，可被编译器自动向量化（SIMD）。
* **安全路径回退**：对于外部节点（PointClass 为 `MpiHaloCell` 或 `PhysicalEnvelope`），由安全路径执行边界安全寻址；非周期越界或命中物理包络节点时退化为 half-way bounce-back。

