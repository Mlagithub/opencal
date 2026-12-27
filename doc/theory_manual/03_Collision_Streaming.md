# 03. 演化与碰撞 (Collision & Streaming)

## 理论基础

LBM 的演化方程描述了分布函数在时间上步进的机制。标准无外力作用的单松弛时间（BGK）LBM 方程（离散形式）如下：

$$ f_i(\mathbf{x} + \mathbf{c}_i \Delta t, t + \Delta t) = f_i(\mathbf{x}, t) - \frac{1}{\tau} \left[ f_i(\mathbf{x}, t) - f_i^{eq}(\mathbf{x}, t) \right] $$

这个方程在实现时通常被分为两步：**碰撞 (Collision)** 和 **迁移 (Streaming)**。

### 1. 碰撞 (Collision)
计算碰撞后的分布函数 $f_i^*(\mathbf{x}, t)$：
$$ f_i^*(\mathbf{x}, t) = f_i(\mathbf{x}, t) - \frac{1}{\tau} \left[ f_i(\mathbf{x}, t) - f_i^{eq}(\mathbf{x}, t) \right] $$

### 2. 迁移 (Streaming)
粒子将碰撞后的分布函数携带到相邻节点：
$$ f_i(\mathbf{x} + \mathbf{c}_i \Delta t, t + \Delta t) = f_i^*(\mathbf{x}, t) $$

### 内存布局与访存模式：Push vs. Pull
由于 LBM 是极其内存受限（Memory Bound）的算法，如何进行迁移在很大程度上决定了程序的性能：
- **Push 模式（Scatter）**：在节点读取 $f_i$，碰撞，然后**散布**写到邻居。这需要双缓冲，且对 Cache 不友好（非连续写）。
- **Pull 模式（Gather）**：在节点**收集**来自邻居的 $f_i$（它们正是上一步未碰撞的），在本节点发生碰撞，然后就地写入本节点。这使得“写入”变成连续对齐的本地操作，对现代 CPU 和 GPU 缓存更为友好。

---

## 💻 代码映射 (Code Mapping)

> **核心文件**：[relaxation_kernel.hpp](../../include/OpenCAL/dynamics/relaxation/relaxation_kernel.hpp)

OpenCAL++ 采用了融合的 **Pull 模式 (Gather-then-Collapse)** 碰撞核。为实现极致性能，代码中为碰撞核函数定义了两个重载：**安全路径重载**和**快速路径重载**。

---

### 3.1 快速路径重载 (Fast-Path Overload)
针对内部流体节点（占全场 90% 以上，邻域全部在物理域内存空间内），使用预计算的 `NeighborOffsets` 进行无分支的快速寻址：

```cpp
template <typename Lattice, typename RelaxOp>
inline void gather_then_collapse(
    opencal::representation::pdf::PdfView<Lattice>& pdfs,
    opencal::representation::pdf::MacroView& macro,
    core::Index idx,
    int parity,
    const domain::NeighborOffsets<Lattice>& offsets,
    const RelaxOp& relax_op,
    uint64_t& err_mask,
    const core::Vector<core::real_t, Lattice::D>& force = {},
    const ExtraDataView* extra = nullptr)
{
    constexpr int Q = Lattice::Q;
    constexpr int D = Lattice::D;
    const int next_parity = 1 - parity;

    // 1. GATHER 阶段：直接加上线性偏移，避免坐标变换与越界检查 (SIMD 友好)
    std::array<core::real_t, Q> f_in;
    for (int i = 0; i < Q; ++i) {
        core::Index nei = idx + offsets.gather_offset[i];
        f_in[i] = pdfs.f(nei, i, parity);
    }

    // 2. COLLAPSE 与宏观量计算阶段
    core::real_t rho;
    core::Vector<core::real_t, D> u;
    // (如果 RelaxOp 声明了自定义宏观量计算，如标量场，则执行 custom 分发；否则执行 Navier-Stokes 半力修正路径)
    // ... 计算并写入 macro 场，更新 err_mask 稳定性掩码 ...

    // 3. COLLAPSE 与碰撞逻辑阶段：调用单态碰撞算子的 relax() 静态方法
    std::array<core::real_t, Q> f_out = relax_op.relax(f_in, rho, u, force, idx, extra);

    // 4. 就地写入到另一侧缓存 (next_parity = 1 - parity)
    for (int i = 0; i < Q; ++i) {
        pdfs.f(idx, i, next_parity) = f_out[i];
    }
}
```

---

### 3.2 安全路径重载 (Safe-Path Overload)
针对外部/边界节点，使用 `GridGeometry::neighbor_index`（委托宿主/设备共用的 `core::lattice_neighbor_index`）进行具备越界边界和周期性检查的坐标化寻址。如果越界或命中 `PhysicalEnvelope` 则 fallback 回退至 half-way bounce-back：

```cpp
// 在 gather_then_collapse 安全路径重载中：
const domain::GridGeometry geometry(pdfs.nx(), pdfs.ny(), pdfs.nz(),
                                    pdfs.per_x(), pdfs.per_y(), pdfs.per_z());
for (int i = 0; i < Q; ++i) {
    int gather_dir = Lattice::opp[i];
    auto opt_neighbor = geometry.neighbor_index<Lattice>(idx, gather_dir);

    if (opt_neighbor) {
        f_in[i] = pdfs.f(*opt_neighbor, i, parity);
    } else {
        // 边界处半程反弹 (Half-way bounce-back)
        f_in[i] = pdfs.f(idx, Lattice::opp[i], parity);
    }
}
```

---

### 3.3 Parity（奇偶缓冲反转）
LBM 的 Pull 模式需要读取时刻 $t$ 的 PDF 场并写入 $t+\Delta t$。代码中将当前帧奇偶性 `parity` 作为参数传入：
* 从 `parity` 缓冲中拉取 `f_in`。
* 将碰撞后的 `f_out` 写入 `1 - parity` 缓冲。
* 并在每一个时间步结束、进入下一次演化循环时，在 `execute_step()` 中使 `parity` 翻转（`0 ↔ 1`），以实现零拷贝交替，极大优化了内存带宽使用率。



---

### 3.4 单缓冲 AA-Pattern 实现说明

当前 PDF 存储已改为单缓冲 `Q*N` 槽位布局：逻辑方向 `q` 在偶 parity 占用槽位 `q`，在奇 parity 占用 `opp[q]`。每步先由 `stream_pdf_in_place` 按对向方向对原地交换槽位（对越界或物理面包络邻居跳过，从而保留半程反弹所需的旧反向分布），碰撞阶段只读取并原位写回本节点的流式槽位。流式分为内点边与剩余边两阶段：内点边和深内点碰撞位于 `BeginHalo` 与 `EndHalo` 之间，其余边与碰撞位于边界写入之后。旧的“从 parity 缓冲拉取邻居、写入 1-parity 缓冲”描述仅对应历史双缓冲实现。
