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

OpenCAL++ 采用了高性能的 **Pull 模式 (Gather-then-Collapse)**，并且将碰撞和迁移这两步融合为了单一的一次遍历，避免了内存的重复读写（Fuse）。

### Gather 阶段 (获取宏观量)
在 `relaxation_kernel.hpp` 中，我们首先定义了如何从相邻节点收集 `f_i`：
```cpp
template <typename Lattice>
inline core::real_t gather_then_collapse(
    const domain::PdfView<Lattice>& pdfs,
    core::Index idx,
    int parity,
    /* ... */) 
{
    // 1. Gather 过程：从空间周围“拉取”上一时间步的分布函数
    for (int i = 0; i < Lattice::Q; ++i) {
        auto opt_nb = domain::neighbor_index<Lattice>(idx, i, nx, ny, nz);
        if (opt_nb) {
            f_local[i] = pdfs.get(*opt_nb, i, parity); // 从邻居获取
        } else {
            // 如果越界（仅在外边界发生），可能采用 bounce-back 处理
            f_local[i] = pdfs.get(idx, Lattice::opp[i], parity); 
        }
    }
```

### Collapse 阶段 (就地写入)
计算并施加碰撞算子后（例如 BGK 将在这一步执行 $f_i = f_i - \omega(f_i - f_i^{eq})$），然后连续写回本节点：
```cpp
    // 2. 本地碰撞... (通过回调传入的碰撞算子完成)
    collision_op(f_local, rho, u, ...);

    // 3. Collapse 过程：就地写入到另一侧缓存 (1-parity)
    for (int i = 0; i < Lattice::Q; ++i) {
        pdfs.set(idx, i, 1 - parity, f_local[i]);
    }
}
```

### Parity（奇偶校验缓冲）
LBM 通常需要两份分布函数数组：分别存储时刻 $t$ 和 $t+\Delta t$。代码中的 `parity` 参数即用于标识当前帧读取哪块缓存，写入另一块缓存，在下一个时间步时反转 `parity`。通过这种方式，`OpenCAL++` 极大地优化了内存带宽使用率。
