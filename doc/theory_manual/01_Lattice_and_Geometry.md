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
