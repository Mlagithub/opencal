# 05. 边界条件 (Boundary Conditions)

## 理论基础

LBM 中由于我们求解的是微观粒子分布函数，因此不能像宏观 CFD 那样直接在边界节点上强行赋值速度或压力（这被称为“宏观量固定”）。我们需要一套方法，将宏观上的速度、压力边界条件映射回未知的分布函数 $f_i$。

### 1. 反弹边界 (Bounce-Back, BB)
反弹是 LBM 处理无滑移固体墙面 (No-slip wall) 最基础的方法。
当粒子撞击墙壁时，它会沿着相反的路径弹回。

- **半程反弹 (Half-way Bounce-Back)**：固体边界实际上位于流体节点和固体节点连线的中点。此时不需要复杂的插值即可达到二阶空间精度。
$$ f_{\bar{i}}(\mathbf{x}, t+\Delta t) = f_i^*(\mathbf{x}, t) $$
其中 $\bar{i}$ 是方向 $i$ 的反方向（`opp[i]`）。

### 2. 非平衡态外推法 (Non-Equilibrium Extrapolation, NEE)
由郭照立提出，将边界节点处的分布函数分解为平衡态与非平衡态两部分：
$$ f_i(\mathbf{x}_b, t) = f_i^{eq}(\rho_b, \mathbf{u}_b) + f_i^{neq}(\mathbf{x}_b, t) $$
其中宏观速度 $\mathbf{u}_b$ 由用户给定，密度 $\rho_b$ 需要通过内部节点的流出分布函数推算得到。
非平衡态部分 $f_i^{neq}$ 被近似取为相邻的内层流体节点 $F$ 处的非平衡态：
$$ f_i^{neq}(\mathbf{x}_b, t) \approx f_i(\mathbf{x}_f, t) - f_i^{eq}(\mathbf{x}_f, t) $$

---

## 💻 代码映射 (Code Mapping)

> **核心文件**：
> - 标记阶段：[indicators.hpp](../../include/OpenCAL/preprocessing/indicators.hpp) 和 [grid_from_zones.cpp](../../src/preprocessing/grid_from_zones.cpp)
> - 运行时：[boundaries](../../include/OpenCAL/boundaries/) 目录（如 [bounce_back.hpp](../../include/OpenCAL/boundaries/pdf/wall/bounce_back.hpp)）
> - 核心标记定义：[node_flags.hpp](../../include/OpenCAL/core/geometry_data/node_flags.hpp)

### 预处理：Zone 到 Grid Flag
在 `lbm_parameters.yaml` 中定义了各种 `Zones`。在 OpenCAL++ 启动时，`grid_from_zones.cpp` 会把这些几何包围盒映射为节点层面上的单字节 `NodeFlag`。
```cpp
// 标记位定义 (node_flags.hpp)
enum class NodeFlag : uint8_t {
    FLUID = 0,             ///< Bulk fluid node
    SOLID_BOUNCE_BACK = 1, ///< Solid node (no-slip, standard half-way bounce-back)
    MOVING_WALL = 2,       ///< Moving no-slip wall (momentum-augmented bounce-back)
    SOLID_CURVED = 3,      ///< Curved solid boundary
    INLET_VELOCITY = 4,    ///< Velocity inlet
    INLET_PRESSURE = 5,    ///< Pressure inlet/outlet
    OUTLET = 6,            ///< Outflow boundary
    SYMMETRY = 7,          ///< Free-slip / symmetry plane
    PERIODIC = 8,          ///< Periodic boundary
    COUNT
};
```

在执行碰撞迁移时，调度器会根据 `IndexLists`（内部节点和外部边界节点的索引列表）进行多态派发，而并非在 GPU 核函数中写大量 `if-else`。

### 运行时的多态调度
在处理 NEE 等复杂边界时，框架并不会改变主流体的 `PullEngine` 演化，而是将其抽象为一种 `ISweep`。
例如在 `VelocityInletNee` 中：
```cpp
void execute() override {
    for(Index bnd_idx : boundary_nodes_) {
        Index fluid_idx = bnd_idx + inward_offset; // 获取相邻内节点

        // 计算内节点的宏观量与 f_neq
        auto rho_f = compute_rho(f_fluid);
        auto u_f = compute_j(f_fluid) / rho_f;

        // 根据推算出的边界密度 rho_b 和给定的靶向速度 u_target 计算 f_eq_b
        for(int i=0; i<Q; ++i) {
            f_bnd[i] = feq(i, rho_b, u_target) + (f_fluid[i] - feq(i, rho_f, u_f));
        }
    }
}
```
框架调度器 (Scheduler) 会在主体 `collide_and_stream` 之前或之后插入这些外推扫掠。
