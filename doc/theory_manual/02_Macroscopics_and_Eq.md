# 02. 宏观量与平衡态 (Macroscopics & Equilibrium)

## 理论基础

LBM 与传统流体力学求解器最大的区别在于，它并不直接求解宏观的流体方程（Navier-Stokes），而是通过求解介观的粒子分布函数 $f_i$ 的演化过程，再通过分布函数的**矩 (Moments)** 来计算宏观物理量。

### 1. 宏观量的计算
密度 $\rho$ 和动量 $\rho \mathbf{u}$ 是通过对分布函数 $f_i$ 进行求和（零阶矩和一阶矩）得到的：

$$ \rho = \sum_{i=0}^{Q-1} f_i $$
$$ \rho \mathbf{u} = \sum_{i=0}^{Q-1} f_i \mathbf{c}_i $$

速度则为 $\mathbf{u} = \frac{\rho \mathbf{u}}{\rho}$。如果在受到外力 $\mathbf{F}$ 的情况下（例如使用 Guo 氏力模型），真正的流体宏观速度通常需要加上一半外力带来的动量修正：
$$ \mathbf{u}^* = \mathbf{u} + \frac{\Delta t}{2\rho} \mathbf{F} $$

### 2. 平衡态分布函数 (Equilibrium)
在碰撞过程中，粒子分布函数总是倾向于向局部平衡态松弛。基于 Maxwell-Boltzmann 分布的低马赫数展开，等温 LBM 中的平衡态分布函数 $f_i^{eq}$ 表达为：

$$ f_i^{eq} = w_i \rho \left[ 1 + \frac{\mathbf{c}_i \cdot \mathbf{u}}{c_s^2} + \frac{(\mathbf{c}_i \cdot \mathbf{u})^2}{2 c_s^4} - \frac{\mathbf{u} \cdot \mathbf{u}}{2 c_s^2} \right] $$

其中 $c_s = \frac{1}{\sqrt{3}} \frac{\Delta x}{\Delta t}$ 是格子声速，通常取 $\Delta x = \Delta t = 1$，所以 $c_s^2 = 1/3$。

---

## 💻 代码映射 (Code Mapping)

> **核心文件**：
> - [macroscopic.hpp](../../include/OpenCAL/dynamics/macroscopic.hpp)
> - [equilibrium.hpp](../../include/OpenCAL/dynamics/equilibrium.hpp)

### 宏观量的提取
在 `macroscopic.hpp` 中，我们定义了一系列内联函数来从 $f_i$ 数组中提取密度和动量。这些函数非常短小，利于编译器内联。
```cpp
template<typename Lattice>
inline core::real_t compute_rho(const core::real_t* f) {
    core::real_t rho = 0.0;
    for (int i = 0; i < Lattice::Q; ++i) rho += f[i];
    return rho;
}

template<typename Lattice>
inline core::Vector<core::real_t, Lattice::D> compute_j(const core::real_t* f) {
    core::Vector<core::real_t, Lattice::D> j{};
    for (int i = 0; i < Lattice::Q; ++i) {
        for (int d = 0; d < Lattice::D; ++d) {
            j[d] += f[i] * static_cast<core::real_t>(Lattice::c[i][d]);
        }
    }
    return j;
}
```

### 平衡态的计算
在 `equilibrium.hpp` 中，标准多项式平衡态被定义在了 `compute_eq` 函数中。
由于 $c_s^2 = 1/3$，公式中除了以 $3.0$ 替代 $1/c_s^2$ 之外，还对常数项进行了预计算以优化性能：
```cpp
template<typename Lattice>
inline core::real_t compute_eq(int i, core::real_t rho, const core::Vector<core::real_t, Lattice::D>& u) {
    core::real_t cu = 0.0;
    core::real_t u2 = 0.0;
    for (int d = 0; d < Lattice::D; ++d) {
        cu += static_cast<core::real_t>(Lattice::c[i][d]) * u[d];
        u2 += u[d] * u[d];
    }
    
    // f_eq = w_i * rho * (1 + 3*(c.u) + 4.5*(c.u)^2 - 1.5*(u.u))
    return Lattice::w[i] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2);
}
```
可以看到，在代码实现时，诸如 $1/(2 c_s^4) = 4.5$ 和 $1/(2 c_s^2) = 1.5$ 这样的项都被直接硬编码为常数以提高运算速度。
