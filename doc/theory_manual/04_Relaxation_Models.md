# 04. 弛豫时间模型 (Relaxation Models)

## 理论基础

我们在上一章介绍了标准的 BGK 模型（Bhatnagar-Gross-Krook），它只有一个单一的松弛时间 $\tau$。然而，单松弛时间模型在低粘度（高雷诺数）下极易导致数值不稳定，且其动力学粘度（Kinematic Viscosity）与体积粘度被绑定。

为了克服这些缺陷，人们提出了多重松弛时间模型 (Multi-Relaxation Time, MRT) 及其变种。

### 1. BGK (Single Relaxation Time)
$$ f_i^* = f_i - \omega (f_i - f_i^{eq}) $$
动力学粘度：$\nu = c_s^2 (\tau - 0.5) \Delta t$。

### 2. MRT (Multi-Relaxation Time)
MRT 模型在**矩空间 (Moment Space)** 而不是速度分布空间中进行松弛。
首先将分布函数 $f_i$ 通过变换矩阵 $\mathbf{M}$ 映射为一组物理矩 $\mathbf{m} = \mathbf{M} \mathbf{f}$。
然后，不同的物理矩使用不同的松弛速率 $\mathbf{S} = \text{diag}(s_0, s_1, \dots, s_{Q-1})$ 进行独立松弛。
$$ \mathbf{m}^* = \mathbf{m} - \mathbf{S} (\mathbf{m} - \mathbf{m}^{eq}) $$
最后通过逆矩阵 $\mathbf{M}^{-1}$ 映射回速度空间：
$$ \mathbf{f}^* = \mathbf{M}^{-1} \mathbf{m}^* $$
这使得守恒矩不受松弛影响，而剪切应力矩和体应力矩可以分别调节，极大增强了稳定性。

### 3. TRT (Two-Relaxation Time)
TRT 将分布函数拆分为对称部分 $f_i^+$ 和反称部分 $f_i^-$：
$$ f_i^+ = \frac{f_i + f_{\bar{i}}}{2}, \quad f_i^- = \frac{f_i - f_{\bar{i}}}{2} $$
其中 $\bar{i}$ 表示与 $i$ 相反的方向。对称部分用 $\omega^+$ 弛豫（控制粘度），反称部分用 $\omega^-$ 弛豫（控制数值误差的传播，俗称“魔法参数” $\Lambda = (\frac{1}{\omega^+} - \frac{1}{2})(\frac{1}{\omega^-} - \frac{1}{2})$）。

---

## 💻 代码映射 (Code Mapping)

> **核心文件**：
> - [bgk.hpp](../../include/OpenCAL/dynamics/relaxation/bgk.hpp)
> - [trt.hpp](../../include/OpenCAL/dynamics/relaxation/trt.hpp)
> - [mrt.hpp](../../include/OpenCAL/dynamics/relaxation/mrt.hpp) (及 [moment_transform.hpp](../../include/OpenCAL/dynamics/relaxation/moment_transform.hpp))

### MRT 类的实现架构

在 `mrt.hpp` 中，我们使用类 `MrtDynamics` 来实现：
```cpp
template <typename Lattice>
class MrtDynamics : public core::IDynamics {
    core::Vector<core::real_t, Lattice::Q> S_; // 对角松弛率矩阵
    /* ... */
};
```

**碰撞回调过程：**
在执行到 Collapse 阶段时，传入到内核的 Lambda 会调用 `moment_transform::to_moments` 转换为物理矩：
```cpp
// 1. 转换到矩空间
auto m = moment_transform<Lattice>::to_moments(f_local);
auto meq = moment_transform<Lattice>::eq_moments(rho, u);

// 2. 在矩空间执行多重松弛
for (int i = 0; i < Lattice::Q; ++i) {
    m[i] = m[i] - S_[i] * (m[i] - meq[i]);
}

// 3. 转换回分布函数
f_local = moment_transform<Lattice>::from_moments(m);
```

### 矩阵模板特化
为了最大化性能，我们不使用动态的矩阵乘法，而是在 `moment_transform.hpp` 中对常用的 `D2Q9`、`D3Q19` 模型进行了高度模板特化的显式代数展开。
例如：
```cpp
template <>
struct moment_transform<core::lattice::D2Q9> {
    static inline Vector<real_t, 9> to_moments(const real_t* f) {
        // 直接硬编码 M 矩阵的行乘法展开，编译器能直接映射为 SIMD 加法
        m[0] = f[0] + f[1] + f[2] + f[3] + ... ;
        m[1] = -4*f[0] - f[1] - f[2] + 2*f[5] ... ;
        return m;
    }
};
```
通过这种方式，我们在获得 MRT 理论高稳定性的同时，几乎没有损失执行性能。
