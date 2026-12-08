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
> - [collision_concepts.hpp](../../include/OpenCAL/dynamics/collision_concepts.hpp) — 编译期 CollisionOp 概念契约
> - [composed_dynamics.hpp](../../include/OpenCAL/dynamics/composed_dynamics.hpp) — 碰撞内核调度装配器
> - [bgk_collision.hpp](../../include/OpenCAL/dynamics/collision/pdf/bgk_collision.hpp) — 分布空间碰撞叶节点
> - [lift_to_moment_space.hpp](../../include/OpenCAL/dynamics/combinator/lift_to_moment_space.hpp) — 投影/矩空间碰撞组合子
> - [add_source.hpp](../../include/OpenCAL/dynamics/combinator/add_source.hpp) — 外力/源项注入组合子
> - [add_sgs.hpp](../../include/OpenCAL/dynamics/combinator/add_sgs.hpp) — 亚格子涡粘度注入组合子
> - [macroscopic.hpp](../../include/OpenCAL/dynamics/macroscopic.hpp) — 宏计算 (DefaultMacroCompute + ZCS 共享函数)
> - [moment_transform.hpp](../../include/OpenCAL/dynamics/transform/moment_transform.hpp) — 矩变换基类 + default_relax
> - [registered_models.hpp](../../include/OpenCAL/dynamics/registered_models.hpp) — 碰撞模型统一注册表

---

### 4.1 核心理念：组合子模式 (Combinator Pattern)

OpenCAL++ 采用了编译期**组合子模式 (Combinator Pattern)**，以解决传统多重派发或条件分支带来的性能损耗与“模型组合爆炸”（如 $N_{\text{Relax}} \times N_{\text{Force}} \times N_{\text{Turbulence}}$）问题。

通过 C++ 模板在编译期对操作符进行嵌套组装，生成无任何虚函数调用的单态碰撞内核。例如：
* **`BgkGuoComposed`**（BGK + Guo 氏力偏移）：
  `ComposedDynamics<Lattice, AddForce<BgkCollision<Lattice>, GuoForce<Lattice>, Lattice>>`
* **`MrtWaleComposed`**（MRT 空间碰撞 + WALE 亚格子湍流）：
  `ComposedDynamics<Lattice, AddSGS<LiftToMomentSpace<BgkCollision<Lattice>, MrtTransform<Lattice>>, WaleSgs, Lattice>>`

---

### 4.2 编译期概念契约 (CollisionOp)

每个碰撞算子（无论是底层的 `BgkCollision` 还是包裹在外层的 `AddForce` / `AddSGS`）都必须满足 `CollisionOp` 概念接口：

```cpp
template <typename T, typename Lattice>
concept CollisionOp = requires(T op,
    const real_t f_in[Lattice::Q], real_t rho,
    const real_t u[Lattice::D], const real_t force[Lattice::D],
    const void* d_params, real_t f_out[Lattice::Q],
    core::Index idx, const ExtraDataView* extra)
{
    // 执行碰撞逻辑，输出写入 f_out
    { op.operator()(f_in, rho, u, force, d_params, f_out, idx, extra) } -> same_as<void>;
    typename T::param_type; // 参数包类型
    { T::has_force }      -> same_as<bool>;
    { T::has_sgs }        -> same_as<bool>;
    { op.get_tau(params) } -> same_as<real_t>;
};
```

---

### 4.3 矩/投影空间映射：`LiftToMomentSpace`

对于 MRT、TRT、Cumulant 以及 Central Moment 等需要在非分布空间中进行松弛的模型，OpenCAL++ 引入了 `LiftToMomentSpace` 组合子。它负责以下操作流程（静态多态展开）：

```cpp
template <typename BaseOp, typename Transform>
class LiftToMomentSpace {
public:
    template <typename Lattice>
    void operator()(const real_t f_in[], real_t rho, const real_t u[],
                    const real_t force[], const void* d_params,
                    real_t f_out[], core::Index idx,
                    const ExtraDataView* extra) const 
    {
        // 1. 转换到矩空间 m = M * f_in
        auto m = Transform::to_moments(f_in);
        
        // 2. 计算平衡态矩 meq (通常也是在矩空间直接完成)
        auto meq = Transform::eq_moments(rho, u, extra);
        
        // 3. 执行多重速率松弛
        for (int k = 0; k < Lattice::Q; ++k) {
            m[k] = m[k] - s_k[k] * (m[k] - meq[k]);
        }
        
        // 4. (可选) 注入力矩源项
        if constexpr (BaseOp::has_force) {
            Transform::add_force_moments(m, force, rho, u);
        }
        
        // 5. 逆转换回分布空间 f_out = M^-1 * m
        Transform::from_moments(m, f_out);
    }
};
```

* **高度模板特化**：变换类（如 `MrtTransform<D2Q9>`）的 `to_moments` 和 `from_moments` 内部完全采用硬编码的代数显式展开，使编译器可以利用 SIMD 寄存器执行纯加减乘法，没有任何动态矩阵乘法开销。
* **物理模型统一**：不同的物理空间转换只需特化不同的 `Transform` 映射类即可。

---

### 4.4 力与源项注入：`AddSource` 组合子

为在碰撞步骤中灵活引入矢量外力项或标量源项（如化学势），OpenCAL++ 提供了 `AddSource` 组合子（它继承自 `BaseCollision`），在编译期基于 `SourceScheme::is_scalar` 进行双重逻辑分发。

> **核心文件**：[add_source.hpp](../../include/OpenCAL/dynamics/combinator/add_source.hpp)

```cpp
template <typename BaseCollision, typename SourceScheme, typename Lattice>
struct AddSource : BaseCollision {
    // ...
    OPENCAL_HOST_DEV void operator()(
        const core::real_t f_in[], core::real_t rho, const core::real_t u[],
        const core::real_t force[], const void* d_params, core::real_t f_out[],
        core::Index idx = 0, const ExtraDataView* extra = nullptr) const
    {
        if constexpr (is_scalar_source) {
            // ── 标量源项模式 (如 ChemicalPotentialSource) ──
            // 1. 委托给基础碰撞算子
            Base::operator()(f_in, rho, u, force, d_params, f_out, idx, extra);
            // 2. 累加源项对分布的改变 (如 Cahn-Hilliard 的化学势扩散)
            source_scheme_.apply_source_term(f_in, rho, u, force, omega, f_out, idx, extra);
        } else {
            // ── 矢量力模式 (与旧 AddForce 相同) ──
            if constexpr (SourceScheme::mode == ForceMode::VelocityShift) {
                // VelocityShift 模式 (如 Guo 力):
                // 1) 计算偏移后的有效速度 u_eff = u + tau * F / rho
                core::real_t u_eff[Lattice::D];
                SourceScheme::compute_effective_velocity(u, force, rho, tau, u_eff);
                // 2) 用 u_eff 委托给 Base 碰撞
                Base::operator()(f_in, rho, u_eff, force, d_params, f_out, idx, extra);
                // 3) 注入碰撞后的源项修正
                if constexpr (SourceScheme::has_post_collision_source_term) {
                    SourceScheme::compute_source_term(f_in, rho, u, force, omega, f_out, idx, extra);
                }
            } else {
                // SourceTerm 模式 (如 EDM 力):
                Base::operator()(f_in, rho, u, force, d_params, f_out, idx, extra);
                SourceScheme::compute_source_term(f_in, rho, u, force, omega, f_out, idx, extra);
            }
        }
    }
};
```

---

### 4.5 宏观量自定义计算：`MacroCompute` 统一接口

在标准的流体演化中，宏观量的默认计算为 $\rho = \sum f_i$、动量 $j = \sum c_i f_i$，并在 MacroView 中执行 Navier-Stokes 的半力修正（即 $u_{\mathrm{phy}} = u + \frac{\mathbf{F}}{2\rho}$）。

但在以下两类特殊算子中，该假设不再成立：
1. **标量相场分布**：其 $\sum g_i = \phi$（序参数），并且它不满足动量守恒，其平流速度 $u$ 必须从流体分布中获取（通过 `advection_macro_handle_` 查表），并且不需要半力修正。
2. **ZCS 相容流体分布**：由于界面处的密度剧烈变化且不守恒，$\sum g_i \neq \rho$。实际密度由 PhaseFieldCoupling 显式写入，所以碰撞核应该直接读取已有的 `macro.rho`，而不是从 $f_i$ 重构。

为解决这一冲突，**所有 `CollisionOp` 都通过 `compute_and_write_macro` 方法提供宏观计算，内核无条件委托，不再需要 SFINAE 分发**：

- **默认实现**：由 `DefaultMacroCompute<Lattice>` 基类提供（标准 LBM 求和与半力修正）。所有叶节点（`BgkCollision`、`RegularizedCollision`、`ScalarBgkCollision`、`ZcsBgkCollision`）继承此默认。
- **标量覆写**：`AddSource` 组合子对标量源项模式覆写该方法（φ = Σg, u = 对等分布速度, 无半力修正）。
- **ZCS 覆写**：`AddSource` 和 `LiftToMomentSpace` 对 ZCS 模式覆写，委托给共享函数 `compute_and_write_macro_zcs<Lattice>`（ρ 从 MacroView 读取, u = j/ρ）。

```cpp
// 在 relaxation_kernel.hpp 内部 — 无条件统一调用:
relax_op.compute_and_write_macro(f_in.data(), idx, extra, rho, u_arr, macro, force);
// ↑ 不再有 if constexpr 分支; 默认行为由 DefaultMacroCompute<Lattice> 基类提供
```

> **核心文件**：[macroscopic.hpp](../../include/OpenCAL/dynamics/macroscopic.hpp)（`DefaultMacroCompute`）和 [moment_transform.hpp](../../include/OpenCAL/dynamics/transform/moment_transform.hpp)（`default_relax`）

这展示了组合子架构在保证高性能的同时，所具备的极强物理模型表达能力。


