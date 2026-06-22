# 06. 复杂物理模型 (Advanced Physics)

## 理论基础

原生的 LBM 主要处理单相、等温不可压缩流体。为了求解实际工程中的复杂问题（例如油水气多相流、相变热流、对流传热等），我们需要在分布函数演化中添加“外力项 (Force terms)”或多维标量场。

### 1. Shan-Chen 多相流伪势模型
Shan-Chen (SC) 模型通过在节点间引入“伪势”相互作用力，引发流体自发地相分离（如气泡和液滴）。

相互作用力定义为：
$$ \mathbf{F}(\mathbf{x}, t) = -G \psi(\mathbf{x}, t) \sum_{i} w_i \psi(\mathbf{x} + \mathbf{c}_i \Delta t, t) \mathbf{c}_i $$
其中 $G$ 为作用强度（负值代表吸引，控制表面张力），$\psi$ 为有效密度（伪势函数），通常由真实密度及状态方程 (Equation of State, EOS) 给出：
$$ \psi(\rho) = \sqrt{\frac{2(p(\rho) - c_s^2 \rho)}{G c_s^2}} $$

为了将这个力引入流体，在宏观速度中会添加动量转移，并使得流体局部失去平衡从而发生相变。

### 2. 润湿边界（接触角控制）
在 SC 模型中，通过为固体节点人为指定一个伪势值 $\psi_{wall}$ 可以控制流体在墙壁上的润湿性（亲水或疏水）。

### 3. 热对流与 Boussinesq 假定
Boussinesq 近似用于不可压缩温差驱动流动。温度作为标量被耦合到流体的体力中：
$$ \mathbf{F}_b = \rho \mathbf{g} \beta (T - T_{ref}) $$

---

## 💻 代码映射 (Code Mapping)

> **核心文件**：
> - [pseudopotential_dynamics.hpp](../../include/OpenCAL/dynamics/multiphase/shan_chen/pseudopotential_dynamics.hpp)
> - [interaction_registry.cpp](../../src/pipeline/interaction_registry.cpp)
> - [boussinesq_coupling.hpp](../../include/OpenCAL/dynamics/multi_distribution/thermal/boussinesq_coupling.hpp)

### Shan-Chen 的代码实现（Hook机制）
由于计算 $\mathbf{F}(\mathbf{x}, t)$ 需要访问周围邻居的 $\psi$，它不能只在一个节点的碰撞过程中完成（否则会出现读写竞争与依赖问题）。

在 OpenCAL++ 中，我们利用了 `IDynamics` 接口的 Level 2：**Pre-collision Hook**。
```cpp
template <typename Lattice, typename EOS>
class PseudopotentialDynamics : public core::IDynamics {
    // 拦截调度器，声明我们需要前置扫描
    bool needs_pre_collision_hook() const override { return true; }

    void pre_collision_hook(std::span<const core::Index> indices, int parity) override {
        // 第一步：计算整个网格（流体+固体）的 psi 值
        // 固体节点被赋予设定的 wall_psi_

        // 第二步：遍历流体节点，通过 Lattice::c 和邻居索引，加权收集周边的 psi
        // 计算得到的 F 写入到全局的 ForceView 中
    }

    void collide_and_stream_batch(...) override {
        // 委托给基底碰撞器（如 BGK），此时基底碰撞器会从 ForceView 中读取力并施加 Guo 氏力偏移
        base_dyn_->collide_and_stream_batch(...);
    }
};
```
这就是基于**装饰器模式 (Decorator Pattern)** 构建物理引擎的魅力，我们无需修改核心的 `BGK` 或 `MRT` 代码，只需在外部包装一层 `PseudopotentialDynamics` 即可实现功能组合。

### Registry 解析
在 `lbm_parameters.yaml` 的 `Physics.Model: Pseudopotential` 中，一切耦合都由 `interaction_registry.cpp` 完成自动装配：
```cpp
auto sc_dyn = std::make_shared<PseudopotentialDynamics<L, ShanChenEOS>>(
    pdfs, *d.macro_view, *sim.flag_field, d.dynamics, eos, G);
d.dynamics = sc_dyn;  // 动态替换原本的 BGK 指针
```

> 📖 **下一步**：[07. Execution Pipeline & Data Flow](07_Execution_Pipeline.md) 将这些物理模型串联为完整的三阶段调度与数据流，展示从 `main()` → YAML → `compile()` → `execute_step()` → `gather_then_collapse()` 的完整调用栈。
