# 00. LBM 理论与源码映射手册介绍

欢迎来到 **LBM 理论与 OpenCAL++ 源码映射手册**！

编写本手册的核心目的，是为了在学习 Lattice Boltzmann Method (LBM) 的同时，将理论推导与 OpenCAL++ 框架中的底层 C++ 代码架构紧密结合。

## 核心理念：双层结构
在接下来的每一个章节中，我们都会采用以下结构：

1. **数学表达 (Mathematical Formulation)**
   详细推导并列出 LBM 中的关键公式，如碰撞算子、边界条件等。
2. **代码映射 (Implementation Mapping)**
   > **💻 代码映射 (Code Mapping)**
   > - **核心文件**：直达代码的绝对路径。
   > - **代码说明**：解释理论变量是如何转变为 C++ 数据结构与执行逻辑的。

## 符号约定 (Notation)
本手册中统一采用如下物理与离散符号：
- $\mathbf{x}$：空间坐标
- $t$：物理时间
- $\Delta x, \Delta t$：网格间距与时间步长
- $\mathbf{c}_i$：离散速度集中的第 $i$ 个速度向量
- $w_i$：对应速度方向的权重
- $f_i(\mathbf{x}, t)$：在时刻 $t$、位置 $\mathbf{x}$ 处，速度为 $\mathbf{c}_i$ 的粒子分布函数
- $f_i^{eq}(\mathbf{x}, t)$：对应的平衡态分布函数
- $\rho$：宏观密度
- $\mathbf{u}$：宏观速度
- $\tau$：松弛时间 (Relaxation time)
- $\omega = 1/\tau$：碰撞频率

接下来，请前往下一章 [01. Lattice & Geometry](01_Lattice_and_Geometry.md) 开始学习离散速度集的理论与代码实现。
