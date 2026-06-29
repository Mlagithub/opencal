# OpenCAL++ Documentation

Welcome to the documentation for OpenCAL++!

This site contains the **LBM Theory Manual** that maps lattice Boltzmann mathematical formulas and grid architectures directly to the OpenCAL++ C++ source code.

## Quick Links

* [00. Introduction](theory_manual/00_Introduction.md) — LBM 理论与源码映射手册介绍
* [01. Lattice & Geometry](theory_manual/01_Lattice_and_Geometry.md) — 离散速度集、网格分解与分类、以及幽灵层机制
* [02. Macroscopics & Equilibrium](theory_manual/02_Macroscopics_and_Eq.md) — 宏观量与平衡态计算映射
* [03. Collision & Streaming](theory_manual/03_Collision_Streaming.md) — 演化与碰撞 Pull 模式（Gather-then-Collapse）
* [04. Relaxation Models](theory_manual/04_Relaxation_Models.md) — 松弛时间模型与编译期组合子碰撞架构
* [05. Boundary Conditions](theory_manual/05_Boundary_Conditions.md) — 边界条件映射与运行时的多态调度
* [06. Advanced Physics](theory_manual/06_Advanced_Physics.md) — 复杂物理模型（多相流、相容守恒相场 ZCS、SGS 大涡模拟、热对流）
* [07. Execution Pipeline & Data Flow](theory_manual/07_Execution_Pipeline.md) — 运行时执行管线、GPU sweep 编译及 MPI 多节点并行计算管线
