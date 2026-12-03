---
title: "Semi-Implicit Pairwise Descent for Nonlocal Continuum Mechanics"
authors:
  - "Xukun Luo"
  - "Xiao Cheng"
  - "Yuzhong Guo"
  - "Ying Qiao"
  - "Wencheng Wang"
  - "Xiaowei He"
category: "Animation & Simulation"
track: "Conference"
source: "arxiv"
institution: "Chinese Academy of Sciences"
tags:
  - "Hyperelasticity"
  - "Peridynamics"
  - "Finite Element Method"
  - "Contact and Friction"
  - "GPU"
  - "Hessian-Free Solver"
links:
  paper: "https://doi.org/10.1145/3829340.3842222"
---
## 一句话总结

把四面体 FEM 的运动方程改写成近场动力学（peridynamics）式的"粒子对之间的力"，只用一阶本构量 $$\boldsymbol{P}$$ 和 $$\boldsymbol{F}$$ 就能为每个顶点构造 3×3 正定系数矩阵，配合半隐式正负拆分和不依赖 SVD 的解析投影，得到一个不需要 Hessian、适合 GPU 并行的超弹性 + 接触摩擦求解器，在百万四面体规模的场景中做到实时。

## 研究背景

- 领域现状：超弹性体的隐式积分常写成优化问题求解。GPU 上流行的局部求解器包括对角 Hessian 的 Jacobi 预条件（Wang & Yang 2016）和 Vertex Block Descent（VBD，每个顶点解一个 3×3 Hessian 块）。
- 核心痛点：这些方法都要算四阶张量 $$\partial \boldsymbol{P}/\partial \boldsymbol{F} \in \mathbb{R}^{9\times 9}$$，计算量和寄存器占用都大，GPU 占用率因此偏低。顶点块 Hessian 不一定正定，VBD 不保证下降方向，高泊松比时会发散。正定投影一般又要做 SVD。接触这类不连续力也难以和弹性项统一处理。
- 本文 idea：借用近场动力学的非局部视角，把 FEM 单元力精确地拆成沿边的成对力 $$\boldsymbol{f}_{ij} = \boldsymbol{L}_{ij}(\boldsymbol{y}_j - \boldsymbol{y}_i)$$，系数 $$\boldsymbol{L}_{ij}$$ 只依赖 $$\boldsymbol{P}\boldsymbol{F}^{-1}$$。然后用逐次代入（successive substitution）迭代，每次固定 $$\boldsymbol{L}$$ 求解。接触和摩擦则建模成"虚拟四面体"上的各向异性弹性能，进入同一个框架。

## 方法

**整体框架**：每个时间步先做惯性预测和碰撞粗筛。随后进行若干次 Jacobi（或着色 Gauss–Seidel）迭代：每 4 次迭代更新一次碰撞窄检测并生成虚拟边界单元（VBE）；对所有真实四面体和虚拟四面体并行计算 $$\boldsymbol{F}$$、$$\boldsymbol{P}\boldsymbol{F}^{-1}$$ 及其正负解析拆分，把成对系数累加到每个顶点的梯度和 3×3 系数矩阵中；每个顶点独立解 3×3 线性系统得到方向，再做线搜索更新。

```mermaid
flowchart LR
  A["惯性预测 y*"] --> B["DCD 粗检测"]
  B --> C{"k mod 4 = 0?"}
  C -->|是| D["窄检测 + 构建虚拟边界单元 VBE"]
  C -->|否| E
  D --> E["并行遍历四面体与 VBE：算 F、PF⁻¹ 并解析拆分"]
  E --> F["累加梯度 g_i 与正部 L+ 到 A_i"]
  F --> G["逐顶点 3×3 求解 Δy = -A⁻¹g"]
  G --> H["线搜索更新 y"]
  H --> C
```

**关键设计**

1. **FEM 的非局部成对力改写**。作者证明，线性四面体的形函数梯度可以写成 $$\nabla N_i = -\sum_j \boldsymbol{K}_e^{-1}\boldsymbol{\xi}_{ij}$$，其中 $$\boldsymbol{K}_e = \sum_j \boldsymbol{\xi}_{ij}\otimes\boldsymbol{\xi}_{ij}$$ 是取常数权重的近场动力学形状张量。顶点力因此分解成三条边上的成对力。再利用单元内 $$\boldsymbol{F}_e^{-1}(\boldsymbol{y}_j-\boldsymbol{y}_i)=\boldsymbol{\xi}_{ij}$$，并用由 Gram 矩阵求出的标量几何权重 $$w_{ij,e}$$ 消掉 $$\boldsymbol{K}^{-1}$$，得到"成对张力张量" $$\boldsymbol{L}_{ij} = \sum_e w_{ij,e} V_e \boldsymbol{P}_e\boldsymbol{F}_e^{-1}$$。由于 $$w_{ij,e}=w_{ji,e}$$，该力满足牛顿第三定律。这套改写与标准 FEM 在理论上等价，不会出现传统近场动力学在边界处的邻域（horizon）截断误差。

2. **免 Hessian 的半隐式逐次代入**。在每次迭代中固定 $$\boldsymbol{L}=\boldsymbol{L}^k$$，每个顶点解 $$(\tfrac{m_i}{h^2}\boldsymbol{I}+\sum_j \boldsymbol{L}^{k+}_{ij})\Delta\boldsymbol{y}_i = -\nabla\mathcal{L}_i$$。沿用 Lu et al. 2023 的 SISSM 思路，$$\boldsymbol{L}$$ 被拆成正部和负部：正部隐式处理，放进左端系数矩阵；负部显式处理，只留在梯度里。拆分同时考虑几何权重 $$w$$ 的正负和 $$\boldsymbol{P}\boldsymbol{F}^{-1}$$ 的正负部分（$$w^+$$ 配正部、$$w^-$$ 配负部，进入 $$\boldsymbol{L}^+$$）。系数矩阵正定时，更新方向必为下降方向，配合线搜索即可保证收敛。

3. **免 SVD 的解析投影**。对各向同性超弹性材料有 $$\boldsymbol{P}\boldsymbol{F}^{-1} = 2\Psi_{I_1}\boldsymbol{I} + 2\Psi_{I_2}(I_1\boldsymbol{I}-\boldsymbol{F}^T\boldsymbol{F}) + J\Psi_J(\boldsymbol{F}\boldsymbol{F}^T)^{-1}$$。式中各矩阵项本身正定，因此只需看标量系数的符号，就能分出正定部分和负定部分。以 Stable Neo-Hookean 为例：$$J\ge 0$$ 时，$$(\boldsymbol{P}\boldsymbol{F}^{-1})^+ = \mu\boldsymbol{I}+\lambda J^2(\boldsymbol{F}\boldsymbol{F}^T)^{-1}$$，负部为 $$-(\mu+\lambda)J(\boldsymbol{F}\boldsymbol{F}^T)^{-1}$$；$$J<0$$ 时整体当作正部。$$J\to 0$$ 时用 $$\mathrm{adj}(\boldsymbol{F}\boldsymbol{F}^T)/\max(J^2,\epsilon^2)$$ 防止数值爆掉。

4. **接触与摩擦作为虚拟四面体上的各向异性弹性**。距离小于阈值 $$\hat d$$ 的点-面、边-边对会构造一个参考构型，使接触能和摩擦能在该构型下为零，并分别建立法向和切向两个虚拟四面体。法向能用纤维材料中的第四不变量 $$I_4=\lVert \boldsymbol{F}\boldsymbol{n}\rVert^2$$ 构造罚能；切向能结合 IPC 的平滑摩擦-速度关系与共旋形式的 $$I_4$$。两者的 $$\boldsymbol{P}\boldsymbol{F}^{-1}$$ 都有闭式表达和解析正负拆分。弹性、碰撞、摩擦因此存放在同一张单元列表里，用同一个 CUDA kernel 处理，只有 $$\boldsymbol{P}\boldsymbol{F}^{-1}$$ 的计算不同。法向和切向分开处理，保证接触力只沿法向、摩擦只沿切向，不会像基于体积约束的方法那样引入伪切向膨胀。

## 实验结果

主实验是 Twisting Beam 场景（97K 顶点、417K 四面体）中每次迭代的耗时分解。为排除图着色的影响，作者把本文方法和 VBD 都分别实现成 Jacobi 版和着色 Gauss–Seidel 版（RTX 5090，单精度）。

| 方法 | 弹性求解 (μs) | 碰撞求解 (μs) | 每次迭代总计 (μs) |
|------|--------------|--------------|------------------|
| Our-Jacobi | 80.4 | 60.7 | 147 |
| BlockJacobi | 133.2 | 64.9 | 205 |
| Our-GS | 323.2 | 101.7 | 430 |
| VBD | 485.6 | 99.9 | 590 |

在弹性求解部分，Our-Jacobi 的耗时是 BlockJacobi 的 0.60 倍，Our-GS 是 VBD 的 0.67 倍。主要原因是寄存器占用：VBD 的瓶颈 kernel 每线程需要 102 个寄存器（仅 dPdF 就至少占 81 个），占用率 33.3%；本文只需 56 个，占用率 66.7%。

其他实验：
- **收敛对比**：Baby Dragon 模型（9K 顶点、38K 四面体）先压缩再释放，单步 $$h=33$$ ms，对比了 GD、Newton、Jacobi 预条件、VBD、BlockJacobi 及各自的 Chebyshev 加速版本。按迭代次数算，本文收敛比 VBD/BlockJacobi 慢；按墙钟时间算，本文总收敛时间更短，作者给出约比 VBD 快 1.6 倍。本文投影所需的线搜索回退很少，所以 Jacobi 版反而优于 GS 版，这与 BlockJacobi 被线搜索拖慢的情况相反。
- **正定性**：高泊松比（$$\nu>0.48$$）且大变形时，不做正定处理的 VBD 会发散，本文保持稳定。在 $$\nu=0.499$$ 的拉伸、压缩、弯曲测试中，解析投影大多数迭代都接受满步长 $$\alpha=1$$。三种模式下，它的每帧平均耗时都低于特征值截断（clamp）和绝对值特征投影（absolute）：截断投影的耗时是本文的 1.43 到 1.93 倍，绝对值投影是 1.24 到 1.63 倍。
- **规模与稳定性**：28 只兔子（1.03M 四面体）撞箱壁，平均每步约 3 ms（$$h=3$$ ms）。81 根面条落入碗中（1.8M 四面体、697K 顶点），活跃接触对超过一百万。随机初始化位置、极度压扁、强烈拉伸等恢复测试均保持稳定。
- **与近场动力学对比**：带孔方板拉伸测试中，传统近场动力学在孔边缘出现非物理的速度不连续，本文结果与 Newton 求解的标准 FEM 一致。

## 亮点与局限

- 亮点：
  - 用"FEM 等价于常权重近场动力学"这个观察，把需要 $$\partial\boldsymbol{P}/\partial\boldsymbol{F}$$ 的二阶信息换成只需 $$\boldsymbol{P}\boldsymbol{F}^{-1}$$ 的 3×3 运算，同时保留了 FEM 的精度。
  - 解析正负拆分不需要 SVD，就能保证每个顶点的局部矩阵正定，下降方向因此有理论保证，比 VBD 在高泊松比下更稳。
  - 接触和摩擦以虚拟四面体的形式统一进弹性 kernel，实现简洁，GPU 占用率高，适合 Jacobi 式全并行。
- 局限：
  - 接触采用罚函数形式，不能严格防止穿透，且依赖网格分辨率，可能产生伪接触力。作者把与 IPC 障碍函数和 CCD 结合列为未来工作。
  - 虽然借用了非局部视角，目前仍不支持断裂模拟，而断裂正是近场动力学原本的强项。
  - 每次迭代的收敛率低于带 Hessian 的方法，优势来自单次迭代更便宜。迭代数受限、刚度很高的场景下，最终精度和时间如何权衡还值得进一步看。
  - 解析投影依赖各向同性超弹性的不变量形式，推广到各向异性材料需要另行推导。

## 延伸思考

- 本文的系数矩阵 $$\boldsymbol{L}^+$$ 可以看成一种"免 Hessian 预条件子"，与 Liu et al. 2017 的拟牛顿方法、Lu & Hu 2025 的 RID 属于同一思路：用较便宜的曲率近似换取更高的并行吞吐。值得追问的是，能否在 $$\boldsymbol{L}^+$$ 的基础上叠加 L-BFGS 一类的低秩修正，以较低代价补回部分收敛率。
- 成对力的表达天然适合处理不连续。如果允许删除超过临界应变的"边"，也就是给 $$w_{ij,e}$$ 加上断键判据，或许能在 FEM 精度的框架内自然支持断裂，这正是作者提到的缺口。
- 虚拟四面体统一接触的做法与 Air Meshes、Wang et al. 2023 的两向 CCD 有联系。若换成 IPC 的障碍能，只要其 $$\boldsymbol{P}\boldsymbol{F}^{-1}$$ 也能解析拆分，就有可能兼顾无穿透保证和本文的 GPU 效率。
