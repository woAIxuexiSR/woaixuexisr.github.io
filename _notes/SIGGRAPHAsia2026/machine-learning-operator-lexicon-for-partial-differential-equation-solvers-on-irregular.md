---
title: "Machine Learning Operator Lexicon for Partial Differential Equation Solvers on Irregular and Sparse Domains"
authors:
  - "JaeHyun Lee"
  - "Eftychios Sifakis"
category: "Animation & Simulation"
track: "Conference"
source: "author-page"
institution:
  - "University of Wisconsin-Madison"
  - "NVIDIA"
tags:
  - "PDE Solver"
  - "Sparse Grid"
  - "Multigrid"
  - "Fluid Simulation"
  - "Adjoint Method"
  - "Convolution"
links:
  paper: "https://doi.org/10.1145/3829340.3842319"
  project: "https://research.nvidia.com/labs/prl/publication/lee2026lexicon/"
---

## 一句话总结

把网格上二阶线性椭圆 PDE 的离散求解器拆成卷积、掩码、平移、逐点运算和归约这套机器学习算子"词汇"，在不训练任何网络的前提下，用 PyTorch / fVDB 写出支持不规则边界、稀疏域、多重网格、Krylov 和伴随求导的无矩阵求解器，并借此定位出稀疏卷积这一后端瓶颈加以优化。

## 研究背景

- 领域现状：图形学里的 PDE 求解器（压力投影、扩散、几何处理）大多仍用稀疏线性代数、BLAS 原语和手调 kernel 编写；稀疏域依赖 SPGrid、Taichi、OpenVDB 等专用数据结构或 DSL。与此同时，硬件和软件栈的优化重心已经转向 ML 负载，卷积、池化、归约成了最受优化的算子。
- 核心痛点：ML 张量框架擅长规则、均匀的计算，而实际 PDE 求解要处理稀疏域、不规则边界、混合边界条件和空间变化的模板。PhiFlow 这类可微框架提供了高层流体算子，但没有把构造椭圆求解器所需的低层算子（边界修正、对角、转置、网格间传递）作为通用接口暴露出来，稀疏执行也不是其设计重点。
- 本文 idea：不去"学"一个求解器，而是把既有数值离散精确地改写成 ML 算子流水线：主体用统一模板卷积，所有边界复杂性都隔离到局部的掩码、平移和逐点修正里。这样求解逻辑与数据表示解耦，同一套代码可跑在稠密张量和稀疏 active-set 后端上，同时自动可微。

## 方法

整体框架：在节点中心的笛卡尔网格上离散 $$L(u)=\nabla\cdot(\alpha\nabla u)+\omega\cdot\nabla u+\sigma u=f$$（Robin 边界 $$au+b\partial_n u=g$$），节点分为内部 $$\mathcal{I}$$、外部 $$\mathcal{E}$$、Dirichlet 边界 $$\mathcal{D}$$ 和自然边界 $$\mathcal{N}$$。先定义只在内部有效的统一算子，再加上局部边界修正，最后组装成算子作用 $$u\mapsto Lu$$；在此基础上扩展出对角、转置、网格间传递和流体算子，并针对稀疏后端做适配与 kernel 优化。

```mermaid
flowchart LR
  A["PDE + 边界条件"] --> B["笛卡尔网格离散 + 节点分类"]
  B --> C["统一算子: 卷积 + 逐点系数"]
  B --> D["边界修正: 掩码 + 平移 + 对角项"]
  C --> E["算子作用 u -> Lu"]
  D --> E
  E --> F["扩展词汇: 对角 / 转置 / 限制与延拓 / 流体算子"]
  F --> G["多重网格, MGPCG, BiCGSTAB, 伴随求导"]
  G --> H["稠密 PyTorch 或稀疏 fVDB 后端"]
```

关键设计：

1. **统一算子 + 局部边界修正**。先用乘积法则把扩散项改写成非散度形式 $$\alpha\nabla^2 u+(\nabla\alpha+\omega)\cdot\nabla u+\sigma u$$，令 $$\omega_{\text{eff}}=\nabla\alpha+\omega$$，这样只需拉普拉斯和梯度两种固定模板。用计算掩码 $$m_{\text{comp}}=m_{\mathcal{I}\cup\mathcal{N}}$$ 把非计算节点清零后做卷积，得到统一算子 $$L_0u=\boldsymbol{\alpha}(K_{\nabla^2}*u_{\text{comp}})+\boldsymbol{\omega}_{\text{eff}}\cdot(K_{\nabla}*u_{\text{comp}})+\boldsymbol{\sigma}u_{\text{comp}}$$。Dirichlet 节点按线性性把"本该读到的边界值"单独卷一次，作为与 $$u$$ 无关的右端项预先算好。Neumann/Robin 节点则用中心差分把越界读取 $$u_{i+p}$$ 替换为 $$u_{i-p}-\frac{2ha_i}{b_i}u_i+\frac{2h}{b_i}g_i$$，即"反射读取 + 局部对角修正 + 仿射项"。用 fetch 平移算子 $$S_p$$ 和方向掩码 $$m_p=m_{\mathcal{N}}(S_p m_{\mathcal{E}})$$ 把这一替换写成纯算子形式。这样主体模板保持均匀，边界复杂性全部落到掩码、平移和逐点乘法上，正好对应 ML 库已有的原语。

2. **扩展算子词汇以支撑完整求解器**。仅有 $$Lu$$ 只够跑基础 Krylov。加权 Jacobi 需要对角 $$D$$，它可直接由模板中心权重和自然边界修正的局部对角项闭式算出并缓存；红黑 Gauss-Seidel 用交替颜色掩码实现，避免原地更新。转置 $$L^\top$$ 由"卷积转置为翻转模板、平移转置为反向平移、掩码与逐点乘不变"直接得到，用于 BiCG 类方法和伴随求导。多重网格的限制算子是步长 2 的固定卷积（类似池化），延拓是步长 2 的转置卷积（类似上采样），整个 V-cycle 仍然无矩阵，作者附带的 Poisson 多重网格 PyTorch 实现只有 77 行。

3. **伴随求导替代展开求导**。对参数化系统 $$L(\theta)u=\tilde f$$，解伴随方程 $$L^\top\boldsymbol{\lambda}=\partial\mathcal{L}/\partial u$$，再通过对正向算子做一次反向传播得到 $$\partial\mathcal{L}/\partial\theta=-\boldsymbol{\lambda}^\top(\partial L/\partial\theta\,u)$$。这样不必展开迭代求解器：作者展示了直接用自动微分展开 BiCGSTAB 会因状态相关系数和除法导致梯度爆炸，而伴随解稳定且与解析梯度吻合。

4. **流体算子与稀疏域适配**。MAC 网格上齐次 Neumann 固壁条件让外部压力等于内部压力，边界修正退化成"每个单元相邻固体面计数"这一可缓存的对角项 $$\boldsymbol{\sigma}_{\text{obs}}=\sum_p m_p$$；半拉格朗日平流额外引入一个采样算子。迁移到 fVDB 时，用稀疏卷积的 target grid 取代掩码：主体模板只在活跃域求值，边界修正只在边界邻接节点求值。作者指出通用稀疏卷积对 PDE 不划算：PDE 模板很稀（3D 拉普拉斯只有 7 个非零项，却要遍历 27 个偏移的 kernel map），且标量场的 batch 和通道数都是 1，计算受内存带宽限制。为此他们写了模板特化的 CUDA kernel：每个线程块处理一个 $$8^3$$ 叶节点，先把周围 27 个叶指针缓存到共享内存，再加载一圈 halo 组成 $$10^3$$ 稠密 tile，模板的非零项在编译期展开。同一模板复用于拉普拉斯、梯度、散度及其 MAC 变体。

## 实验结果

主实验是稀疏 MAC 网格烟雾基准：$$384^3$$ 域、2965 万活跃单元，CG 200 次迭代，MacCormack 平流，RTX A6000，单位毫秒，括号内为相对 768 GB/s 峰值带宽的有效带宽。

| 组件 | 本文（朴素 fVDB 卷积） | 本文（优化卷积） | Taichi |
|------|------|------|------|
| 散度 | 229.86 (0%) | 4.51 (14%) | 3.96 (16%) |
| 拉普拉斯 | 173.59 (0%) | 1.79 (17%) | 5.79 (5%) |
| 梯度 | 286.58 (0%) | 5.49 (11%) | 7.75 (8%) |
| 密度平流 | 100.25 | 100.18 | 20.53 |
| 速度平流 | 376.15 | 376.01 | 28.22 |
| 压力投影 | 36373.58 | 1393.13 | 5489.16 |
| 完整一步 | 37012.03 | 1887.51 | 5541.04 |

优化后拉普拉斯比 Taichi 快 3.2 倍，压力投影和完整一步分别快 3.9 倍和 2.9 倍；卷积在单步耗时中的占比从主导降到约 11%。不过平流仍比 Taichi 慢数倍，作者也把稀疏平流列为后续优化目标。

其余实验：
- 稠密 $$256^3$$ 基准（均用 PyTorch 后端并开 JIT）中，本文比 PhiFlow 快 39.5 倍，但比手调的 Taichi 慢 2.2 倍。作者明确说明这个差距主要来自 PhiFlow 的中间张量创建和框架抽象开销，不代表数值公式本身更优。
- 在 $$129^3$$ 混合 Dirichlet/Robin 边界的 3D Poisson 验证中，多重网格和多重网格预条件 BiCGSTAB 每次迭代把相对残差降低约一个数量级，收敛到机器精度并与解析解吻合；平稳迭代和无预条件 Krylov 则停滞。
- 显存随活跃单元从 0.6M 增至 70.3M，峰值从 0.24 GiB 增至 28.92 GiB。
- 应用包括：$$1024^3$$ 网格上的稀疏烟雾（醒酒器场景 7.5% 活跃；三叶结域约 0.1% 活跃、126 万体素）；大卫像冷却模拟（向后欧拉对流扩散，空间变化导热系数，入口 Dirichlet、绝热壁 Neumann、出口 Robin 的混合边界）；简化的 EIT 式系数反演；以及基于伴随法优化初速度、使 $$256^2$$ 烟雾终帧匹配 SIGGRAPH 标志的反向流体控制。

## 亮点与局限

- 亮点：
  - 边界处理被统一成"均匀模板 + 局部掩码/平移修正"，Dirichlet、Neumann、Robin 共用一套推导，对角和转置都能闭式得到；
  - 求解逻辑与数据表示解耦，同一份代码可跑稠密 PyTorch 和稀疏 fVDB（作者称稀疏流体求解器约 200 行），并天然继承自动微分；
  - 伴随求导绕开了展开 Krylov 迭代的梯度爆炸问题，内存和稳定性都更好；
  - 算子视角把性能瓶颈精确定位到"低通道稀疏模板卷积"，一个可复用的特化 kernel 就让压力投影超过 Taichi。

- 局限：
  - 只针对二阶线性椭圆算子及其子问题，平流等非椭圆部分要另配采样算子，且稀疏平流目前明显慢于 Taichi；
  - 笛卡尔离散带来阶梯状边界，尚未支持 ghost fluid 或 cut-cell；
  - 仅限稠密/稀疏笛卡尔网格，扩展到非结构网格需要新的 gather/scatter 原语；
  - 稠密场景仍比手调 Taichi 慢约 2 倍，作者也不打算替代 Taichi、Warp 这类通用 GPU 编程系统；
  - 稀疏流体示例都在预先固定的域拓扑上运行，动态变化的活跃集未做评估。

## 延伸思考

这篇工作延续了"把 PDE 求解器映射到当代主流计算底座"的老传统（早期 GPU 着色器、CUDA 模板、TPU），这次的底座是 ML 张量栈。它和 MgNet 等"多重网格启发的神经网络"方向正好相反：后者用数值结构设计网络，本文用网络算子执行数值方法，因此两者可以自然结合。作者也提到可以在保持数值求解器为主干的前提下嵌入学习型预条件器或学习型上采样。值得追问的是：特化稀疏卷积 kernel 的思路能否回馈到 fVDB 等库，成为面向 PDE 的通用低通道模板原语？稀疏半拉格朗日采样作为当前最大瓶颈，能否用同样的叶级共享内存 tile 策略加速？另外，伴随求导加上可微稀疏后端，为大规模稀疏域上的反向设计（形状优化、流体控制、参数辨识）提供了一个写起来很轻量的平台，但需要动态拓扑（如自由液面）时，掩码与 target grid 的重建开销会成为新问题。
