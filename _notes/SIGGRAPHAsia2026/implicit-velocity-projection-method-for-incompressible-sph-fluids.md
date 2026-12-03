---
title: "Implicit velocity projection method for incompressible SPH fluids"
authors:
  - "Min Hyung Kee"
  - "Jinhyung Ahn"
  - "Sehyun Park"
  - "Kiwon Um"
  - "JungHyun Han"
category: "Animation & Simulation"
track: "Conference"
source: "author-page"
institution:
  - "Korea University"
  - "Yonsei University"
  - "Télécom Paris"
tags:
  - "SPH"
  - "Fluid Simulation"
  - "Incompressibility"
  - "Pressure Solver"
  - "Conjugate Gradient"
links:
  paper: "https://doi.org/10.1145/3829340.3842220"
  project: "https://minh702.github.io/implicit-velocity-projection/"
---
## 一句话总结
把 SPH 压力求解中常用的投影松弛 Jacobi（PRJ）迭代重新解释为"速度向密度约束流形的显式不动点投影"，再改写成隐式版本，使松弛系数可以取 $$\omega \gg 1$$（如 10~100），外层迭代次数大幅减少，在大时间步、严格密度误差容限和大规模场景下都比 IISPH / DFSPH 更稳更快。

## 研究背景
- 领域现状：图形学中不可压 SPH 流体的主流做法是求解压力泊松方程（PPE），代表方法有 PCISPH、IISPH、DFSPH。它们本质上都是在固定粒子位置下，把中间速度反复投影到"在速度上线性化的恒密度约束"上，求解器基本都用 PRJ（带非负截断的松弛 Jacobi）。
- 核心痛点：Jacobi 迭代本身收敛慢；为了稳定，松弛系数通常保守地取 $$\omega = 0.5$$（欠松弛），进一步拖慢收敛。$$\omega$$ 稍大（如 1.0）就会出现噪声、时间振荡甚至爆炸。时间步变大或误差容限变严时，IISPH / DFSPH 容易不收敛。另一条路线 PBF 在位置上投影，大步长下很稳，但每次迭代都要重算密度和梯度，开销大。
- 本文 idea：把 PRJ 的一次迭代看成显式的速度更新 $$\boldsymbol{M}(\boldsymbol{v}^{l+1}-\boldsymbol{v}^{l}) + \Delta t \boldsymbol{J}^\top \boldsymbol{\lambda}(\boldsymbol{v}^{l}) = 0$$，把其中的 $$\boldsymbol{\lambda}(\boldsymbol{v}^{l})$$ 换成 $$\boldsymbol{\lambda}(\boldsymbol{v}^{l+1})$$ 得到隐式更新，类似隐式积分对刚性系统的作用，从而允许强过松弛。

## 方法
**整体框架**：每个时间步先算非压力力得到中间速度 $$\boldsymbol{v}^*$$，并预计算约束值 $$\boldsymbol{c}$$、密度梯度雅可比 $$\boldsymbol{J}$$ 和对角矩阵 $$\boldsymbol{D}^{-1}$$（整步复用）。然后做若干"外层迭代"，每次外层迭代解一个对称正定线性系统得到速度增量 $$\Delta\boldsymbol{v}^l$$（内层用无矩阵 CG），直到平均密度误差低于阈值。

```mermaid
flowchart LR
  A["邻域搜索 + 非压力力"] --> B["中间速度 v*"]
  B --> C["预计算 c, J, D⁻¹"]
  C --> D["外层迭代: 线性化隐式更新"]
  D --> E["内层: 无矩阵 CG 求 Δv"]
  E --> F{"平均密度误差 < ηρ0 ?"}
  F -- 否 --> D
  F -- 是 --> G["更新速度与位置"]
```

**关键设计**

1. **把 PRJ 看成显式速度投影（EP）**。恒密度问题可写成约束优化：在质量度量下让速度尽量接近 $$\boldsymbol{v}^*$$，同时满足线性化约束 $$\boldsymbol{c} + \Delta t \boldsymbol{J}\boldsymbol{v} \le 0$$。把它拆成一串子问题，每个子问题做一步 PRJ：先算残差 $$\boldsymbol{r}^l = \boldsymbol{c} + \Delta t\boldsymbol{J}\boldsymbol{v}^l$$，再用 $$\boldsymbol{\lambda}^l = \frac{\omega}{\Delta t^2}\boldsymbol{D}^{-1}\boldsymbol{\phi}(\boldsymbol{r}^l)$$ 得到乘子（$$\boldsymbol{\phi}$$ 把负值截为 0，防止拉伸不稳定），最后更新速度。作者指出这正是一个显式不动点迭代，实验上 EP 与 IISPH 的耗时几乎一样，印证二者在算法上等价。

2. **隐式化 + 线性化**。将乘子改为在未知的下一速度处取值，对 $$\boldsymbol{\lambda}$$ 做一阶 Taylor 展开，得到关于 $$\Delta\boldsymbol{v}^l$$ 的线性系统：
   $$\left(\boldsymbol{M} + \omega \boldsymbol{J}^\top \boldsymbol{D}^{-1} \frac{\partial \boldsymbol{\phi}}{\partial \boldsymbol{r}} \boldsymbol{J}\right)\Delta\boldsymbol{v}^l = -\Delta t \boldsymbol{J}^\top \boldsymbol{\lambda}(\boldsymbol{v}^l)$$
   其中 $$\partial\boldsymbol{\phi}/\partial\boldsymbol{r}$$ 是对角的 Heaviside 矩阵，只保留当前被压缩（活跃）的约束。$$\omega$$ 进入了系统矩阵，相对质量矩阵起"投影刚度"的作用，所以取很大也不会发散，只会让每步投影更"硬"。

3. **无矩阵 CG 内层求解**。系统矩阵对称正定，可用 CG；不显式组装矩阵，$$\boldsymbol{J}$$、$$\boldsymbol{D}^{-1}$$、$$\boldsymbol{c}$$ 每帧只算一次。$$\omega$$ 越大，外层迭代越少、但 CG 条件数变差、内层迭代变多，因此存在折中：经验最优 $$\omega \in \{10, 10^2\}$$。

4. **两级终止条件**。外层看平均截断密度误差 $$c_{avg} < \eta\rho_0$$；内层看线性残差 $$\le \eta_{cg}$$。实验表明更紧的 $$\eta_{cg}$$（$$10^{-6}$$）虽然增加单次内层迭代，但显著减少外层迭代，总内层迭代数几乎不变，整体更快。

## 实验结果
所有方法在 NVIDIA Warp 中实现，RTX 4090 上运行，默认密度误差容限 0.1%。主实验选 Fluid Pillar 的规模扩展测试（每单位时间步密度求解耗时，单位 ms；IP 取 $$\omega = 10$$）：

| 流体粒子数 | IP 外层迭代 | IP 耗时 | IISPH 迭代 | IISPH 耗时 | DFSPH 迭代 | DFSPH 耗时 |
|------|------|------|------|------|------|------|
| 50K | 2.0 | 8.0 | 15.5 | 6.8 | 10.2 | 4.5 |
| 100K | 2.1 | 15.1 | 28.5 | 23.5 | 18.6 | 15.1 |
| 200K | 3.3 | 39.6 | 54.9 | 82.6 | 38.2 | 57.2 |
| 300K | 4.7 | 78.7 | 79.2 | 182.8 | 60.9 | 140.4 |
| 400K | 6.0 | 131.1 | 101.8 | 292.0 | 84.0 | 240.4 |

小规模（50K）时 IP 反而比 DFSPH / IISPH 慢，规模越大优势越明显：粒子数增加 8 倍，IP 耗时涨约 16 倍，DFSPH 涨约 53 倍。IP 的外层迭代数增长很缓。

其他实验：
- **松弛系数**：$$\omega = 1.0$$ 时 IISPH 爆炸、EP 出现噪声和振荡；IP 在 $$\omega$$ 取 0.5 到 $$10^3$$ 时都稳定，$$\omega \ge 10$$ 时平均只需约 2 次外层迭代。Fluid Pillar 中 IP 每步 15.1 ms，IISPH 26.5 ms，EP（$$\omega=0.5$$）26.9 ms。
- **大时间步**（Dam Break，97K 粒子）：$$\Delta t > 4$$ ms 时 IISPH 和 DFSPH 在 $$10^4$$ 次迭代内不收敛，IP 在 8 ms 下仍稳定。
- **严格容限**（Stack，315K 粒子，含隐式黏性与表面张力）：容限 $$10^{-5}$$ 时只有 IP 收敛；$$10^{-4}$$ 时 DFSPH 也能收敛，但迭代数在强压缩帧出现尖峰。
- **展示场景**（Hollow Tree，978K 流体粒子 + 1.75M 边界粒子）：IP 每单位时间步 811 ms，DFSPH 1515 ms。
- **与 PBF 对比**：小步长下 PBF 每步 54.8 ms，约为 IP（15.1 ms）的 3.6 倍；$$\Delta t = 8$$ ms 时 IP 17.38 ms，PBF 34.60 ms。但 $$\Delta t$$ 增至 16 ms 时 IP 失稳，PBF 到 24 ms 仍稳定（代价是每步超过 760 次迭代）。

## 亮点与局限
- 亮点：
  - 视角简洁：把 IISPH 这类 PRJ 求解器统一解释成显式速度投影，"显式改隐式"这一步自然且容易移植到现有 SPH 框架。
  - 改动集中在压力求解器内部，仍沿用每帧只算一次 $$\boldsymbol{J}$$ 的速度型框架，每次迭代开销低于 PBF。
  - 在大时间步、严格容限、大规模三个压力场景下都给出了与 IISPH / DFSPH 的系统对比，并如实报告小规模时更慢、大步长不如 PBF 的结果。
- 局限：
  - $$\omega$$ 靠经验选取（10~100），最优值随帧甚至随外层迭代变化，没有自适应策略。
  - 内层 CG 是主要瓶颈；作者试过 Jacobi 预条件，没有明显收益，更强的预条件（如多重网格）尚未探索。
  - 约束仍在速度上线性化，步长足够大时线性化失真，稳定步长上限低于 PBF。
  - 实验只覆盖单相流体与单向固体边界耦合，未涉及多相或双向刚体耦合。

## 延伸思考
- 这和隐式积分处理刚性力的思路一致：把"迭代求解器的松弛步"当作一个可隐式化的伪时间动力系统。同样的方法可以用于其他基于 Jacobi / Gauss-Seidel 投影的求解器，例如 PBD/XPBD 的约束投影、DFSPH 的散度求解，作者也提到要扩展到可变形体碰撞处理。
- 外层是带活跃集更新的类 Newton 迭代，本质接近半光滑 Newton 或主动集方法求解非负约束 QP。和 Probst & Teschner 的非光滑非线性 CG、以及直接用 QP/LCP 求解器相比，收敛性质如何，值得进一步比较。
- 可以试着把 $$\omega$$ 与 CG 精度做联合自适应（例如按外层残差下降率调整），或把多个外层迭代合并成一个带 warm start 的 Newton-Krylov 求解。
- 速度型与位置型方法各占一段步长区间，能否在大步长时局部切换到位置约束（或在外层迭代中周期性重算 $$\boldsymbol{J}$$）以兼顾二者，是一个自然的追问。
