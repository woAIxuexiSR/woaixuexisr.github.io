---
title: "DiffPhD: A Unified Differentiable Solver for Projective Heterogeneous Materials in Elastodynamics with Contact-Rich GPU-Acceleration"
authors:
  - "Shih-Yu Lai"
  - "Sung-Han Tien"
  - "Jui-I Huang"
  - "Yen-Chen Tseng"
  - "Yi-Ting Chiu"
  - "Siyuan Luo"
  - "Ziqiu Zeng"
  - "Fan Shi"
  - "Peter Yichen Chen"
  - "Tiantian Liu"
  - "Yu-Lun Liu"
  - "Bing-Yu Chen"
category: "Animation & Simulation"
track: "Journal"
source: "arxiv"
institution:
  - "National Taiwan University"
  - "MoonShine Animation Studio"
  - "National University of Singapore"
  - "The University of British Columbia"
  - "National Yang Ming Chiao Tung University"
tags:
  - "Differentiable Simulation"
  - "Projective Dynamics"
  - "Heterogeneous Material"
  - "Neo-Hookean"
  - "Frictional Contact"
  - "GPU"
links:
  paper: "https://doi.org/10.1145/3842497"
  code: "https://github.com/Akinesia112/DiffPhD"
---

## 一句话总结

在 DiffPD 的可微投影动力学（PD）框架上，把逐单元刚度写进全局矩阵、把信赖域特征值过滤搬到反向传播的 prox-map Hessian 上，再让一个稀疏逆因子在 GPU 上同时服务前向、接触和反向三个阶段，使刚度差达 100× 的异质 Neo-Hookean 软体在密集摩擦接触下也能稳定、快速地求梯度。

## 研究背景

- 领域现状：可微软体仿真是系统辨识、轨迹优化和 Real2Sim 的基础。投影动力学（Projective Dynamics，把非凸弹性能换成"逐单元投影 + 全局二次"交替求解的局部-全局方法）的全局矩阵 $$\boldsymbol{A}$$ 与状态无关，只需分解一次；DiffPD 利用这一点让反向传播也复用这个分解。
- 核心痛点：现实场景常同时出现三件事。其一是材料异质，同一网格内杨氏模量差一到两个数量级，使 $$\boldsymbol{A}$$ 病态、迭代停滞、梯度不可靠。其二是 Neo-Hookean 超弹性在高泊松比和大体积变化下 Hessian 不定，而"钳位"与"取绝对值"两种特征值过滤谁更好取决于状态。其三是密集接触，反向要反复用 $$\boldsymbol{A}^{-1}$$ 乘接触雅可比，分解的摊销优势变成每次迭代的瓶颈。现有工具各管一块：FBA 有稀疏逆和 Signorini–Coulomb 接触但只有前向；可微 IPC 有端到端梯度但比 PD 慢一个数量级；DiffPD 只在均质 corotated 情形下保持梯度。
- 本文 idea：把 $$\boldsymbol{A}$$ 当作所有昂贵运算（前向全局步、接触 Delassus 算子、反向伴随）的共同骨干，围绕"让 $$\boldsymbol{A}$$ 便宜可逆、对刚度差稳健"组织整个求解器。作者认为难点在于集成：信赖域过滤、Type-II Anderson 加速、FBA 稀疏因子各自的设计假设会被另外两者破坏，需要逐一改造才能拼到一起。

## 方法

整体框架：每个时间步先用按刚度加权（并折入阻尼）的 $$\boldsymbol{A}$$ 做一次嵌套剖分稀疏逆分解 $$\boldsymbol{A}^{-1}=\boldsymbol{S}^T\boldsymbol{S}$$ 并常驻 GPU。前向做 PD 局部-全局迭代，并联接触 NCP 求解，用有界窗口 Anderson 加速和双门限判收敛。反向在收敛解上做伴随求解，只在这里对 Neo-Hookean prox-map Hessian 施加状态自适应的信赖域过滤。前向、接触和反向全部复用同一对因子，只有拓扑、材料或阻尼系数改变时才重新分解。

```mermaid
flowchart LR
  A["逐单元杨氏模量 E_e"] --> B["组装 A: w_e ∝ μ_e, 阻尼 β_e ∝ μ_e"]
  B --> C["METIS 嵌套剖分 -> A^-1 = S^T S, 常驻 GPU"]
  C --> D["前向: PD 局部步 + 全局两次 SpMV"]
  D --> E["Signorini-Coulomb NCP 接触 (Delassus = (SJ^T)^T(SJ^T))"]
  E --> F["有界窗口 Anderson 加速 + 双门限收敛"]
  F --> G["反向: 信赖域过滤 prox-map Hessian"]
  G --> H["KKT 伴随系统, 复用同一 S"]
  H --> I["梯度: 初始状态 / 外力 / 驱动 / E_e"]
```

关键设计：

1. **刚度感知的投影组装，异质性只进 $$\boldsymbol{A}$$，不进局部 prox**。逐单元 PD 权重取 $$w_e=\bar{k}(\mu_e,\lambda_e,\varepsilon_\sigma)\propto\mu_e$$，于是 $$\boldsymbol{A}=\boldsymbol{M}/h^2+\sum_e w_e V_e\boldsymbol{G}_e^T\boldsymbol{G}_e$$ 在组装时就带上了材料分布。局部步的 Neo-Hookean 近端映射（逐单元在主伸长空间做 Newton）却统一用全网格平均的 $$\bar{\mu},\bar{\lambda},\bar{k}$$。原因是：若局部步用逐单元参数，软硬交界处易反转的单元会让 prox-map Hessian 变得不定，投影结果在迭代间来回振荡，Anderson 加速再把它放大成整网格的振荡。只经 $$\boldsymbol{A}$$ 路由则每个单元跑同一个局部映射，不动点迭代保持收缩。PD 右端项也有意不含弹性力，由 $$\boldsymbol{A}$$ 吸收主导的线性刚度。

2. **前向：有界窗口 Anderson 加速 + 双门限收敛**。PD 不动点在刚硬 Neo-Hookean 材料上线性收敛很慢，作者用带 Tikhonov 正则的 Type-II Anderson 加速。当混合系数 $$\lVert\boldsymbol{\gamma}^*\rVert_2>10$$ 时丢弃历史、退回普通 PD 步。窗口在异质网格上默认 $$m=1$$（单步动量），在均质网格上取 $$m=5$$：不同区域的迭代曲率相差数个数量级，宽历史外推出的平均趋势会偏向软区，激发跨区振荡。收敛判据要求位置步长和 PD 右端残差 $$\boldsymbol{b}$$ 的相对变化同时达标，从而避免第 0 步步长过小时，以及接触状态切换时 Anderson 停在非不动点上时的误判。

3. **反向：在 prox-map Hessian 上做状态自适应信赖域过滤**。反向用隐函数定理求 $$\partial\boldsymbol{p}_e^*/\partial\boldsymbol{F}_e$$ 时要对 $$\boldsymbol{H}^{prox}_e=\boldsymbol{H}_\psi(\boldsymbol{\sigma}^*)+\bar{k}\boldsymbol{I}$$ 求逆，它在高泊松比或接近反转时会不定，导致伴随方向不是下降方向。作者构造混合 $$\tilde{\boldsymbol{H}}^{prox}_e(\tau)=(1-\tau)\boldsymbol{H}^{prox}_e+\tau\lvert\boldsymbol{H}^{prox}_e\rvert$$：$$\tau=0$$ 是不过滤，$$\tau=\tfrac{1}{2}$$ 等价于特征值钳位，$$\tau=1$$ 是取绝对值。用最后一次收敛的 PD 增量 $$\Delta\boldsymbol{q}^*$$ 算信赖域比 $$\rho=\Delta\Phi_{act}/\Delta\Phi_{mod}$$，其中二次模型 $$\Delta\Phi_{mod}=\tfrac{1}{2}\lvert(\Delta\boldsymbol{q}^*)^T\boldsymbol{A}\Delta\boldsymbol{q}^*\rvert$$ 直接复用常量 $$\boldsymbol{A}$$，多一次 SpMV 即可。若 $$\lvert\rho-1\rvert\le 0.1$$ 取 $$\tau^*=\tfrac{1}{2}$$，否则取 $$\tau^*=1$$。这一过滤只放在反向里：任何前向修改都会让局部映射偏离原函数，破坏 Anderson 加速依赖的不动点假设。

4. **统一 GPU 流水线：一个持久稀疏逆因子贯穿三阶段**。沿用 FBA：$$\boldsymbol{P}\boldsymbol{A}\boldsymbol{P}^T=\boldsymbol{L}\boldsymbol{D}\boldsymbol{L}^T$$，$$\boldsymbol{S}=\mathrm{diag}(d_i^{-1/2})\boldsymbol{L}^{-1}\boldsymbol{P}$$。在 METIS 排序下 $$\boldsymbol{S}$$ 的非零元约占 $$n_v^2$$ 的 2–3%，任何 $$\boldsymbol{A}^{-1}\boldsymbol{v}$$ 都是两次 SpMV，按坐标轴各存一对因子。接触 Delassus 算子 $$\boldsymbol{W}=\boldsymbol{J}\boldsymbol{A}^{-1}\boldsymbol{J}^T=(\boldsymbol{S}\boldsymbol{J}^T)^T(\boldsymbol{S}\boldsymbol{J}^T)$$ 用两次 SpMM 得到，作者特别强调要用保持稀疏模式的批量 SpMM。他们发现 cuSPARSE 默认算法在单位脉冲右端上会退化成近对角矩阵，前向画面看不出问题，却会悄悄破坏反向梯度。接触用 FBA 的 Fischer–Burmeister 形式 Signorini–Coulomb NCP，$$K\times K$$ 小系统用稠密 LDLT 求解。反向的块 KKT 伴随系统同样复用这对因子；无接触时整个反向退化为一次两 SpMV 调用。作者测得 MAS 这类代数预条件器在同等精度下反而更慢，因为 $$\boldsymbol{S}^T\boldsymbol{S}$$ 已经精确表示 $$\boldsymbol{A}^{-1}$$。

5. **刚度放大的 Rayleigh 阻尼**。阻尼力 $$\boldsymbol{f}_d=-(\alpha\boldsymbol{M}+\boldsymbol{B}_\beta)\boldsymbol{v}$$ 中逐单元系数取 $$\beta_e=\beta_0\mu_e/\mu_{ref}$$，和常见的 $$\beta_e\propto 1/\mu_e$$ 相反。作者的解释是：软区的高频振铃源自硬区振铃跨界面传入，在源头阻尼既能抑制振荡，又保留软区受力峰值时的弹性回弹。阻尼项与 $$\boldsymbol{q}$$ 无关，直接折进 $$\boldsymbol{A}=(1+\alpha h)\boldsymbol{M}/h^2+\sum_e(w_e+\beta_e/h)V_e\boldsymbol{G}_e^T\boldsymbol{G}_e$$，没有额外的每步开销。

## 实验结果

实验在单张 RTX 4090 上运行，代码基于 DiffPD 的 C++/CUDA 实现。主表取可微逆问题基准，每格为每次 L-BFGS 评估的前向+反向耗时（秒）/ 最终 loss，由原文前向、反向两列相加得到。

| 场景 | DiffPD | MAS | DiffPhD |
|------|--------|-----|---------|
| Plant（系统辨识） | 188.49 / 0.692 | 192.56 / 0.692 | 61.30 / 0.029 |
| Bouncing Ball（系统辨识） | 65.86 / 0.136 | 67.66 / 0.136 | 85.27 / 17.149 |
| Bunny 异质（初始状态优化） | 18.58 / 0.403 | 29.79 / 0.374 | 10.71 / 0.132 |
| Routing Tendon（肌肉驱动） | 45.43 / 201.674 | 48.51 / 201.674 | 14.62 / 0.441 |
| Torus（步态轨迹优化） | 65.66 / −0.146 | 1033.34 / −0.145 | 72.20 / −0.166 |

Plant、Bunny 和 Routing Tendon 上，DiffPhD 每次评估快 1.7–3.3×，loss 也更低。在 Routing Tendon 上，两个基线的线搜索在前 20 次评估内就发散。Bouncing Ball 和 Torus 上它的单次评估反而比 DiffPD 慢（0.77×、0.91×）。Bouncing Ball 这一行 DiffPhD 的最终 loss 还明显更高，与正文"达到更尖锐的极小值"的说法对不上，原文没有解释。

其他实验：
- 异质 Armadillo 扭转：三段刚度比从 10× 扫到 100×，DiffPhD 全程稳定。DiffPD 的极限，正文写约 50×，图注写约 10×，原文前后不一致。
- 2.2M 自由度的异质 Crab（硬壳 10×）：前向比 Newton-Cholesky 快 19.71×，比 DiffPD 快 8.69×，比 MAS 快 12.96×。Subspace Mixed-FEM 在带接触的上提场景中出现局部无界拉伸。
- Napkin 布料覆盖球体：接触点占比从 6% 增至 50%。25×25 网格异质版本在 50% 接触时，前向+反向合计比 DiffPD 快 23.53×（按表中数字核算是合计加速，正文写作反向加速）。50×50 网格异质版本在 38% 接触时，前向+反向比 DiffPD 快 33.31×；但在 25×25 高接触密度下对 MAS 的加速比降到 0.84×。
- Real2Sim：Oreo 五体堆叠场景的刚度差超过 $$10^8$$ 倍，DiffPhD 只做前向演示，单次 rollout 932 秒，DiffPD 和 MAS 都跑不完一步。Dice 场景基于 PokeFlex 真实录像恢复探针与骰子的接触位置，13 次评估、约 13.5 分钟收敛。
- 消融（异质 Armadillo 与 Neo-Hookean Bouncing Ball）：在 CPU 上只换固定投影方式（钳位或取绝对值），loss 与 DiffPD 完全相同，前向时间也基本不变。GPU 流水线带来 2.3–2.5× 的前向加速；自适应过滤把 Bouncing Ball 的 loss 从 142.967 降到 36.565。

## 亮点与局限

- 亮点：
  - 设计主线清楚：把材料差异、阻尼和接触算子都折进同一个常量 $$\boldsymbol{A}$$ 与它的稀疏逆因子，前向、接触、反向共享摊销，这是对 DiffPD 思路的自然延伸；
  - 只在反向里做信赖域过滤，前向保持不动点不变，理由（避免破坏 Anderson 加速）讲得具体；
  - 对"局部 prox 用平均参数、异质性只进全局矩阵"和"阻尼正比于刚度"这类反直觉选择给出了机理解释；
  - 讨论部分总结的工程经验有参考价值：组件单独测试都正常、组合后才暴露的失效，以及 SpMM 算法选择导致 Delassus 矩阵退化、梯度出错而画面正常的 bug。

- 局限：
  - 速度向量层面的 NCP 在准静态极限下会漂移，静止支撑时 50 帧内下沉约 1–2 cm，持续抓握等静态接触场景还需加入位置层投影；
  - 从 PD 权重到 $$(E_e,\nu_e)$$ 的链式求导要按能量逐一手推，换新本构就得重推；
  - 实验数字有不一致处：Armadillo 上 DiffPD 的刚度比上限、异质 Bouncing Ball 的真值刚度比，正文与图注给的值不同；Bouncing Ball 逆问题中 DiffPhD 的 loss 和速度都不如基线；
  - 主要基线是 DiffPD 和 MAS 变体，没有与可微 IPC 在同一场景上做端到端数值对比，"比 IPC 快一个数量级"的说法主要来自引述。

## 延伸思考

DiffPhD 的核心论点是：可微弹性动力学的优化目标应是前向与反向之间的算子摊销，而不是单个阶段的算术吞吐。这和 FBA、DiffPD 一脉相承，也提示类似思路可以迁移到基于 Newton 的可微求解器或 PBD。值得追问的是：自适应规则只在 $$\tau\in\{\tfrac{1}{2},1\}$$ 两档之间切换，并且整个反向步共用一个 $$\tau^*$$，伪代码里由全局的 $$\rho$$ 决定。这与讨论里说的"逐单元自适应"是否一致，以及更细粒度的逐单元 $$\tau_e$$ 能否进一步改善梯度，原文没有展开。另外，材料逆设计每次更新 $$E_e$$ 都要重新分解 $$\boldsymbol{A}$$，大网格上反复做材料优化时，分解成本可能重新成为瓶颈。增量更新或低秩修正因子会是自然的后续方向。
