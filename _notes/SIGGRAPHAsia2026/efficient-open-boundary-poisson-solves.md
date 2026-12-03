---
title: "Efficient Open-Boundary Poisson Solves"
authors:
  - "Xingyu Ni"
  - "Jiong Chen"
  - "Siyuan Chen"
  - "Caoliwen Wang"
  - "Mathieu Desbrun"
  - "Taku Komura"
category: "Animation & Simulation"
track: "Journal"
source: "author-page"
institution:
  - "Inria"
  - "École Polytechnique"
  - "University of British Columbia"
  - "University of Hong Kong"
tags:
  - "Poisson Equation"
  - "Open Boundary"
  - "Boundary Element Method"
  - "Domain Decomposition"
  - "Fluid Simulation"
  - "Magnetostatics"
links:
  paper: "https://doi.org/10.1145/3842558"
  code: "https://gitlab.inria.fr/geomerix/public/OpenPoisson"
---
## 一句话总结
把"有限域内部的网格 Poisson 求解"和"外部 Laplace 问题的边界积分方程"交替迭代耦合起来，外部只做一次廉价的边界积分求值加自适应松弛，通常几次迭代就能在不扩大计算域的前提下精确满足无穷远处的远场条件，并且支持变系数和非线性 Poisson 方程。

## 研究背景
- 领域现状：图像融合、表面重建、流体压力投影、电磁/磁场计算等大量图形学任务都归结为（广义）Poisson 方程。有界域配合局部边界条件时，FE/FD/FV 离散加成熟的稀疏求解器已经很高效。
- 核心痛点：很多问题本该定义在无界域上（开阔环境里的流体、远场磁场、自由空间里的调和延拓）。常见做法是截断计算域，再在截断边界上随手施加 Dirichlet 或 Neumann 条件，误差随计算域增大衰减得很慢，于是只能堆"padding"。无限元、精确人工边界条件（ABC）要么病态，要么需要截断域上解析可得的 Green 函数。纯 BEM 天然适合无界域，但需要闭式基本解，处理不了源项、变系数和非线性。FEM–BEM 单体耦合（Johnson–Nédélec）通用，但得到的是稀疏块和稠密块混合的系统，两边各自的高性能求解器都用不上。Kelvin 变换要求预先知道无穷远处的渐近形式，2D 净通量非零时会失效。
- 本文 idea：在截断边界上做"内部 Dirichlet 求解 ↔ 外部 Neumann 求解"的交替迭代。内部求解器当黑盒使用，外部的边界积分方程**不精确求解**，只做一次边界算子求值再加松弛更新。作者证明对经典 Poisson 问题取松弛因子 1/2 时一步收敛，一般情况用 Aitken 式自适应松弛。

## 方法
**整体框架**：在包住所有空腔、源项和变系数区域的有限计算域 $$\Omega$$ 上，假设外部满足 Laplace 方程 $$\nabla^2 u^+ = 0$$ 和远场条件（3D 时 $$u \to 0$$，2D 时 $$u \sim C\log\lVert\boldsymbol{x}\rVert$$），并在人工边界 $$\partial\Omega$$ 上要求解与法向导数连续：$$u^- = u^+$$、$$\partial_n u^+ = \partial_n u^-$$。每轮迭代先用当前边界值作 Dirichlet 条件解内部问题，用有限差分取出边界法向导数，再用边界积分算子算出新的边界值，残差加权后作为下一轮的 Dirichlet 数据。

```mermaid
flowchart LR
  A["边界值 u(k) 初始化为 0"] --> B["内部求解：MAC 网格广义 Poisson<br/>Dirichlet 边界 = u(k)"]
  B --> C["有限差分取边界法向导数"]
  C --> D["外部：一次边界算子求值 B[u(k)]<br/>单层 + 双层位势，FMM 加速"]
  D --> E["残差 r = B[u] - u<br/>Aitken 自适应松弛因子 ω"]
  E --> F["u(k+1) = u(k) + ω r"]
  F --> G{"残差相对下降 < η ?"}
  G -- 否 --> B
  G -- 是 --> H["输出满足远场条件的解"]
```

**关键设计**：

1. **内部 Dirichlet、外部 Neumann 的配对方式**。内部求解器相当于一个 DtN 映射（给边界值输出法向导数），外部 BIE 相当于一个 NtD 映射（给法向导数输出边界值）。反过来配对的话，没有空腔或 Dirichlet 条件时内部问题只能确定到差一个常数，需要额外约束。经典迭代耦合里的 Dirichlet–Neumann 方案在 Neumann 条件覆盖整个子域边界时会退化，Helmholtz 问题通常要改用 Robin 条件。Poisson 场景更简单：无穷远处的衰减条件保证了外部 Neumann 问题适定。内部用 MAC 网格（未知量在单元中心，扩散系数在面心）离散广义 Poisson 方程 $$\nabla\cdot(a\nabla u) + c u = f$$，用 AMG 预条件的 CG/GMRES 求解；系数依赖于 $$u$$ 时改用 Newton 迭代加线搜索。作者强调框架对内部离散方式（FEM/FDM/FVM）和线性求解器不挑。

2. **外部只做"一次求值"的不精确 BIE 更新**。由 Green 第三恒等式，外部解可以写成单层位势减双层位势，边界上满足 $$\tfrac{1}{2}u + \mathcal{K}[u] = \mathcal{V}[\partial_n u]$$。作者把双层项移到右边，定义边界算子 $$\mathcal{B}[\phi] = 2(\mathcal{V}[\partial_n\phi] - \mathcal{K}[\phi])$$，每轮只做一步 $$u^{(k+1)} = (1-\omega^{(k)})u^{(k)} + \omega^{(k)}\mathcal{B}[u^{(k)}]$$，不去完整求解稠密的 BIE。离散上用计算网格最外层的面作为分片常数配点单元；为了让边界值落在面心，额外引入一套面心边界自由度，法向导数用面心与相邻单元中心的单侧差分 $$2(u'_{i,j} - u_{i,j})/\Delta x$$ 近似。3D 下用 FMM3D 加速，每个面取 4 个 Gauss–Legendre 积分点，奇异自作用项用解析值替换。思路类似不精确 Newton：外层交替本身会纠正误差，内层没必要解准。

3. **一步收敛的理论分析**。记误差 $$\varepsilon^{(k)} = u^{(k)} - u$$，误差演化为 $$\varepsilon^{(k+1)} = ((1-\omega)\mathcal{I} + \omega\mathcal{B})[\varepsilon^{(k)}]$$。对无空腔的经典 Poisson 方程，内部 Green 恒等式给出 $$\varepsilon^{(k)} = -\mathcal{B}[\varepsilon^{(k)}]$$，即误差是 $$\mathcal{B}$$ 关于特征值 $$-1$$ 的特征函数，于是 $$\varepsilon^{(k+1)} = (1-2\omega)\varepsilon^{(k)}$$。取 $$\omega = 1/2$$ 时，无论初值如何，一次迭代误差就归零。附录还对几种规则几何上的非经典问题做了谱分析。作者把一般情况（非规则空腔、变系数、非线性）看作经典情况的扰动，预期 $$\mathcal{B}$$ 的谱仍聚集在 $$-1$$ 附近。

4. **Aitken 式自适应松弛**。空腔很大、几乎贴到计算域边界时，$$\mathcal{B}$$ 的谱会明显偏移，固定 $$\omega = 1/2$$ 可能变慢甚至发散。作者从 Aitken $$\Delta^2$$ 过程出发，用最小二乘形式更新松弛因子：$$\omega^{(k+1)} = -\omega^{(k)}\langle r^{(k)}, r^{(k+1)} - r^{(k)}\rangle / \lVert r^{(k+1)} - r^{(k)}\rVert^2$$，其中残差 $$r^{(k)} = \mathcal{B}[u^{(k)}] - u^{(k)}$$，初值取 $$\omega^{(0)} = 1/2$$。这一做法等价于 Irons–Tuck 的向量形式 Aitken 加速。收敛判据是相对残差 $$\lVert r^{(k)}\rVert_2 < \eta\lVert r^{(0)}\rVert_2$$，实验取 $$\eta = 10^{-6}$$。

## 实验结果
主实验选消融：在 2D/3D 的各类测试场景上，对比本文方案（单次 BIE 求值 + Aitken 自适应松弛）、固定 $$\omega = 0.5$$（无 Aitken 加速），以及每轮完整求解外部 BEM 的 FVM–BEM 变体（BEM 用 FMM 加速的 Neumann 级数实现）收敛所需的外层迭代次数。

| 场景 | 维度 | 本文 | 固定 ω | FVM–BEM |
|------|------|------|--------|---------|
| 圆形源 | 2D | 1 | 1 | 6 |
| 球形源 | 3D | 1 | 1 | 5 |
| 大空腔 | 2D | 4 | ∞（不收敛） | 5 |
| 磁性圆盘 | 2D | 3 | 7 | 6 |
| 磁性球 | 3D | 3 | 4 | 7 |
| 太阳日冕磁场 | 3D | 2 | 3 | 7 |
| 海豚绕流 | 3D | 2 | 2 | 7 |
| 鲸鱼绕流 | 3D | 4 | 6 | 7 |
| 兔子调和延拓 | 3D | 6 | ∞（不收敛） | 7 |
| 龙调和延拓 | 3D | 4 | 13 | 8 |

本文方案在所有场景中迭代次数最少。固定松弛因子只在经典 Poisson 问题上和本文一样一步收敛，遇到大空腔时会发散。每轮完整解 BEM 不但单轮更贵，还破坏了一步收敛的性质，迭代次数反而更多。

其他结果：
- **精度**：对 $$[-1,1]^d$$ 上 $$256^d$$ 网格的均匀圆/球形源，一次迭代就收敛。相比齐次 Dirichlet 边界，2D 的 $$L_2$$ 误差从 $$2.23\times10^{-2}$$ 降到 $$3.76\times10^{-6}$$，3D 从 $$1.74\times10^{-2}$$ 降到 $$5.76\times10^{-6}$$。边长 0.8 的方形大空腔放在 $$[-1,1]^2$$ 里，4 次迭代收敛，Dirichlet/Neumann ABC 的误差比本文大 $$10^3$$ 到 $$10^4$$ 倍。兔子和龙模型的外部 Dirichlet 问题中，体平均 $$L_2$$ 误差分别从约 0.2 和 0.5～0.9 降到 $$1.60\times10^{-2}$$ 和 $$3.27\times10^{-2}$$。
- **与扩大计算域对比**：把计算域放大到 $$[-s,s]^d$$（$$s$$ 最大为 3），ABC 方法的误差下降很慢、耗时却快速增长；本文在 $$s=1$$ 时就以更少时间达到更低误差。
- **开销**：内存与原有界域求解相同，为 $$O(N)$$。总复杂度是 $$O(KTN)$$，$$K$$ 是外层迭代次数，$$T$$ 是内部线性求解的迭代次数。在 $$256^d$$ 网格上，边界积分在 2D（不用 FMM）只占总时间约 7.6%，3D（用 FMM）约 11.3%。
- **与纯 BEM 对比（3D 磁化球）**：没有源项时，BEM 的渐近复杂度更低，分辨率越高越占优。存在体分布源项时，BEM 要做体积分，常数因子大，本文更快；分辨率继续升高时 BEM 在 3D 下还会先耗尽内存。
- **与 Kelvin 变换对比**：3D 常系数 Laplace 情形下，KT 只需解一次线性系统，比本文快约 4 倍。2D 净通量非零时，远场是对数增长，KT 的因子不再匹配，$$L_2$$ 误差为 1.91；本文 4 次迭代后为 $$1.78\times10^{-3}$$，有效单元数也只有 KT 的约九分之一（89 060 对 779 800）。
- **应用**：磁化物体和磁体吸引的磁场线；把本文套在 Ni et al. 2020 的铁磁流体求解器外层后，Neumann 边界造成的"磁屏蔽"假象消失，Rosensweig 不稳定性的尖峰从 5×5 变为 6×6；用 PFSS 模型从真实观测磁图重建太阳日冕磁场；无界域 Leray 投影；从涡量恢复速度；Vortex-In-Cell 中的蛙跳涡对；基于 Laplace 势场的机器人路径规划（远场条件使障碍物上可以施加 Neumann 条件，得到更短且平滑的路径）；以及非线性方程 $$\nabla^2 u + 5fu^2 = f$$ 的求解（4 次边界更新）。

## 亮点与局限
- 亮点：
  - 方法很简单。内部求解器当黑盒，不改方程和离散，只在外面包一层边界迭代，现有的 MAC 网格流体或磁场求解器可以直接套用。
  - "外部不精确求解反而更快"有理论支撑：经典 Poisson 问题取 $$\omega = 1/2$$ 一步收敛，并且与消融结果一致。
  - 统一处理有/无空腔、Dirichlet/Neumann/Robin 空腔边界、变系数和非线性方程，2D 对数远场也能正确处理，这是 KT 的短板。
  - 边界积分只占总时间约一成，基本没有额外内存开销，省掉了大块 padding 区域。
- 局限：
  - 要求所有源项、变系数和空腔都在计算域内，外部严格是 Laplace 方程。
  - 收敛性只对经典 Poisson 和若干规则几何有严格分析。非规则空腔、变系数和强非线性情形靠"扰动"论证和实验，作者也承认缺少更正式的证明。
  - 纯 Laplace 且无源项时，纯 BEM 渐近更优；3D 常系数情形 KT 更快。
  - Vortex-In-Cell 实验在固定网格上进行，涡粒子一碰到边界仿真就得停止。作者认为改用自适应网格可以解决，但没有验证。
  - 目前只针对 Poisson/Laplace。推广到 screened Poisson 和 Helmholtz 只需换核函数，但尚未评估。

## 延伸思考
- 这项工作可以和同组的 Lightning-fast BEM / MFS 系列结合：外部算子求值本身就可以换成更快的稀疏逆预条件或层次求和。作者也指出 KT 可以替代外部 BEM，两者互补。
- 推广到 Helmholtz 时，外部 Neumann 问题会遇到共振频率。届时"内部 Dirichlet + 外部 Neumann"的配对是否仍然适定、松弛策略是否仍然有效，值得追问。
- 对流体仿真来说，本文解决的是无界域里的压力投影。要做真正"无边界"的烟雾仿真，还缺一个能处理无界平流的方案，作者也把它列为未来方向。
- 对 Walk-on-Spheres 这类 Monte Carlo PDE 求解器，无界域里大量随机游走走不到边界、方差很高。本文的"有限域 + 边界积分闭合远场"思路或许可以借来做截断。
