---
title: "C⁰ Generalized Coons Volumes over Arbitrary Polyhedra"
authors:
  - "Kaikai Qin"
  - "Zeqi Ge"
  - "Péter Salvi"
  - "Chenhao Ying"
  - "Huibiao Wen"
  - "Kepeng Xu"
  - "Shiqing Xin"
  - "Chongyang Deng"
category: "Geometry & Modeling"
track: "Conference"
source: "author-page"
institution:
  - "Hangzhou Dianzi University"
  - "Budapest University of Technology and Economics"
  - "Shandong University"
  - "Xidian University"
tags:
  - "Transfinite Interpolation"
  - "Coons Volume"
  - "Generalized Barycentric Coordinates"
  - "Cage-Based Deformation"
  - "PolyCube"
links:
  paper: "https://doi.org/10.1145/3799902.3811087"
---

## 一句话总结

本文借助非负广义重心坐标，把只能定义在六面体上的经典 Coons 体推广到任意多面体（凸或凹、亏格为零或带洞），得到能插值任意多边形边界曲面的 $$C^0$$ 广义 Coons（GC）体，并展示了它在球体插值、三维高阶笼形变和 PolyCube 体参数化上的应用。

## 研究背景

- 领域现状：超限插值（transfinite interpolation，即插值连续的曲线或曲面，而不只是离散点）是几何造型的基础问题。Coons 曲面片和 Coons 体是其中最经典的方法。多边形 Coons 类曲面片（三角片、Charrot–Gregory 片、ribbon 类曲面片等）研究较多。作者此前提出的 $$C^0$$ GC patch 已能借广义重心坐标定义在任意多面体上。
- 核心痛点：Coons 体要求六面体拓扑，每个边界面必须是四边形，四十多年来应用很少。已有的多面体超限体方法只支持每个顶点恰好连三个面的简单凸多面体。$$C^0$$ GC patch 虽然支持任意多面体，但只插值边界曲线，不插值边界曲面。
- 本文 idea：先用三线性坐标把六面体 Coons 体改写成"面项 − 边项 + 点项"的布尔和形式，这个形式只依赖顶点的重心坐标。然后把三线性坐标换成定义在任意多面体上的非负广义重心坐标，就得到多面体上的推广。

## 方法

**整体框架**：输入是一组多边形边界曲面 $$\boldsymbol{S}_I$$（它们拼成一个弯曲多面体），以及一个与之同胚的参数域多面体 $$\boldsymbol{\Omega}$$。对域内任意一点 $$\boldsymbol{x}$$ 计算其广义重心坐标 $$\{\lambda_k\}$$，再按闭式公式把边界曲面、边界曲线和角点加权组合，得到体内的映射点。

```mermaid
flowchart LR
  A["参数域多面体 Ω 内的点 x"] --> B["非负广义重心坐标 λ_k"]
  B --> C["面项：每个面的局部参数 → 采样边界曲面 S_I"]
  B --> D["边项：每条边的局部参数 → 采样边界曲线 C_ij"]
  B --> E["点项：角点 p_k"]
  C --> F["V_GC = 面项 − 边项 + 点项"]
  D --> F
  E --> F
```

**关键设计**：

1. **用三线性坐标重写 Coons 体**。经典 Coons 体由三组"两对面之间线性插值"、三组"四条边之间双线性插值"和一个"八角点三线性插值"组成。作者用凸六面体上的三线性坐标 $$\lambda_1,\dots,\lambda_8$$ 表示参数 $$(u,v,w)$$。点项就是 $$\lambda_k \boldsymbol{p}_k$$。边项与 GC patch 形式一致，为 $$(\lambda_i+\lambda_j)\,\boldsymbol{C}_{\{i,j\}}\big(\tfrac{\lambda_j}{\lambda_i+\lambda_j}\big)$$。难点在面项，因为边界曲面是双参数的。作者为每个面 $$f_I$$ 引入"面局部参数" $$\lambda_i / \sum_{j\in I}\lambda_j$$。点落在该面上时，这组参数恰好等于该面上的二维重心坐标，所以面项可写成 $$\big(\sum_{j\in I}\lambda_j\big)\,\boldsymbol{S}_I\big(\{\lambda_i/\sum_{j\in I}\lambda_j\}\big)$$。

2. **布尔和的计数解释**。改写后的公式是"所有面项之和 − 所有边项之和 + 所有点项之和"。在面项里，每条曲线被两个相邻面各算一次，共两次；每个角点被三个面算到，共三次。边项把每条曲线减掉一次，同时把每个角点减掉三次，所以最后要把每个角点加回一次。这个解释不依赖六面体结构。

3. **推广到任意多面体**。把三线性坐标换成任意非负广义重心坐标，面可以是任意 $$n$$ 边形，就得到
   $$V_{GC}(\boldsymbol{x}) = \sum_{f_I\in F}\Big(\sum_{j\in I}\lambda_j\Big)\boldsymbol{S}_I\Big(\Big\{\tfrac{\lambda_i}{\sum_{j\in I}\lambda_j}\Big\}_{i\in I}\Big) - \sum_{e_{\{i,j\}}\in E}(\lambda_i+\lambda_j)\,\boldsymbol{C}_{\{i,j\}}\Big(\tfrac{\lambda_i}{\lambda_i+\lambda_j},\tfrac{\lambda_j}{\lambda_i+\lambda_j}\Big) + \sum_{v_k\in V}\lambda_k \boldsymbol{p}_k$$
   要求坐标非负，原因是：如果 $$\lambda_i$$ 与 $$\lambda_j$$ 符号相反、大小接近，比值 $$\lambda_j/(\lambda_i+\lambda_j)$$ 会爆掉并跑出 $$[0,1]$$。非负时比值始终有界，分母趋零时对应的项也随之消失。作者对凸简单多面体用 Wachspress 坐标，对三角网格域用 mean value 坐标，对凹多面体用调和坐标。

4. **理论性质**。在平面四边形面的凸六面体上用三线性坐标时，GC 体退化为经典 Coons 体。GC 体插值所有给定边界曲面。若每个边界曲面本身是二维 $$C^0$$ GC patch，GC 体退化为三维 $$C^0$$ GC patch。若边界曲面是二维广义重心插值，GC 体就重现三维广义重心插值 $$\sum_k \lambda_k \boldsymbol{p}_k$$。插值性和退化性的证明放在补充材料里。最后一条性质是它能用于笼形变的前提：不改动笼子时，模型原样不变。

## 实验结果

论文以定性展示为主。唯一的定量表格是运行时间，对比 GC patch（GCP）与 GC 体（GCV）。计时不含重心坐标的预计算，测试平台是 i7-10750H 笔记本，代码为 C++ 且未做性能优化。

| 模型 | 查询点数 | 笼顶点/边/面 | GCP | GCV |
|------|---------|-------------|-----|-----|
| Icosahedron | 80711 | 12 / 30 / 20 | 0.927s | 1.467s |
| Dodecahedron | 89793 | 20 / 30 / 12 | 1.226s | 1.522s |
| Horse | 48485 | 51 / 147 / 98 | 2.905s | 5.676s |
| Shark | 14976 | 24 / 66 / 44 | 0.428s | 0.814s |
| Cactus | 98820 | 36 / 68 / 34 | 2.876s | 5.814s |

GC 体多了面项，耗时大约是 GC patch 的两倍。凹多面体上的调和坐标没有闭式解，要在高分辨率四面体网格上数值求解，每个模型通常超过十分钟（Horse 用了 39 万多个顶点的四面体网格）。这部分预计算才是实际的耗时瓶颈。

其余实验：

- **球体插值**：以五种柏拉图多面体为参数域，插值球面边界。GC patch 只插值边界曲线，无法精确表示球体；GC 体可以精确插值球面。
- **三维高阶笼形变**：把笼子的面升阶为 Bézier 曲面片，再拖动控制点。GC patch 只能升阶边，三角面内部会自动变成没有内部控制的三角 Coons 片，容易出现多余扭曲、尖锐瑕疵和超出笼子边界的鼓包。GC 体把三角面映射为三次三角 Bézier 片，借内部控制点明显减少这些瑕疵；固定笼边时也还剩内部控制点可用于形变。三角/四边形混合笼比纯三角笼更不容易出现扭曲和越界，这个现象在高阶形变里比线性形变更明显。与 Bézier Green 坐标相比，后者更能保持局部细节，但形变结果不贴合控制笼；GC 体完全贴合笼子，代价是会出现剪切瑕疵。作者认为共形性与插值性本来就互相冲突。
- **PolyCube 体参数化**：把三角网格经 PolyCube-Map 映射到 PolyCube 表面，每个面上视作分片线性曲面，再构造插值体。对凹的、带洞的复杂 PolyCube 也能正确插值所有边界。
- **质量讨论**：缩放雅可比显示可能有折叠（负雅可比），多出现在边界曲线和角点附近。参数域形状越贴近目标形状，问题越轻。例如球体插值时，四面体域比其他正多面体域更容易出现负雅可比。

## 亮点与局限

- 亮点：
  - 公式是闭式的，形式简洁，"面 − 边 + 点"的计数解释直观，能统一涵盖 Coons 体、GC patch 和广义重心插值。
  - 支持凹多面体、带洞多面体以及任意多边形面，比以往只支持简单凸多面体的超限体方法适用面更广。
  - 在高阶笼形变中，三角面获得了内部控制点，自由度比 GC patch 多。
- 局限（多数为作者自述）：
  - 只适用于 3-流形多面体。
  - 只做 $$C^0$$ 插值，不插值边界导数；任意多面体上的 Hermite 超限插值仍未解决。
  - 不保证映射无折叠，质量高度依赖参数域多面体的形状，而怎样构造合适的参数域还没有方法。
  - 凹域依赖调和坐标的数值预计算，开销大。
  - 实验几乎全是定性对比，没有与其他体映射方法做畸变或雅可比等指标的定量比较。

## 延伸思考

- 参数域构造可以和笼生成、包围代理生成方法结合。同一作者团队的 PR-Cage 就是自动生成紧致包围笼的工作，两者可能组成完整流程。
- 换用其他非负坐标（如 maximum likelihood 坐标）或带闭式解的凹域坐标，可能省掉调和坐标的高昂预计算。
- 若能在构造中加入无折叠约束，或优化参数域顶点的位置，GC 体可能用于六面体网格生成和等几何分析的体参数化。
- 推广到 $$C^1$$（插值边界跨界导数），对需要光滑体参数化的 CAD/IGA 应用意义更大。
