---
title: "Joint Orientation and Weight Optimization for Robust Watertight Reconstruction from Unoriented Points"
authors:
  - "Jiaze Li"
  - "Daisheng Jin"
  - "Fei Hou"
  - "Junhui Hou"
  - "Zheng Liu"
  - "Shiqing Xin"
  - "Wenping Wang"
  - "Ying He"
category: "Reconstruction"
track: "Journal"
source: "arxiv"
institution:
  - "Nanyang Technological University"
  - "Chinese Academy of Sciences"
  - "University of Chinese Academy of Sciences"
  - "City University of Hong Kong"
  - "China University of Geosciences"
  - "Shandong University"
  - "Texas A&M University"
tags:
  - "Surface Reconstruction"
  - "Point Cloud"
  - "Normal Orientation"
  - "Generalized Winding Number"
  - "Dirichlet Energy"
links:
  paper: "https://doi.org/10.1145/3842515"
---

## 一句话总结

DiWR 以广义环绕数（GWN）场为隐式表示，在一个流程里交替优化点法向朝向、逐点面积权重和置信度系数，用环绕场的 Dirichlet 能量作正则，直接从带非均匀采样、噪声和离群点的无向点云重建出水密曲面，无需单独的去噪/去离群预处理。

## 研究背景

- 领域现状：Poisson / Screened Poisson（sPSR）等隐式方法需要全局一致的有向法向。传统做法是多阶段流水线：去离群、去噪、法向估计与定向，最后交给 sPSR。近年 iPSR、PGR、WNNC、DWG、FaCE 等"联合定向-重建"方法把法向定向和隐式场耦合起来，可以直接处理无向点云。
- 核心痛点：多阶段流水线前面阶段的错误到后面无法纠正。联合方法在较干净的输入上表现好，但把朝向当作唯一未知量，默认两点：离散采样能代表真实的曲面面积测度，且所有点同样可靠。遇到强非均匀采样、强噪声或大比例离群点时，这两个假设让隐式场及其梯度产生偏差，朝向更新不稳定，重建随之变差。
- 本文 idea：GWN 的离散形式本身就显式依赖每个点的朝向和面积权重，于是把面积权重 $$a_i$$ 和置信度 $$c_i\in[0,1]$$ 也当作未知量，与朝向 $$\boldsymbol{n}_i$$ 一起优化。面积权重补偿采样不均，置信度压低离群点的贡献。

## 方法

整体框架：把未知量记为 $$\theta=(N,\boldsymbol{a},\boldsymbol{c})$$，诱导的环绕场为 $$w_\theta(\boldsymbol{q})=\sum_i a_i c_i \frac{(\boldsymbol{p}_i-\boldsymbol{q})\cdot \boldsymbol{n}_i}{4\pi\lVert \boldsymbol{p}_i-\boldsymbol{q}\rVert^3}$$。从随机朝向出发，外层迭代分三个阶段：用 DWG 更新朝向，优化面积权重（这两步内层交替，直到权重稳定），再优化置信度。收敛后只保留高置信点，把它们的朝向和有效权重 $$a_i c_i$$ 交给 sPSR 得到水密曲面。

```mermaid
flowchart LR
  A["无向点云 + 随机朝向<br/>c=1, a 由 2D Voronoi 估计"] --> B["DWG 更新朝向<br/>(使用有效权重 a·c)"]
  B --> C["优化面积权重 a"]
  C -->|"a 未稳定"| B
  C -->|"a 已稳定"| D["重置并优化置信度 c"]
  D -->|"朝向变化大且未达上限"| B
  D -->|"收敛"| E["保留 c ≥ 0.9 的点"]
  E --> F["sPSR (可选按 a·c 加权) -> 水密曲面"]
```

关键设计：

1. **以 Dirichlet 能量为核心的目标函数**。连续情形下，全局一致朝向诱导的环绕场在曲面外是调和的，因此在同样边界条件下 Dirichlet 能量最小。曲面未知，作者就挖掉高置信点（$$c_i\ge\tau_{in}$$）周围的薄带，在包围盒剩余区域上计算 $$E_{diri}=\int \lVert\nabla w_\theta\rVert^2 dV$$。离散化用均匀网格采样（通常 $$64^3$$），落在带内的样本丢弃，靠近带的样本按球与体素的交体积赋予 $$[0.5,1]$$ 的部分体积权重。另有三个辅助项：曲面项 $$E_{surf}$$ 让高置信点处的场值接近 $$\tfrac{1}{2}$$，在稀疏区起锚定作用；面积稳定项 $$E_{area}$$ 约束 $$\sum_i a_i c_i$$ 在每个阶段内基本不变，防止所有权重塌到 0；极化项 $$E_{conf}=\sum_i \lvert c_i(1-c_i)\rvert$$ 推动置信度趋向 0 或 1，避免离群点以中间置信度继续影响场的梯度。

2. **分阶段交替优化**。三组变量非线性耦合，一起优化不稳定，所以每次只更新一组。朝向更新直接把 DWG 当黑盒算子，输入当前朝向和有效权重 $$a_i c_i$$，输出新朝向。面积权重最小化 $$\hat{E}_{diri}+\lambda_1 E_{surf}+\lambda_2 E_{area}$$，当平均相对变化 $$\delta_a\le\epsilon_a$$ 时退出内层循环。置信度在约束 $$c\in[0,1]^n$$ 下最小化 $$\hat{E}_{diri}+\lambda_3 E_{surf}+\lambda_4 E_{area}+\lambda_5 E_{conf}$$。两个子问题都在 GPU 上用 RMSProp 求解。外层在法向变化足够小或达到 $$t_{max}=10$$ 时停止，中等缺陷的输入通常不到 5 次迭代就收敛。

3. **基于环绕场的置信度重置**。每个置信度阶段开始前，先用当前场重新初始化 $$c$$。第一步对各点的环绕值做 bi-means 聚类，均值偏离全局平均环绕值更远的那一簇判为离群点（$$c_i=0$$），另一簇为 1。第二步按预计算的局部密度把点分成 128 个密度层，层内用平均置信度替换二值结果，得到 $$[0,1]$$ 的多级初值。环绕值离全局均值不超过 0.1 的点保持原置信度不变。这样做的依据是：分阶段优化后的当前场已经能提供区分内外点的信号。

4. **加权 sPSR 重建**。由于极化项，优化后的置信度近似二值，直接按 $$\tau_{in}=0.9$$ 阈值取内点。遇到强非均匀采样或残余离群点时，用 $$a_i c_i$$ 加权 sPSR 的 screening 项，避免密集区域主导重建。较容易的输入则直接把有向点交给 sPSR。

## 实验结果

测试集有 25 个模型，来自三类：VGGT 稀疏视角重建的点云（无真值）、OmniObject3D 上 3DGS 的高斯中心点云、以及加了非均匀采样/扰动/离群点的图形学基准（Armadillo、Dragon、Kitten 各 4 个难度）。对比对象包括多阶段流水线 MSP（PointCleanNet + PCDNF + Dipole + sPSR）、WNNC、DWG、FaCE，以及学习方法 NSH、LoSF-UDF。带 ⋆ 的版本先用 PointCleanNet 和 PCDNF 做预处理。下表是有真值两类的平均结果，CD 已乘 $$10^3$$。

| 方法 | 3DGS 均值 CD↓ | 3DGS 均值 NC↑ | 图形学基准均值 CD↓ | 图形学基准均值 NC↑ |
|------|------|------|------|------|
| MSP | 32.44 | 0.76 | 14.03 | 0.92 |
| WNNC / WNNC⋆ | 21.37 / 10.30 | 0.75 / 0.89 | 25.08 / 8.90 | 0.73 / 0.90 |
| FaCE / FaCE⋆ | 7.46 / 11.56 | 0.93 / 0.88 | 34.85 / 10.07 | 0.73 / 0.93 |
| DWG / DWG⋆ | 16.25 / 15.52 | 0.82 / 0.84 | 36.26 / 13.34 | 0.67 / 0.89 |
| NSH / NSH⋆ | 15.68 / 16.48 | 0.81 / 0.84 | 44.19 / 5.96 | 0.56 / 0.67 |
| LoSF-UDF / LoSF-UDF⋆ | 23.72 / 30.83 | 0.78 / 0.87 | 14.07 / 16.30 | 0.53 / 0.56 |
| DiWR（本文） | 6.74 | 0.93 | 4.11 | 0.96 |

在 3DGS 数据上，内部离群高斯和低纹理区的稀疏采样是 WNNC、DWG 这类 GWN 方法的主要失败原因。FaCE 借"法拉第笼"屏蔽机制对内部离群点天然鲁棒，平均数值与本文接近，但定性结果中 DiWR 的伪影更少。VGGT 点云常有贴近曲面的多层壳和游离的片状碎片。这些结构不围成闭合边界，会抬高环绕场的 Dirichlet 能量，因此被 DiWR 赋予低置信度。在一个约 96 万点的例子中，离散 Dirichlet 能量从 3.35 降到 0.22，最终曲面上的片状伪影明显减少。图形学基准上，各基线直接处理受损输入时都无法得到连贯曲面，预处理后仍常有缺失或畸变。附录还在 Bunny 上做了 125 组噪声、离群率、非均匀度组合的压力测试。效率方面，10 万点输入在 RTX 4090 上单次面积权重优化、置信度优化、DWG 定向分别约需 30、20、2 秒，显存随点数线性增长。

## 亮点与局限

- 亮点：
  - 指出现有 GWN 方法默认"采样即面积测度、点点可靠"这两条隐含假设，把面积权重和置信度变成优化变量，思路简洁，与 GWN 的离散形式自然契合；
  - 用 Dirichlet 能量把离群点、多层壳、游离片状结构统一解释为"破坏场光滑性的点"，去离群和定向在同一个目标下完成，不依赖单独的预处理；
  - 测试数据覆盖 3DGS 和 VGGT 这类新型重建管线产生的点云，比只在合成扰动数据上测更接近实际用途；
  - 全流程在 GPU 上实现，内存随点数线性增长，能处理近百万点的输入。

- 局限：
  - 基于 GWN，只适用于水密流形曲面，开放边界和非流形结构难以处理；
  - 极端情况（很稀疏、强噪声、高离群率同时出现）下可靠几何证据不足，仍会失败；
  - Dirichlet 能量偏好光滑解，CAD 类尖锐边角和高频细节会被磨圆；
  - 单次迭代耗时以几十秒计，比 DWG 单独运行慢一个数量级以上；超参数较多（5 个平衡权重、阈值、半径等），附录按损坏程度给出推荐设置，说明调参并不完全免费；
  - 3DGS 类别上与 FaCE 的数值差距不大，"更干净"主要依赖定性对比。

## 延伸思考

这项工作可以看作 DWG（同一团队）之上的"鲁棒化外壳"：朝向更新直接复用 DWG，新增的是权重与置信度这两组变量和 Dirichlet 正则。一个自然的问题是，这套框架能否套在 WNNC、FaCE 等其他定向算子上，以及收益是否与算子无关。置信度目前依靠 bi-means 加密度分层的启发式重置，如果改成可学习的先验或引入 3DGS 的不透明度、尺度等属性（本文刻意只用了高斯中心），对 3DGS 点云可能有更直接的离群判别力。另外，Dirichlet 正则与特征保持之间存在张力，可以考虑在置信度高的区域放松光滑约束，或与带锐利特征的重建方法结合，改善 CAD 类模型的效果。
