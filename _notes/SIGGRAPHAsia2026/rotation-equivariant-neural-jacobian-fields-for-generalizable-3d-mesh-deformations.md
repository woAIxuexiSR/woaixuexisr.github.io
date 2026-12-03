---
title: "Rotation-Equivariant Neural Jacobian Fields for Generalizable 3D Mesh Deformations"
authors:
  - "Lukas Uzolas"
  - "Ruben Wiersma"
  - "Olga Sorkine-Hornung"
  - "Petr Kellnhofer"
category: "Animation & Simulation"
track: "Conference"
source: "author-page"
institution:
  - "Delft University of Technology"
  - "ETH Zurich"
  - "Adobe"
tags:
  - "Neural Jacobian Field"
  - "Mesh Deformation"
  - "Rotation Equivariance"
  - "Semantic Feature"
  - "Pose Transfer"
  - "Inverse Kinematics"
links:
  paper: "https://doi.org/10.1145/3829340.3842184"
  project: "https://graphics.tudelft.nl/Re-NJF"
---
## 一句话总结

Re-NJF 把 Neural Jacobian Fields 预测的 Jacobian 改为在每个三角面的局部切标架里表达，标架方向由语义特征的梯度端到端学出，使网格变形对输入的任意整体旋转（以及肢体级的局部旋转）严格等变，从而能在未对齐、跨类别（人和动物）的数据上训练和推理。

## 研究背景

- 领域现状：Neural Jacobian Fields（NJF）用神经网络在梯度域预测每个三角面的 Jacobian，再解 Poisson 方程得到顶点位置。它与三角剖分无关、能保留细节，是学习网格变形的常用模块，PoissonNet、各类姿态/动作迁移工作都基于它。
- 核心痛点：Jacobian 把 2D 切向量映射到 3D 环境空间的向量，输出天然绑定在世界坐标系上。所以即便输入特征是旋转不变的（WKS、PoissonNet 学到的特征），网络输出也不随输入旋转而旋转。作者在单网格单变形上过拟合 NJF 做了验证：只要输入转一个非零角度，误差就上升。训练时加随机旋转增强也解决不了。于是输入网格必须对齐到规范坐标系和规范姿态（如 T-pose），形状也不能离训练集太远。
- 本文 idea：问题出在 Jacobian 的表示方式，不在特征。把 Jacobian 写在每个面的局部标架 $$\boldsymbol{B}_f = [\boldsymbol{x}_f, \boldsymbol{y}_f, \boldsymbol{n}_f]$$ 中，标架随网格一起转，输出就自动等变。标架的切向方向不用面的边或主曲率，而是从语义特征的梯度学出来，这样标架在不同形状间对应一致。

## 方法

**整体框架**：每个顶点有一组从 2D 基础模型蒸馏来的语义特征，先经 PoissonNet 平滑和处理。处理后的特征有两个用途：一是求其表面梯度，线性组合后定出每个面的切向 $$\boldsymbol{x}_f$$，构成局部标架；二是和相对姿态向量一起编码，按面聚合后输入 Jacobian 回归网络。网络在局部标架里输出 Jacobian，再左乘标架转回世界坐标，最后解 Poisson 方程得到变形后的网格。

```mermaid
flowchart LR
  A["输入网格 + 逐顶点语义特征"] --> B["PoissonNet 特征预处理"]
  B --> C["特征梯度线性组合 → 切向 x_f"]
  C --> D["局部标架 B_f = [x_f, n_f×x_f, n_f]"]
  B --> E["与相对姿态向量联合编码 → 按面聚合 c_f"]
  E --> F["Jacobian 回归网络"]
  F --> G["J_f = B_f · 网络输出"]
  D --> G
  G --> H["Poisson 求解"]
  H --> I["输出网格"]
```

**关键设计**：

1. **局部标架中的 Jacobian**。原始 NJF 直接回归世界坐标下的 $$\boldsymbol{J}_f = g_\theta(\boldsymbol{c}_f)$$；本文改为 $$\boldsymbol{J}_f = \boldsymbol{B}_f\, g_\theta(\boldsymbol{c}_f)$$。若输入的条件特征 $$\boldsymbol{c}_f$$ 旋转不变、标架随网格旋转，则整条管线满足 $$\phi(\boldsymbol{V}\boldsymbol{R}) = \phi(\boldsymbol{V})\boldsymbol{R}$$。作者没有用一个全局对齐标架，而是用逐面标架。全局标架只能处理整体刚体旋转；逐面标架在抬胳膊、转腿这类局部旋转下也能跟着走。

2. **从特征梯度学习切向**。法向 $$\boldsymbol{n}_f$$ 固定，切平面内的方向本来有一个旋转自由度。用第一条边定方向会把结果绑定到具体剖分，用主曲率方向则在形状差异大时不稳定。本文令 $$\boldsymbol{x}_f = [\boldsymbol{G}_{\text{ext}}\boldsymbol{S}\boldsymbol{w}]_f$$（归一化），$$\boldsymbol{y}_f = \boldsymbol{n}_f \times \boldsymbol{x}_f$$，其中 $$\boldsymbol{w}$$ 是一个可学的权重向量，作用类似挑出最有信息量的特征方向（类似 PCA 第一主成分）。梯度本身就落在切平面内，所以正交性自动成立。这个 $$\boldsymbol{w}$$ 不需要单独监督，只靠变形损失间接训练，学出的切向场平滑，并且人手和动物前爪的方向在跨类别间一致。作者也试过多层非线性的标架头，在已有 PoissonNet 预处理的情况下没有带来提升。

3. **语义特征 + PoissonNet 平滑**。输入特征用 Surface-Aware Semantic Features：把网格多视角渲染，用 2D 基础模型提取特征再投回表面。这类特征对形状变化鲁棒、大体旋转不变，能把马和人的对应部位对上。但直接用会有两个问题：遮挡区域可能没有特征；特征高频抖动会让标架对噪声敏感。作者用三层 PoissonNet 块做可学习的平滑，免去手调平滑系数。Jacobian 网络只看语义特征，不接收任何空间坐标。

4. **相对姿态条件**。由于等变性，模型不需要学一个"绝对姿态编码器"去理解输入当前的姿态，可以直接以相对骨骼旋转为条件：人用 SMPL 的 69 维、动物用 SMAL 的 102 维相对旋转向量，各配一个两层小 MLP 与语义特征联合编码。因为语义特征跨类对齐，训练后可以用人的骨骼姿态去驱动动物网格，反之亦然，也不需要两套模板共享规范姿态。训练损失沿用 NJF 的顶点 L2 损失（按集中质量加权、去质心）加 Jacobian Frobenius 损失（按面积加权）。

## 实验结果

主实验：人（STAR 体型 + AMASS 姿态）和动物（SMAL 体型 + Animal3D 姿态）混合数据集，测试 2000 对源-目标网格。源网格绕竖直轴转一整圈（60 个角度），"With Rotation"是全角度平均，"No Rotation"只看训练朝向 0°。下标 S 表示语义特征输入，XYZ 表示顶点坐标输入；L2-V 单位为 $$10^{-2}$$，L2-N 单位为度。

| 变形头 | With Rot. L2-V↓ | With Rot. L2-N↓ | No Rot. L2-V↓ | No Rot. L2-N↓ |
|------|------|------|------|------|
| VectorMLP_S + Rot.-Eq.（本文 Re-NJF） | 5.18 | 13.48 | 5.18 | 13.48 |
| VectorMLP_S | 26.17 | 35.01 | 6.60 | 14.97 |
| VectorMLP_XYZ（PoissonNet 设置） | 20.02 | 31.49 | 4.27 | 9.87 |
| MLP_S + Rot.-Eq. | 5.36 | 14.59 | 5.36 | 14.59 |
| MLP_S（SAF3D 设置） | 22.53 | 32.26 | 5.74 | 13.36 |
| MLP_XYZ（NJF 设置） | 19.65 | 30.45 | 4.43 | 11.28 |

结论：只有加了等变扩展的版本在所有角度上误差恒定。在训练朝向上，XYZ 输入的基线仍略优，语义特征换来的是跨类别泛化。一旦源网格旋转，基线误差翻几倍。

其余实验：

- **等变性验证**：在单个椭球网格对上用随机高斯特征过拟合，Re-NJF 对任意旋转输出一致，原始 NJF 只在 0° 正确。
- **带旋转增强的训练**：对源和目标施加随机三轴旋转，只有 Re-NJF 的收敛曲线和不增强时重合；基线收敛明显变慢或不收敛。VectorMLP_S 曲线几乎平，说明光靠语义特征分不清源网格朝向。
- **消融**（同类别设置、全角度平均 L2-V）：完整模型 5.18；换 WKS 特征 5.70，同类内仍可用，但跨类泛化差；改用绝对姿态 6.70；全局 PCA 标架 11.86，主曲率标架 9.29，以面的边定标架 8.18；去掉 PoissonNet 预处理 8.69。
- **跨数据集与跨类别**：在训练未见过的 DT4D、TOSCA 动物和 CAPE 等人形上，手动设定姿态向量即可重定姿，未绑骨的网格也行。用人的姿态驱动动物、用动物姿态驱动人都能得到合理结果，还能把 AMASS 动作序列直接套到不同形状上。
- **无绑骨的逆运动学**：把训练好的 Re-NJF 当作可微变形模型，优化姿态向量让选定顶点到达目标位置，同时加 ARAP 正则。与 VectorMLP_XYZ 和纯 ARAP 优化相比，Re-NJF 的肘部弯曲更自然，前者会让其他肢体产生多余形变，后者保不住肢体体积。每步优化耗时从 48.6 ms 增加到 56.1 ms（RTX 3090）。

## 亮点与局限

- 亮点：
  - 问题分析到位：指出 NJF 不等变的原因在 Jacobian 的表示方式，而不在特征，旋转不变特征和数据增强都补救不了，并用单网格实验直接展示了这一点。
  - 改动小、可即插即用：只需把输出左乘一个学出的逐面标架，就能接到 NJF、PoissonNet、SAF3D 等现有变形头上，与 WKS 这类完全旋转不变的特征同样兼容。
  - 标架方向仅靠变形损失间接监督就能学得平滑且跨类别一致。
  - 等变性让相对姿态条件成为可能，省去了规范姿态对齐和绝对姿态编码器。
- 局限：
  - 语义特征来自 2D 投影，对严重遮挡或自交的网格（如 MOYO 数据集）质量差；特征梯度接近零时切向可能符号翻转。
  - 语义特征提取每个网格要几分钟，是主要计算瓶颈。
  - 基于 2D 模型的特征对上下颠倒的输入敏感，只是"大体"旋转不变，严格等变要依赖完全旋转不变的特征。
  - 只做相对姿态重定姿，绝对姿态难以只靠内蕴信息编码；继承了 NJF/PoissonNet 只支持单连通网格的限制。
  - 在训练朝向上，语义特征输入的精度略低于 XYZ 输入。

## 延伸思考

- 用特征梯度定局部标架的思路与 DiffusionNet、PoissonNet、Vector Heat 类的内蕴几何深度学习一脉相承。本文的新意是把这种标架用到输出端（Jacobian 的表示），而不只是网络内部的卷积。这个做法可能推广到其他输出为切向量或张量的任务，例如方向场预测、各向异性材料参数回归。
- 学到的 $$\boldsymbol{w}$$ 只是一个全局线性组合，在特征梯度消失的区域会失效。可以追问：引入多个候选方向加置信度加权，或用 N-RoSy 场这类允许奇点的表示，能否缓解符号翻转？
- 跨类别驱动依赖语义特征把"人的手"和"动物的前爪"对齐。若换成原生 3D 的基础模型特征，提取速度和遮挡问题都可能改善，作者也明确说方法会直接受益于更好的内蕴特征。
- 逆运动学实验说明，学到的变形空间可以充当一个"无骨骼的绑骨"。值得看它和 LBS、神经蒙皮在约束编辑、动画重定向中的直接对比。
