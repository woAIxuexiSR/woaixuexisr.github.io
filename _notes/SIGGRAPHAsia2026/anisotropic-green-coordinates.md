---
title: "Anisotropic Green Coordinates"
authors:
  - "Dong Xiao"
  - "Renjie Chen"
  - "Bailin Deng"
category: "Geometry & Modeling"
track: "Journal"
source: "arxiv"
institution:
  - "University of Science and Technology of China"
  - "Cardiff University"
tags:
  - "Cage-Based Deformation"
  - "Green Coordinates"
  - "Anisotropy"
  - "Variational Shape Deformation"
  - "ARAP"
links:
  paper: "https://doi.org/10.1145/3842502"
  code: "https://github.com/Submanifold/AGC"
---

## 一句话总结
把经典 Green Coordinates（GC）的出发点从 Laplace 方程换成各向异性 Laplace 方程 $$\nabla\cdot(\boldsymbol{A}\nabla u)=0$$，得到带一个 SPD 控制矩阵 $$\boldsymbol{A}$$ 的笼形变形坐标 AGC。它在 2D/3D 下都有闭式解，可以按方向调节变形的"软硬"，还能接入变分 ARAP 形变框架。

## 研究背景
- 领域现状：笼形变形（cage-based deformation）用一个粗糙的封闭网格（笼子）驱动内部物体变形。广义重心坐标（GBC，如 MVC、Harmonic Coordinates）只用笼顶点，仿射变换下容易产生剪切。GC 基于 Green 第三恒等式，同时用笼顶点和面法向，2D 下保角、3D 下拟共形，形状保持更好。
- 核心痛点：GC 的结果完全由源笼和目标笼决定，笼子一定，变形效果就固定，没有可调参数。木材、骨骼、纤维等材料本身是各向异性的，艺术家常希望某个方向"更软"或"更硬"。Somigliana Coordinates 只用一个标量 Poisson 比控制可压缩性，不针对方向偏好；双调和坐标虽然能通过法向导数调节，笼子大幅变形时容易出现不自然结果。
- 本文 idea：Laplace 算子是散度与梯度的复合，在散度里插入一个常系数 SPD 矩阵 $$\boldsymbol{A}$$，就得到各向异性 Laplace 方程。由它推出各向异性 Green 恒等式，再像 GC 一样在单纯形笼上离散，得到新的坐标。$$\boldsymbol{A}$$ 的特征值和特征向量成为一个新的、可直观调节的设计空间。

## 方法
**整体框架**：先求各向异性 Laplace 方程的基本解 $$G_{\boldsymbol{A}}$$，建立对应的边界积分恒等式；令 $$u(\eta)=\eta$$ 并在笼面上用分片线性帽函数离散，得到顶点项 $$\phi^{\boldsymbol{A}}_i$$ 和面法向项 $$\psi^{\boldsymbol{A}}_j$$；再通过变量代换 $$\boldsymbol{x}=\boldsymbol{A}^{-1/2}\xi$$ 把所有积分化为各向同性 GC 的已知闭式解。坐标、梯度和 Hessian 都有闭式表达，因此可以直接用于笼形变形，也可以接入局部-全局优化做变分形变。

```mermaid
flowchart LR
  A["各向异性 Laplace 方程<br/>∇·(A∇u)=0"] --> B["基本解 G_A 与<br/>各向异性 Green 恒等式"]
  B --> C["在单纯形笼上离散<br/>顶点项 φ_i 与法向项 ψ_j"]
  C --> D["变量代换 x = A^(-1/2) ξ<br/>化为各向同性 GC 闭式解"]
  D --> E["笼形变形<br/>η' = Σφ_i v'_i + Σψ_j s_j A n'_j"]
  D --> F["梯度与 Hessian"]
  F --> G["变分形变<br/>ARAP + 软位置约束 + Hessian 光滑项"]
```

**关键设计**：

1. **各向异性基本解与 Green 恒等式**。作者证明 $$\nabla\cdot(\boldsymbol{A}\nabla G_{\boldsymbol{A}})=\delta$$ 的基本解只是把各向同性基本解里的欧氏距离换成马氏距离 $$\sqrt{(\xi-\eta)^\top\boldsymbol{A}^{-1}(\xi-\eta)}$$，再乘上 $$1/\sqrt{\det\boldsymbol{A}}$$。对应的边界积分恒等式中，法向导数变成 $$\boldsymbol{A}\nabla G_{\boldsymbol{A}}\cdot\boldsymbol{n}$$。代入 $$u(\eta)=\eta$$ 后得到 AGC 的表达式 $$\eta=\sum_i\phi^{\boldsymbol{A}}_i(\eta)\boldsymbol{v}_i+\sum_j\psi^{\boldsymbol{A}}_j(\eta)\boldsymbol{A}\boldsymbol{n}_j$$，即 Neumann 项乘的是 $$\boldsymbol{A}\boldsymbol{n}_j$$ 而不是 $$\boldsymbol{n}_j$$。这样自然保留了线性重现，代入 $$u=1$$ 还能得到单位分解，因此平移不变。AGC 失去了旋转不变性，因为一般的旋转与 $$\boldsymbol{A}$$ 不可交换。

2. **闭式解：化归各向同性 GC**。在 $$\boldsymbol{x}=\boldsymbol{A}^{-1/2}\xi$$ 代换下，单纯形上的重心坐标保持不变（单纯形的重心坐标唯一），面元按 $$\lVert\boldsymbol{A}^{1/2}\boldsymbol{n}\rVert$$ 等因子缩放。于是顶点项正好等于变换后笼子上的各向同性 GC 顶点项，法向项则等于各向同性值乘以 $$1/\sqrt{\boldsymbol{n}_j^\top\boldsymbol{A}\boldsymbol{n}_j}$$。2D、3D 的公式都可以直接复用已有的 GC 闭式解，附录还补全了 3D 各向同性 GC 及其梯度、Hessian 的推导。

3. **几何解释与方向敏感性**。在合适的缩放因子 $$s_j$$ 下，AGC 等价于"整体乘以 $$\boldsymbol{A}^{-1/2}$$，做各向同性 GC 变形，再乘回 $$\boldsymbol{A}^{1/2}$$"，作者称之为 similarity Green deformation。由此得到畸变上界 $$K_{\boldsymbol{A}}(\eta)\le\mathrm{cond}(\boldsymbol{A})\,K'(\boldsymbol{A}^{-1/2}\eta)$$：2D 下 GC 共形，所以 AGC 是畸变不超过 $$\mathrm{cond}(\boldsymbol{A})$$ 的拟共形映射；3D 下上界是 $$\mathrm{cond}(\boldsymbol{A})\cdot M$$。如果某个笼面法向恰好是 $$\boldsymbol{A}$$ 的特征向量（特征值 $$\lambda_k$$），这个面的 Neumann 贡献会被放大为 $$\sqrt{\lambda_k}$$ 倍。所以法向对齐大特征值方向的笼面，对变形结果的影响更大。作者强调，即使知道这种等价，坐标仍需写成源笼的闭式函数，变分形变也需要直接对它求梯度和 Hessian，因此这些推导仍有必要。

4. **变分形变**。参照 Variational Harmonic Maps，把形变写成 $$f(\eta)=\sum_v\boldsymbol{a}_v\phi^{\boldsymbol{A}}_v+\sum_t\boldsymbol{b}_t\psi^{\boldsymbol{A}}_t$$，其中 $$\boldsymbol{a}$$、$$\boldsymbol{b}$$ 作为独立变量优化。梯度和 Hessian 通过 $$\boldsymbol{A}^{-1/2}$$ 左乘或两侧相乘由各向同性版本得到。能量包含三项：中轴采样点上的 ARAP 项、软位置约束项、笼面附近边界点上的 Hessian 光滑项。求解用局部-全局交替：局部步用 SVD 解正交 Procrustes 问题求旋转，全局步解线性最小二乘，并加 Tikhonov 正则项稳定迭代。

实用上，$$\boldsymbol{A}$$ 被参数化为特征值加旋转角：2D 用 $$(\theta,\lambda_1,\lambda_2)$$，3D 用三个特征值加三个 Euler 角。由于 $$\boldsymbol{A}$$ 整体乘一个正数不改变结果，可以把一个特征值归一化为 1，艺术家用滑块调节即可。

## 实验结果
实验全部是定性对比，没有定量指标表，运行在一台 2.40 GHz Intel CPU、16GB 内存的笔记本上。$$\boldsymbol{A}=\boldsymbol{I}$$ 时结果退化为经典 GC。

- **2D 笼形变形**：网格图、圆与方块图、鱼、大象、长颈鹿等例子显示，改变特征值和旋转角会在不同方向产生不同程度的拉伸，例如 $$\mathrm{diag}(4,1)$$ 在 x 方向拉伸更明显，模型的"胖瘦"也随之改变。与 MVC、Harmonic Coordinates 相比，后两者剪切明显且不自然。在笼边有重叠的螃蟹例子中，MVC 和 HC 也不如边界积分方法稳健。与双调和坐标（BiC）相比，BiC 满足 Hermite 性质、更贴合目标笼，但笼子大幅变化时会产生不自然结果。
- **3D 笼形变形**：人物、长条、天空盒模型上，对角或非对角的 $$\boldsymbol{A}$$ 能产生锐利程度不同的变形，法向沿大特征值方向的笼面影响更大。与 Somigliana Coordinates 相比，SC 的物理合理性更好、更贴合笼子走势，但在椅子例子中调节 Poisson 比和 bulging 参数后椅边仍然"上翘"，AGC 用 $$\mathrm{diag}(1,0.25,1)$$ 可以把它拉直。在花瓶例子中，AGC 能调节高度并保持形状。
- **变分形变**：2D 和 3D（长条扭转、花瓶）例子在完全相同的约束和参数下只改变 $$\boldsymbol{A}$$，得到不同的变形结果，说明各向异性同样扩展了变分形变的效果空间。
- **畸变验证**：取特征值比为 2 的 $$\boldsymbol{A}$$ 时，理论上 $$\sigma_{max}/\sigma_{min}\le 2$$，对应共形畸变 $$\sigma_1/\sigma_2+\sigma_2/\sigma_1-2\le 0.5$$，畸变可视化与这一上界一致。

## 亮点与局限
- 亮点：
  - 改动很小（散度里插一个 SPD 矩阵），但理论链条完整：基本解、Green 恒等式、线性重现与平移不变、闭式解、梯度与 Hessian、拟共形上界都推导齐全。
  - 通过 $$\boldsymbol{A}^{-1/2}$$ 代换把全部计算化归已有的 GC 公式，实现成本低。
  - "法向对齐大特征值方向的笼面影响放大 $$\sqrt{\lambda_k}$$ 倍"这一结论给笼子设计和矩阵选取提供了直观指导。
  - 代码开源。
- 局限：
  - 作者自述：$$\boldsymbol{A}$$ 是全局常量，不随位置变化，也没有根据约束自动优化。
  - 继承 GC 的局限：不能同时满足 Dirichlet 和 Neumann 边界条件，只近似贴合目标笼，也失去了旋转不变性。
  - 方法本质上等价于"整体线性变换 + GC + 逆变换"，新增的表达能力限于一个全局线性度量；作者说明了闭式推导的价值，但效果空间本身没有超出这个等价形式。
  - 评估全部是定性图例，没有用户研究、运行时间或与其他方法的定量对比，"给艺术家更多灵活性"这一主张缺少量化支撑。

## 延伸思考
- 让 $$\boldsymbol{A}$$ 随空间变化（$$\boldsymbol{A}(\boldsymbol{x})$$）更贴近真实的纤维、木纹材料，但基本解将不再有显式形式，可能需要数值方法或分区常数近似。
- 作者提到的"按约束优化 $$\boldsymbol{A}$$"可以直接放进变分框架：$$\boldsymbol{A}$$ 只有 2D 下 2 个、3D 下 5 个有效自由度，加入局部-全局迭代的代价不大。
- 同样的"散度内插入度量"的思路可以推广到 Cauchy 坐标、高阶（Bézier）笼的 GC，或 Somigliana 坐标中的各向异性弹性，与 Chen 和 Desbrun 2022 年利用各向异性线性弹性材料扩展 Green 函数的工作也有呼应。
