---
title: "TopoSurfel: Closing the Loop between Gaussian Surfels and Meshes for Surface Reconstruction"
authors:
  - "Chuanjin Fan"
  - "Wenjie Chang"
  - "Bohao Liao"
  - "Yujia Chen"
  - "Wenfei Yang"
  - "Tianzhu Zhang"
category: "Reconstruction"
track: "Journal"
source: "arxiv"
institution:
  - "University of Science and Technology of China"
  - "Deep Space Exploration Laboratory"
tags:
  - "3D Gaussian Splatting"
  - "Surface Reconstruction"
  - "Gaussian Surfel"
  - "Differentiable Mesh"
  - "Poisson Surface Reconstruction"
links:
  paper: "https://doi.org/10.1145/3842512"
  code: "https://github.com/Fan-Treasure/TopoSurfel"
---

## 一句话总结
TopoSurfel 在 Gaussian surfel 训练的每一步，用不含可学习参数的可微 Poisson 重建 + 可微 Marching Cubes 把 surfel 转成一张代理网格，再用这张网格反过来监督 surfel 的深度/法线、校正法线朝向、指导增删点，形成"surfel ↔ mesh"闭环，提升弱纹理和遮挡区域的表面重建质量。

## 研究背景
- 领域现状：3DGS 在新视角合成上很成功，2DGS、Gaussian Surfels、PGSR、QGS、GOF 等工作通过深度/法线正则和多视角一致性改进几何，但网格一般在训练结束后才用 TSDF 融合等后处理提取。
- 核心痛点：这些约束只在局部、碎片化地起作用，训练时没有全局的显式表面先验，弱纹理和遮挡区域容易出现 floater、空洞和破碎表面。MILo 首次把可微网格提取放进训练循环，但它基于体积高斯，需要给每个高斯加虚拟角点、解析计算隐函数值再用 DMTet 提取，计算和显存开销大，高斯与网格之间的几何联系也比较间接。
- 本文 idea：平面化的 surfel 本身就接近局部切平面，可以直接看作带朝向的点样本。把 surfel 采样成加权有向点云，用可微 Poisson 重建（DPSR）得到指示函数场，再用可微 Marching Cubes（DiffMC）提网格。整个转换不引入额外网络或逐高斯参数，网格既做监督信号，也直接指导 surfel 的结构演化。

## 方法
**整体框架**：训练分两阶段。前 10k 迭代是 warm-up：从 SfM 点出发做常规训练，并压扁高斯成 surfel，之后用 TSDF 网格重新初始化 surfel。后 10k 迭代是闭环阶段：每步从 surfel 可微地提取代理网格，渲染网格和 surfel 的深度/法线并互相约束；在每次 densification 时用网格做法线朝向校正和几何感知的增删点。训练结束后，最终网格仍用 TSDF 融合导出。

```mermaid
flowchart LR
  A[SfM 点] --> B["Warm-up<br/>光度 + 尺度正则 + 多视角一致性"]
  B --> C[TSDF 初始网格]
  C --> D["混合重初始化<br/>前景按三角面生成 surfel，背景保留原 surfel"]
  D --> E[Gaussian Surfels]
  E --> F[加权有向点云]
  F --> G["DPSR 求解指示场"]
  G --> H["DiffMC 提取代理网格"]
  H --> I["网格渲染深度/法线"]
  E --> J["Surfel 渲染 RGB/深度/法线"]
  I --> K["L_MD + L_MN 一致性损失"]
  J --> K
  K --> E
  H --> L["网格引导的法线对齐与密度控制"]
  L --> E
```

**关键设计**：

1. **空间感知的混合重初始化**。直接从稀疏 SfM 点开始做 DPSR 会因为高斯散乱成"Gaussian soup"而提出严重畸变的网格，训练也不稳定。因此先 warm-up，期间持续压缩最短轴使高斯变平，然后对渲染深度做 TSDF 融合得到网格，在每个三角面中心放一个 surfel：面法线作局部 $$z$$ 轴，两个切向作 $$x$$、$$y$$ 轴，切向尺度取三角形在该方向的跨度，法向尺度设为极小值，颜色由三顶点颜色初始化。大场景里 TSDF 往往只覆盖中心物体，若全部替换会丢失背景，所以按 surfel 到网格的最近距离判断，网格覆盖区域用网格重建的 surfel，未覆盖的背景保留 warm-up 后的 surfel。

2. **无参数的可微网格提取**。对不透明度超过阈值的每个 surfel 取 1 个中心点和沿两个切向轴 $$\pm 2$$ 倍标准差的 4 个偏移点 $$\boldsymbol{p}_{i,k} = \boldsymbol{\mu}_i + \boldsymbol{R}_i(\boldsymbol{S}_i \odot \boldsymbol{o}_k)$$，中心点权重为 $$\alpha_i$$，偏移点权重为 $$0.5\alpha_i$$，都带 surfel 法线。这样每个 surfel 被当成有面积的小面片而非单点。随后按 Shape as Points 的做法把位置和加权法线三线性散射到体素网格，在频域解 Poisson 方程得到指示场 $$\chi$$，再用 DiffMC 提等值面，顶点位置是体素边两端点的线性插值 $$\boldsymbol{v} = \boldsymbol{x}_0 + \frac{\tau - \chi_0}{\chi_1 - \chi_0}(\boldsymbol{x}_1 - \boldsymbol{x}_0)$$，因此对 $$\chi$$ 可微，梯度能经 FFT 一路传回 surfel 参数。网格用 nvdiffrast 渲染，DPSR 网格分辨率默认 $$512^3$$。

3. **网格引导的法线对齐**。Surfel 的最短轴给出法线方向，但没有正反面之分，而 DPSR 需要一致朝向的法线。做法是 KNN 找每个 surfel 最近的网格面，若距离 $$d_i < \gamma \cdot \text{scale}_i$$ 且 $$\lvert \boldsymbol{n}_i \cdot \hat{\boldsymbol{n}}_i \rvert \ge \tau_{\cos}$$，就以面法线 $$\hat{\boldsymbol{n}}_i$$ 为参考方向；否则退回到视角线索，即累加 surfel 可见时指向相机的单位向量。最后按 $$\text{sgn}(\boldsymbol{n}_i \cdot \boldsymbol{v}^{\text{ref}}_i)$$ 决定是否翻转。这一步只改朝向，不改轴本身，后续仍由梯度优化。

4. **几何感知的密度控制与损失**。在 3DGS 原有的梯度/不透明度密度控制之外：离网格远（$$d_i > \beta \cdot D_{\text{scene}}$$）且不透明度低的 surfel 视为 floater 剪掉；若某个网格面不是任何 surfel 的最近面，说明此处覆盖不足，就在面中心新增一个 surfel，几何参数按重初始化规则取自该面，SH 拷贝最近 surfel。闭环阶段的总损失为 $$\mathcal{L} = \mathcal{L}_{rgb} + \lambda_s \mathcal{L}_s + \lambda_{mv} \mathcal{L}_{mv} + \mathbb{I}_{t>T_{wu}}(\lambda_{MD}\mathcal{L}_{MD} + \lambda_{MN}\mathcal{L}_{MN})$$，其中多视角损失沿用 PGSR，网格深度损失 $$\mathcal{L}_{MD}$$ 在 log 深度上取 L1，法线损失 $$\mathcal{L}_{MN}$$ 取 L1，两者形式沿用 MILo，只在有效重叠像素上计算。

## 实验结果
主实验选 Tanks and Temples 的几何重建（F1-Score↑，单卡 RTX 3090）：

| 场景 | Neuralangelo | RaDe-GS | PGSR | QGS | MILo (dense) | 本文 |
|------|------|------|------|------|------|------|
| Barn | 0.70 | 0.43 | 0.66 | 0.55 | 0.64 | 0.65 |
| Caterpillar | 0.36 | 0.32 | 0.41 | 0.40 | 0.38 | 0.43 |
| Courthouse | 0.28 | 0.21 | 0.21 | 0.28 | 0.31 | 0.22 |
| Ignatius | 0.89 | 0.69 | 0.80 | 0.81 | 0.76 | 0.77 |
| Meetingroom | 0.32 | 0.25 | 0.29 | 0.31 | 0.28 | 0.34 |
| Truck | 0.48 | 0.51 | 0.60 | 0.64 | 0.59 | 0.64 |
| **Mean** | 0.50 | 0.40 | 0.50 | 0.50 | 0.49 | **0.52** |
| 训练时间 | >24h | 39m | 71min | 82min | 182m | 98m |

其余实验：
- **DTU**（Chamfer Distance↓）：本文平均 0.51，训练 37 分钟。PGSR 0.53，QGS 0.54，MILo 0.68，MeshSplatting 0.79。唯一更低的是额外用了单目深度先验的 GeoSVR（0.47）。
- **Mip-NeRF 360 新视角合成**：室内 PSNR 30.47、室外 24.18，与 3DGS、PGSR、QGS 等基本持平，说明加入网格先验没有明显损害渲染质量。
- **基于网格的 NVS（NeRF-Synthetic）**：把各方法的网格 UV 展开后只优化纹理贴图 3000 步再渲染，本文 PSNR 25.23，高于 MILo 的 23.77 和 GOF 的 23.97，网格顶点数 1.7M。
- **效率**（DTU）：0.14M 个 surfel，峰值显存 8.5 GB，渲染 284 FPS。DPSR 分辨率从 $$256^3$$ 到 $$512^3$$ 时 DTU CD 从 0.54 降到 0.51，TNT F1 从 0.45 升到 0.52；到 $$720^3$$ 时 DTU 仅降到 0.50，TNT 有三个场景在 24 GB 显卡上 OOM。
- **消融**（TNT，F1）：完整方法 0.52。去掉网格闭环 0.42，去掉 warm-up 0.39，只用视角统计翻转法线 0.46，随机翻转 0.37，去掉混合初始化 0.21（PSNR 也从 26.83 掉到 20.59），去掉几何感知密度控制 0.48。

## 亮点与局限
- 亮点：
  - 从 surfel 到网格的转换不引入任何可学习参数，比 MILo 的虚拟角点 + DMTet 方案更直接。在 TNT 上 F1 更高（0.52 对 0.49），训练时间也更短（98 分钟对 182 分钟）。
  - 网格的用途不只是一项损失，还直接参与法线定向和增删点，消融显示这几个组件各自都有贡献。
  - 混合重初始化在大场景中作用很大，去掉后 F1 降到 0.21，说明"只信任 TSDF 覆盖区域"这个细节对实用性很关键。
- 局限：
  - DPSR 依赖稠密体素网格，显存随分辨率立方增长，大场景在 $$720^3$$ 就会 OOM。论文也承认无界大场景里高频细节受限。
  - 最终网格仍用 TSDF 后处理导出，代理网格只用在训练中，因此"闭环"作用于优化过程，导出环节并没有闭环。
  - 依然要靠 TSDF 做初始化，且需要 warm-up 才能稳定。高反射、透明表面仍然困难。
  - 指标上的优势有限：DTU 平均 CD 只比 PGSR 低 0.02，TNT 上 Courthouse、Ignatius 等场景不如 MILo 或 Neuralangelo，Mip-NeRF 360 室外 PSNR 略低于 3DGS/GOF。

## 延伸思考
- DPSR 的显存瓶颈可以考虑换成稀疏/八叉树 Poisson 求解或自适应体素，作者也把自适应空间表示列为未来方向。
- 同一作者组的 ExMesh 直接优化显式网格并做拓扑自适应，本文则是"高斯为主、网格为辅"。两条路线在精度、拓扑灵活性和渲染质量上的取舍值得对比。
- 网格引导的法线定向本质上是用全局一致的隐式场来解决点云法线定向问题，可以与 winding number 一类的全局定向方法结合，进一步减少对视角统计的依赖。
- 代理网格每步都要重新提取，如果能复用上一步的结构做增量更新，可能进一步降低训练开销。
