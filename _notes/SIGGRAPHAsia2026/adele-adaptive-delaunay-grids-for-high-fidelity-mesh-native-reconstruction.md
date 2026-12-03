---
title: "ADELE - Adaptive Delaunay Grids for High-Fidelity Mesh-Native Reconstruction"
authors:
  - "Johannes Weidenfeller"
  - "Shaofei Wang"
  - "Philipp Fürnstahl"
  - "Siyu Tang"
category: "Reconstruction"
track: "Conference"
source: "arxiv"
institution:
  - "ETH Zurich"
  - "Beijing Institute for General Artificial Intelligence"
  - "University of Zurich"
  - "Balgrist University Hospital"
tags:
  - "Mesh Reconstruction"
  - "Delaunay Triangulation"
  - "Tetrahedral Grid"
  - "SDF"
  - "Differentiable Rendering"
  - "Multi-View Reconstruction"
links:
  paper: "https://doi.org/10.1145/3829340.3842214"
---
## 一句话总结

ADELE 把多视图重建直接做在网格上：用一个顶点可优化、周期性 Delaunay 重剖分并能加点/删点的自适应四面体网格，配合哈希网格 SDF 和 Marching Tetrahedra 端到端提取网格，先用体渲染稳定粗几何、再切到光栅化网格渲染（加"深度偏移采样"）恢复细节，在 DTU、BlendedMVS 上取得网格类方法中最低的 Chamfer 距离。

## 研究背景

- 领域现状：NeRF / 3DGS 系的表面重建（NeuS、Neuralangelo、2DGS、GOF、PGSR 等）几何精度已经很高，但它们的表示是神经场或高斯，最终网格要靠 Marching Cubes、TSDF 融合或泊松重建在训练后单独提取。
- 核心痛点：后处理提取的网格要么过平滑、丢掉高曲率细节，要么三角形数量爆炸；提取出的网格渲染质量也明显低于中间表示。另一条路线（NVDiffrec、FlexiCubes 类）直接端到端优化网格，但依赖固定分辨率的均匀四面体网格，无法把分辨率集中到复杂区域，且显式网格优化容易陷入局部极小、表面更新不稳定。
- 本文 idea：把"可局部加密的 Delaunay 四面体网格"作为 SDF 的离散载体，网格从均匀/球形初始化出发，在优化中随梯度自适应加密与剪枝；用体渲染做训练前期的"引导"，再用网格光栅化 + 深度偏移采样做精细优化，使监督信号直接作用在最终输出的网格上。

## 方法

**整体框架**：几何由"四面体网格顶点 + 多分辨率哈希网格 SDF"表示。每次迭代在四面体顶点处查询 SDF，用 Marching Tetrahedra（DMTet 式的边上线性插值）得到水密网格；网格经 NVDiffrast 光栅化得到深度和法线，再在表面附近按深度偏移采样多个三维点，送入外观哈希网格 + 颜色 MLP 得到像素颜色，与输入图像做 L1 光度损失（有掩码时再加掩码损失）。训练早期并行一个 NeuS 式体渲染分支提供额外监督，权重逐步衰减到零。

```mermaid
flowchart LR
  A["Delaunay 四面体网格<br/>顶点可优化"] --> B["哈希网格查询顶点 SDF"]
  B --> C["Marching Tetrahedra<br/>提取水密网格"]
  C --> D["NVDiffrast 光栅化<br/>深度 + 法线"]
  D --> E["深度偏移采样<br/>表面附近多点"]
  E --> F["外观哈希网格 + 颜色 MLP"]
  F --> G["加权混合像素颜色"]
  G --> H["L1 光度损失 + 掩码损失"]
  B -.-> V["NeuS 体渲染分支<br/>仅训练早期"]
  V -.-> H
  H --> I["梯度驱动加密 / 剪枝<br/>周期性 Delaunay 重剖分"]
  I --> A
```

**关键设计**

1. **自适应 Delaunay 四面体网格**：四面体顶点位置本身是可优化参数，借鉴 RadiantFoam 的做法周期性地重新做 Delaunay 三角剖分来维护合法连接关系，这样顶点可以自由移动、增加和删除，类似 3DGS 的致密化与剪枝。加密时对每个顶点维护位置梯度幅值的指数滑动平均，按四个角点梯度均值的比例 $$p(T_j) \propto \frac{1}{4}\sum_{k=1}^{4} \lVert \nabla_{\boldsymbol{v}_{j_k}} \mathcal{L} \rVert$$ 抽取四面体，再用均匀 Dirichlet 分布采样重心坐标插入新顶点。剪枝时把对任何训练视图都没有贡献的"被动"顶点删掉，只保留活跃顶点的直接邻居作为支撑。这让分辨率集中到误差大的复杂区域，同时控制内部冗余几何。网格提取时，若边 $$(\boldsymbol{v}_i, \boldsymbol{v}_j)$$ 两端 SDF 异号，则在边上按 $$\boldsymbol{v}_{ij} = \frac{\lvert s_i \rvert \boldsymbol{v}_j + \lvert s_j \rvert \boldsymbol{v}_i}{\lvert s_i \rvert + \lvert s_j \rvert}$$ 放置网格顶点。

2. **体渲染 → 网格渲染的混合训练**：作者发现纯网格逆渲染对 SDF 初值极其敏感，而纯体渲染又在后期给不出锐利细节。因此训练前期借助同一个哈希网格 SDF，用 NeuS 的方式把 SDF 转成密度做体渲染，得到稳定的粗几何；随后逐步降低体渲染损失权重，过渡到网格光栅化渲染去恢复细节。网格分支的颜色为 $$c = \mathrm{MLP}_{col}(\Phi_{app}(\boldsymbol{x}), \boldsymbol{d}, \Phi_n(\boldsymbol{n}))$$，其中 $$\Phi_{app}$$ 是外观哈希编码，$$\Phi_n$$ 是法线的球谐编码。

3. **深度偏移采样（Depth-Offset Sampling）**：单点着色的网格渲染容易卡在局部极小，产生凸起伪影。作者把 SDF 在表面附近按法线方向视为局部平面，像 NeuS 一样假设沿光线的不透明度服从以交点为中心的 sigmoid $$\Psi(t) = 1/(1+e^{\sigma f(t)})$$，对它做逆变换采样得到若干个偏移深度，分别着色后按对不透明度的贡献加权 $$C = \sum_i w_i c_i$$。$$\sigma$$ 可学习，控制采样带宽。作者用梯度与视线方向的余弦相似度分析发现：采样数从 1 增到 3、5，网格梯度越来越沿视线方向，表面更容易沿深度方向移动，从而修正凸起伪影、恢复凹陷结构。该方法仍基于 NVDiffrast，保留了光栅化的效率。

4. **可直接施加网格正则**：因为优化对象就是输出网格，可以直接加网格质量正则。补充材料里演示了 TetWeave 的三角形角度公平性项（惩罚偏离 $$\pi/3$$ 的内角），能得到更均匀的三角剖分，但会略微牺牲精度，所以主实验没有启用。

## 实验结果

主实验是 DTU 15 个场景的 Chamfer 距离（mm，越低越好）。作者指出 DTU 真值点云缺少物体背面，会偏向 TSDF 类方法产生的开放网格，因此对自己的水密网格做了简单的可见性过滤：去掉在少于两个输入视图中可见的三角形。下表摘取各类代表方法的均值：

| 类别 | 方法 | Mean CD↓ | 时间 |
|------|------|---------|------|
| 隐式 | NeuS | 0.84 | > 12h |
| 隐式 | Neuralangelo | 0.61 | > 12h |
| 高斯 | 2DGS | 0.80 | 10.9 min |
| 高斯 | GOF | 0.74 | 30 min |
| 高斯 | PGSR | 0.53 | 60 min |
| 网格 | MeshSplatting | 0.79 | — |
| 网格 | MILo | 0.68 | 25 min |
| 网格 | Mesh Splatting | 0.62 | 23 min |
| 网格 | IMLS-Splatting | 0.57 | 11 min |
| 网格 | **本文** | **0.53** | 30 min（H200） |

其余实验：

- **BlendedMVS（18 场景）**：均值 Chamfer 1.47，优于网格类的 MILo（1.62）、Mesh Splatting（1.71），但仍不及 PGSR（1.35）。由于 MILo、PGSR 在无掩码时会在部分场景发散，作者给它们也加了相同的 L2 掩码损失。
- **NeRF Synthetic**：用各自原生渲染器时本文平均 PSNR 29.68，低于 MILo（31.85）和 PGSR（30.44）；但只用提取网格 + 逐顶点漫反射着色渲染时，本文为 26.47，高于 MILo（24.43）和 PGSR（23.40）。作者据此认为本文的保真度更多体现在几何本身，而非依赖渲染表示。
- **消融（DTU / BMVS Chamfer）**：完整模型 0.53 / 1.47；去掉网格渲染 0.79 / 3.17；去掉混合训练 0.72 / 1.98；去掉加密 0.59 / 5.37；去掉偏移采样 0.55 / 1.56。偏移采样对均值贡献小，主要减少个别场景的凸起伪影。
- **大场景**：在 Tanks and Temples 上改用前馈模型 VGGT 预测深度得到粗 SDF 作初始化、学习残差场，能重建主体区域，但只覆盖场景中心的有界区域。
- **资源**：峰值显存约 32 GB；减小 batch 可降到 24 GB 以下、运行时间降到 14 分钟，质量略降。

## 亮点与局限

- 亮点：
  - 优化目标直接作用在最终网格上，不需要训练后再提取，网格与渲染结果一致，且可以直接加网格正则。
  - 自适应 Delaunay 网格摆脱了 NVDiffrec 类方法的固定分辨率瓶颈，能从均匀/球形初始化长出细节；消融里去掉加密后 BMVS 误差从 1.47 恶化到 5.37。
  - 深度偏移采样有清楚的机制分析（梯度更沿视线方向），改动轻量，仍在 NVDiffrast 光栅化框架内。
  - 指出并讨论了 DTU 评测对开放网格的偏置，提出可见性过滤。
- 局限：
  - 显存占用比基线高，DTU 时间是在 H200 上测得，与基线的 RTX 4090 时间不可直接比较。
  - 高光区域易出几何伪影；无界场景只能重建中心有界区域，依赖 VGGT 初始化。
  - DTU 上的结果使用了自定义的可见性过滤，与基线并非完全相同的评测流程；BlendedMVS 和 NeRF Synthetic 原生渲染指标仍落后于 PGSR / MILo。
  - 评测集中在物体级场景，大场景只有定性结果。

## 延伸思考

- 与 TetWeave（同样用自适应 Delaunay 网格提取等值面，但需要真值深度监督）和 RadiantFoam（Voronoi 渲染、不出网格）相比，本文把两者的思路拼到了纯图像监督的网格重建上；MILo 用高斯分支渲染、仅以深度/法线互监督网格，本文则让图像梯度直接回传到网格。
- 深度偏移采样本质上是在网格表面附近恢复一层"薄体积"，介于纯表面渲染和完整体渲染之间；采样带宽 $$\sigma$$ 是否应随训练退火、或按局部几何复杂度自适应，值得追问。
- 外观模型较简单（神经着色），对高光不鲁棒；结合 PBR 材质与光照分解（如 NVDiffrec 的思路）可能缓解高光区几何错误，也让输出网格更适合下游重光照。
- DTU 评测偏置的讨论提醒：比较水密网格与开放网格时，Chamfer 距离需要统一的可见性处理，否则数字未必可比。
