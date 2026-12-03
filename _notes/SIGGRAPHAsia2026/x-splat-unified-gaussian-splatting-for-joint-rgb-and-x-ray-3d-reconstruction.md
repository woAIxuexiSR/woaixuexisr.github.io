---
title: "X-Splat: Unified Gaussian Splatting for Joint RGB and X-ray 3D Reconstruction"
authors:
  - "Wangze Xu"
  - "Chu Zhou"
  - "Mae Yamaguchi"
  - "Linrui Dai"
  - "I-Chao Shen"
  - "Takashi Ijiri"
  - "Imari Sato"
category: "Reconstruction"
track: "Conference"
source: "arxiv"
institution:
  - "The University of Tokyo"
  - "National Institute of Informatics"
  - "Shibaura Institute of Technology"
tags:
  - "3D Gaussian Splatting"
  - "X-ray Tomography"
  - "Cross-Modal Reconstruction"
  - "Novel View Synthesis"
  - "Point Cloud Registration"
links:
  paper: "https://doi.org/10.1145/3829340.3842177"
  project: "https://zezeaaa.github.io/X-Splat/"
---
## 一句话总结

X-Splat 用一套共享几何参数的高斯基元同时表示物体的 RGB 外观和 X-ray 内部密度：只有靠近表面的基元额外携带颜色与不透明度，两种模态先通过干净的几何代理（MVS 点云与 CT 网格）配准，再在 X-ray 几何的约束下联合优化。结果是 RGB 质量更高、X-ray 质量不降、存储更小。

## 研究背景

- 领域现状：RGB 重建（NeRF、3DGS）只恢复外表面，把物体内部当作未观测空间；X-ray/CT 重建（NAF、X-Gaussian、R2-Gaussian）能恢复内部密度，但没有表面外观。两条线基本各自发展。
- 核心痛点：最直接的做法是每种模态单独训一个模型，但这样同一物体有两份互不对齐的几何，参数量翻倍，也无法从同一视角一致地渲染内外。最相关的先行工作 InsideOut 虽然面向两种模态，但仍是两套独立优化的高斯，再在优化后的高斯之间做层级对齐。优化后的高斯带有 floater（悬浮伪影）和过拟合细节，导致表面与内部错位；而且 X-ray 恢复出的精确几何在 RGB 优化中没被充分利用。
- 本文 idea：RGB（表面反射）和 X-ray（体衰减）是作用在同一物体几何上的两个不同前向算子。因此让两种模态共享同一套几何 $$\{\mu_i, R_i, S_i\}$$，只把真正不同的光学属性分开；用输入数据直接导出的干净几何代理做配准；再用 X-ray 导出的表面几何监督 RGB。

## 方法

**整体框架**：先从 FDK（经典锥束 CT 解析重建）初始化，只用 X-ray 做粗优化得到粗糙 X-ray 高斯；从中提取 CT 表面网格，与 RGB 视图的 MVS 点云做 PCA+ICP 配准，把 RGB 相机变换到 CT 坐标系；然后按到 CT 网格的距离选出"表面子集"并为其分配外观属性，最后在 RGB 光度损失、X-ray 光度损失和 CT 引导深度损失下联合优化统一高斯集。

```mermaid
flowchart LR
  A["X-ray 投影"] --> B["FDK 初始化"]
  B --> C["Stage 1: 仅 X-ray 粗优化"]
  C --> D["体素化 + Marching Cubes<br/>得到 CT 网格"]
  E["多视角 RGB"] --> F["MVSFormer 得到 MVS 点云"]
  D --> G["PCA + ICP 相似变换配准"]
  F --> G
  G --> H["按到 CT 网格距离构建表面子集<br/>初始化不透明度与颜色"]
  H --> I["Stage 2: 联合优化<br/>RGB 损失 + X-ray 损失 + CT 深度损失"]
  I --> J["统一高斯: RGB 新视角 + X-ray 投影/CT 体"]
```

**关键设计**：

1. **统一高斯表示**。每个基元都带共享几何 $$\{\mu_i, R_i, S_i\}$$ 和一个 X-ray 密度 $$\rho_i$$；只有属于表面子集 $$\mathcal{S}$$ 的基元再带不透明度 $$\alpha_i$$ 和球谐颜色 $$c_i$$。物理依据是：对不透明物体，RGB 信号几乎全部来自表面反射，内部基元对 RGB 像素没有贡献。RGB 用常规前到后 alpha 合成渲染，X-ray 按 Beer–Lambert 定律对密度沿射线积分，闭式结果是探测器上一组 2D 高斯的加权和（沿用 R2-Gaussian 的辐射高斯光栅化）。共享几何的好处有三点：更符合物理，几何参数只存一份更紧凑，两种模态的梯度都更新同一几何，X-ray 能弥补 RGB 光度信号对几何约束弱的问题。

2. **基于几何代理的跨模态配准**。目标是求一个相似变换 $$T \in \mathrm{Sim}(3)$$，把 RGB 相机位姿映射到 X-ray 坐标系。RGB 一侧用 MVSFormer 得到外表面点云 $$P_{mvs}$$；X-ray 一侧把粗高斯用 R2-Gaussian 的可微体素化器转成 CT 体，二值化加形态学闭运算取外壳，用 Marching Cubes 提网格并均匀采样得 $$P_{ct}$$。先用 PCA 对齐两个点云的质心、主轴和方差得到初值 $$T_{pca}$$（含平移、旋转、尺度），再做带尺度的点到点 ICP 精修，最后把 $$T$$ 作用到所有 RGB 外参：$$E_k^{rgb\to ct} = E_k^{rgb} T^{-1}$$。核心论点是：配准输入是否干净，比配准算法本身更关键。

3. **几何约束的两阶段联合优化**。Stage 1 只优化 $$\{\mu_i, R_i, S_i, \rho_i\}$$，损失为 X-ray 的 L1 + D-SSIM 加 3D 全变分正则。Stage 2 分配外观属性并联合优化全部参数，同时保留 X-ray 损失，防止 RGB 梯度把共享几何拉偏、牺牲 X-ray 质量。表面子集定义为 $$\mathcal{S} = \{ i : d_i < \tau_d \}$$，其中 $$d_i$$ 是中心到 CT 网格的距离；不透明度按高斯衰减初始化 $$\alpha_i = \alpha_{surf} \exp(-d_i^2 / 2\sigma^2)$$，颜色取最近 MVS 点的颜色。另外，从同一视角渲染 RGB 表面深度 $$D_{rgb}$$ 和 CT 网格深度 $$D_{ct}$$，施加边缘感知平滑损失：
   $$\mathcal{L}_{geo} = \mathbb{E}_r \left[ \frac{1}{\bar{D}_{ct}} \sum_{a \in \{x,y\}} \exp\left(-\lvert \nabla_a D_{ct} \rvert / \tau\right) \lvert \nabla_a D_{rgb} \rvert \right]$$
   CT 深度只提供边缘结构（stop-gradient），只允许 RGB 深度在 CT 深度有边缘的地方不连续，不强制绝对深度一致。CT 网格在 Stage 2 中每 500 步从演化中的 X-ray 体重新提取一次。

4. **双模态自适应密度控制**。每个基元分别统计 RGB 和 X-ray 的位置梯度；任一模态梯度超阈值就致密化，但 RGB 分支只作用于表面子集。剪枝要求不透明度和密度都低于阈值才删除，避免把"RGB 不可见但有 X-ray 密度"的基元删掉；表面子集中不透明度过低的基元会被降级移出 $$\mathcal{S}$$，继续参与 X-ray 渲染。

## 实验结果

数据集包括 InsideOut 数据集的 4 个场景，以及作者新建的 Flower & Insect 数据集（2 个花朵、3 个昆虫标本）。X-ray 投影按 R2-Gaussian 协议从真值 CT 体用 TIGRE 重新合成（50 张训练、120 张测试，512×512）。InsideOut 官方代码未公开，作者按论文自行复现，记为 InsideOut†。

主实验是 InsideOut 数据集上的联合重建汇总（四场景平均）。Independent 指用本文框架的单模态变体分别训练 X-ray 和 RGB 两个模型，参数量相加：

| 方法 | RGB PSNR↑ | RGB SSIM↑ | RGB LPIPS↓ | X-ray 2D-PSNR↑ | X-ray 3D-PSNR↑ | 高斯数 (k) | 存储 (MB) |
|------|-----------|-----------|------------|----------------|----------------|-----------|-----------|
| Independent | 31.20 | 0.9716 | 0.0336 | 49.76 | 38.25 | 168.8 | 17.28 |
| InsideOut† | 21.22 | 0.9122 | 0.1107 | 49.76 | 38.25 | 166.3 | 18.75 |
| 本文 | 32.59 | 0.9765 | 0.0293 | 49.81 | 38.16 | 129.1 | 12.79 |

其余实验结论：

- **单模态质量**：RGB 上，本文在 InsideOut 数据集上比两种初始化（MVS / FDK）的 3DGS 高约 1.4 dB（32.59 vs 31.20），在 Flower & Insect 上高约 2.7 dB（36.44 vs 33.72）。用 FDK 初始化的 3DGS 并不比 MVS 初始化更好，说明只给更好的初始几何不够，需要持续的几何监督。X-ray 上本文与 R2-Gaussian 基本持平。
- **配准精度**（Chamfer Distance，越低越好）：InsideOut 层级对齐 0.0978，仅 ICP 0.1453，仅 PCA 0.0250，PCA+ICP 0.0122，约为 InsideOut 的 1/8。没有 PCA 初值的 ICP 会陷入局部极小，在对称物体上甚至退化到接近零尺度。
- **消融**：去掉 CT 深度损失，RGB PSNR 降约 0.16 dB；再去掉表面子集，质量基本不变，但存储从 12.24 MB 涨到 31.19 MB（约 2.5 倍）；再把本文配准换成 InsideOut 式对齐，RGB PSNR 降约 0.9 dB，X-ray 不受影响。仅把冻结的 CT 重建作为深度先验喂给独立的 RGB 模型，只比 3DGS 高 0.06 dB，说明收益来自共享几何的联合优化。Flower & Insect 上本文存储约为 Independent 的 1/2.2（12.91 MB vs 28.17 MB）。
- **鲁棒性**：补充材料中测试了噪声、稀疏、有限角度的 X-ray 输入和稀疏 RGB 视图；作者称框架整体稳定，且 RGB 视图越稀疏，共享 CT 几何带来的 RGB 增益越大。
- 训练时间：单张 RTX A6000 上每个 InsideOut 场景约 14–21 分钟。

## 亮点与局限

- 亮点：
  - 设计简洁，物理动机清楚：几何共享、光学属性按模态分开，外观属性只给表面基元。
  - 用 MVS 点云和 CT 网格配准，绕开了优化后高斯中的伪影，配准误差降约 8 倍，并直接带来下游 RGB 质量提升。
  - 同一模型可从同一视角渲染外观与内部结构，这是两个独立模型做不到的。
- 局限：
  - 假设 RGB 信号由表面反射主导，不适用于玻璃等透明物体，也不适用于次表面散射强的材质（如生物组织、蜡）。
  - 依赖较准确的 X-ray 重建来锚定几何，X-ray 输入极度噪声或模糊时可能退化。
  - 联合训练只提升了 RGB，X-ray 与单模态基线持平，RGB 还没能反哺 X-ray。
  - InsideOut 是作者复现的版本，RGB 只有约 21 dB，差距很大；作者也说明了与原论文结果存在差异，这部分对比要谨慎看待。
  - X-ray 投影是从真值 CT 合成的，花朵的 RGB 是 Blender 渲染图，真实采集条件下两种传感器的噪声与标定误差没有被完整检验。

## 延伸思考

- 把"共享几何、属性按模态分开"推广到更多穿透性模态（如太赫兹、超声、中子成像）是自然的方向。核心前提是每种模态的前向算子都能写成作用在同一组高斯上的可微渲染。
- 要处理半透明或次表面散射材质，可以让内部基元也带体外观属性，并用 X-ray 密度作为散射系数的先验。这样能在两种模态之间建立更强的物理耦合，而不只是共享几何。
- 目前 RGB 对 X-ray 没有增益。在稀疏视角或有限角度 CT 中，RGB 提供的外表面轮廓可以作为强约束（物体外部密度为零），这可能是让 RGB 反哺 X-ray 的切入点。
- 配准依赖 PCA 初值，对高度对称或部分遮挡的物体可能不稳定，可以考虑在联合优化中把相似变换也设为可学习参数，端到端微调。
