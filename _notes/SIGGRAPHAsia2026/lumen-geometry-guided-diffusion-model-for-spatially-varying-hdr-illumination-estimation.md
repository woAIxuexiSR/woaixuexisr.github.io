---
title: "LUMEN: Geometry-Guided Diffusion Model for Spatially-Varying HDR Illumination Estimation"
authors:
  - "Hongze Chen"
  - "Fangyu Lin"
  - "Runze Zhang"
  - "Lingting Zhu"
  - "Weikai Chen"
  - "Zeyu Hu"
  - "Yingda Yin"
  - "Keyang Luo"
  - "Xin Wang"
  - "Zehong Lin"
  - "Jun Zhang"
category: "Rendering"
track: "Conference"
source: "arxiv"
institution:
  - "The Hong Kong University of Science and Technology"
  - "LIGHTSPEED"
  - "Lingnan University"
tags:
  - "Lighting Estimation"
  - "Spatially-Varying Illumination"
  - "HDR Environment Map"
  - "Diffusion Model"
  - "Diffusion Transformer"
  - "Virtual Object Insertion"
links:
  paper: "https://doi.org/10.1145/3829340.3842306"
  project: "https://stopaimme.github.io/lumen/"
  code: "https://github.com/stopaimme/lumen"
---
## 一句话总结

LUMEN 把"在场景任意位置估计 HDR 环境光"重新表述为条件生成中的补全问题：先用 VGGT 从单张或多视角图像重建粗点云，在查询位置渲染出一张残缺的全景图作为几何条件，再与多视角 SigLIP 特征一起送进 LoRA 微调的 FLUX.1 DiT，生成完整的 HDR 环境贴图。

## 研究背景

- **领域现状**：光照估计常用于 AR、重光照和虚拟物体插入。主流做法要么只回归一张全局环境贴图（Gardner、StyleLight 等），要么利用几何推断空间变化光照：逐像素环境贴图、球谐/球面高斯参数、体积光场，或像 4DLighting 那样用 SDS 把 2D 扩散先验蒸馏进 4D MLP 光场。DiffusionLight、LuxDiT 等生成式方法把画质拉上来了，但只估计全局光照，缺乏空间理解。
- **核心痛点**：带几何的空间变化方法大多依赖回归或低维参数化，高频光照（集中的光源、细节）丢失，结果过平滑，在没观测到的区域退化严重。生成式方法画质好，却不知道"光在空间里怎么变"。
- **本文 idea**：从重建几何在查询点渲染出的残缺全景，已经编码了该位置的可见性和遮挡，只是缺了没看到的区域和高频细节。于是把任务当成"从部分观测补全完整光照分布"，让扩散模型的自然光照先验来补，查询位置一变，条件图就变，生成的光照随之变化。

## 方法

**整体框架**：输入 $$N$$ 张图像 $$I$$（$$N=1$$ 即单视图），用 VGGT 前馈估计每张图的深度 $$D$$、内参 $$K$$ 和外参 $$[R \mid t]$$，反投影得到场景点云；在查询位置 $$\boldsymbol{x}=(x,y,z)$$ 放一个等距柱状相机，渲染出残缺 LDR 全景 $$H_p$$。多视角图像和 $$H_p$$ 作为条件输入 DiT，去噪得到的潜变量经 VAE 解码成 LDR 全景，再做逆色调映射得到 HDR 环境贴图。

```mermaid
flowchart LR
  A["单/多视角图像 I"] --> B["VGGT: 深度 + 相机参数"]
  B --> C[场景点云]
  C --> D["在查询点 x 渲染残缺全景 H_p"]
  A --> E["SigLIP + 线性层 → f_I"]
  D --> F["VAE 编码 → f_Hp"]
  E --> G["拼接 f_I ; f_Hp ; 噪声潜变量<br/>+ 视角感知 RoPE"]
  F --> G
  G --> H["DiT（FLUX.1-dev + LoRA）"]
  H --> I[VAE 解码 LDR 全景]
  I --> J["逆 Reinhard → HDR 环境贴图"]
```

**关键设计**：

1. **以残缺全景作显式空间条件**。作者没有把 3D 坐标直接喂给网络，而是给出"站在该点看出去，已重建几何长什么样"的全景图。它天然携带遮挡和可见性信息，位置与条件一一对应，空间变化因此成为显式信号。查询点可以取在场景任意位置，不限于表面像素。

2. **不同条件分别编码，再统一成 token 序列**。作者认为透视图和全景图的 2D 空间形式不同，像 LuxDiT 那样把条件 token 与潜变量直接拼接，预训练模型难以融合多视角信息。因此多视角图像用 SigLIP 提语义特征（负责布局、色温、风格），再经可学习线性层投到 VAE 潜空间，得到 $$f_I \in \mathbb{R}^{N\times h\times w\times c}$$；残缺全景用预训练 VAE 编码，得到 $$f_{H_p}$$，以保留视觉细节。两者与噪声潜变量 $$z_L$$ 沿 token 维拼接，经 DiT 的全局注意力融合。

3. **视角感知 RoPE 索引**。每个输入（每张视图、残缺全景、噪声潜变量）的 token 放进共享的位置索引空间：$$\phi(i,j,t) = (i,j,0) + \sum_{k=1}^{t}(1,0,o_k)$$，其中 $$o_k$$ 是与分辨率相关的偏移。累加偏移把不同输入在索引空间中隔开，避免索引冲突，也控制视图间的间隔。去噪写作 $$\hat{z}_L = \mathrm{DiT}([f_I; f_{H_p}; z], \phi)$$，用标准 flow matching 损失训练：$$\mathcal{L} = \mathbb{E}\,\lVert v_\theta(z_t; t, f_I, f_{H_p}) - (\epsilon - z_0) \rVert_2^2$$。

4. **HDR 表示与训练数据**。HDR 值域是 $$[0,+\infty)$$，作者只用 Reinhard 色调映射 $$H_L = H/(1+H)$$ 压到 $$[0,1]$$，并称其效果与"Reinhard + 归一化 log"双映射相当。数据分两部分：
   - **合成空间变化数据**：基于改造的 Infinigen Indoors 生成 700 个室内场景。改造包括新增 200 种 BSDF 材质、约束房间形状（矩形、凸包、L 形），背景从 557 张 HDRI 中采样或使用随机天空。每个场景绕一圈放 12 个相机，高度和俯仰按正弦调制；在场景凸包内均匀采样 6~9 个光探针，在每个相机视锥内再采样 1~3 个，并用射线求交保证附近没有遮挡物。
   - **真实全局数据**：来自四个公开来源的 1,527 张 HDRI，随机裁出 50°~80° 视场的透视图，并随机套用 Gamma2.4、Filmic、ACES 等色调映射，作为单图到全局光照的训练对。

实现上，FLUX.1-dev 用 LoRA 微调 20,000 步，batch size 8，输出与点云渲染的分辨率均为 1024×512，在 8 张 H20 上训练。

## 实验结果

评测采用三球协议：用预测的 HDR 贴图渲染漫反射、哑光金属、镜面三种球，与 GT 渲染对比。主实验为空间变化光照估计，下表摘取哑光（Matte）球的结果。

| 场景 | 方法 | RMSE↓ | si-RMSE↓ | 角误差↓ | SSIM↑ |
|------|------|-------|----------|---------|-------|
| Infinigen（单视图） | DiffusionLight | 0.228 | 0.180 | 4.053 | 0.679 |
| | 4DLighting | 0.207 | 0.134 | 2.418 | 0.754 |
| | 本文 | 0.149 | 0.108 | 3.382 | 0.832 |
| Laval Indoor SV（真实，单视图） | DiffusionLight | 0.289 | 0.169 | 3.604 | 0.728 |
| | 4DLighting | 0.247 | 0.180 | 3.753 | 0.698 |
| | 本文 | 0.216 | 0.154 | 3.493 | 0.769 |
| Infinigen（多视图） | 4DLighting | 0.231 | 0.124 | 2.397 | 0.762 |
| | 本文 | 0.095 | 0.058 | 2.416 | 0.942 |
| In-the-wild（多视图） | 4DLighting | 0.204 | 0.111 | 1.784 | 0.773 |
| | 本文 | 0.118 | 0.065 | 1.898 | 0.907 |

- **空间变化**：在合成数据上，本文的 RMSE、si-RMSE、SSIM 大多领先，角误差则普遍输给 4DLighting。作者解释为 4DLighting 只在 Infinigen + Blender 数据上训练，带有很强的数据集特定色调先验。从单视图换到多视图，本文提升明显（Infinigen 哑光球 SSIM 从 0.832 升到 0.942），4DLighting 几乎没有提升，定性结果中还出现伪影和周期性纹理。作者称本文在真实的 Laval Indoor SV 上"所有指标都超过基线"，但表中漫反射球的 RMSE 是 4DLighting 更低（0.169 对 0.183），这一说法并不完全成立。
- **全局光照（单张裁剪图）**：在 Laval Indoor 和 Laval Outdoor 上与 StyleLight、DiffusionLight、LuxDiT 比较，本文几乎在所有指标上最好。例如 Laval Indoor 漫反射球的 si-RMSE 为 0.046，LuxDiT 为 0.056。例外是：Laval Outdoor 漫反射球的角误差（2.940）不如 LuxDiT（2.794）和 DiffusionLight（2.838）；Laval Indoor 镜面球的角误差（6.257）也略高于 LuxDiT（6.099）。
- **消融**：去掉合成数据（Single-only）后，空间变化场景基本失效，In-the-wild 漫反射球的 RMSE 从 0.104 涨到 0.502；只用合成数据（Infinigen-only）则因域差导致真实图像上的保真度下降；去掉 SigLIP 后，布局和色度恢复变差，Laval Indoor 漫反射球角误差从 2.700 升到 4.776。

## 亮点与局限

- **亮点**：
  - 用"在查询点渲染残缺全景"作为空间条件，几何约束和生成先验各管一部分，概念简洁，而且天然支持任意位置、任意数量的输入视图。
  - 同一个模型同时处理全局光照与空间变化光照、单视图与多视图，多视图信息能实际转化为精度提升。
  - 构建了带密集光探针的 700 场景合成数据集，并与真实 HDRI 混合训练，消融结果显示两类数据缺一不可。
- **局限**：
  - 作者承认，输入覆盖不足时模型只是从学到的分布里采样未观测区域，结果合理但不保证与真值一致，更接近"几何引导的生成"而非重建。
  - 只用 Reinhard 色调映射，在直射阳光、强聚光灯等极端动态范围下可能导致光源强度数值不稳和色偏。
  - 不处理时空变化的光照，各查询点独立生成，点与点之间的一致性靠条件图隐式保证，没有显式约束。
  - 角误差（色度）上多次输给 4DLighting 或 LuxDiT，"全面领先"的表述需要打折扣。
  - 依赖 VGGT 重建，几何误差会直接传进条件全景，论文没有单独分析重建质量对结果的影响。

## 延伸思考

- 与同期的 LIMO（Lighting in Motion）思路相近，都是给扩散模型加更丰富的几何条件来获得空间感知。两者在条件设计和时序处理上的差异值得对比。
- 作者提出的自然延伸是换用视频扩散模型，借其时空一致性同时处理多个查询点或动态光照。另一个方向是把多个查询点的结果蒸馏回一个显式光场（如高斯或探针网格），以获得严格的空间一致性。
- 残缺全景只用了 LDR 颜色。若把重建得到的法线、深度或估计的发光区域也编码进条件，可能有助于缓解光源强度估计不准的问题。
- HDR 上限受 Reinhard 映射限制。可以考虑在潜空间中单独预测高光强度通道，或沿用此前工作的"Reinhard + 归一化 log"双映射并加一致性约束，在动态范围和计算开销之间取舍。
