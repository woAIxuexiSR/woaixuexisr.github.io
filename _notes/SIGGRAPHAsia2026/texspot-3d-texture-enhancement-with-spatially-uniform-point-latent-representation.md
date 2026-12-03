---
title: "TexSpot: 3D Texture Enhancement with Spatially-uniform Point Latent Representation"
authors:
  - "Ziteng Lu"
  - "Yushuang Wu"
  - "Chongjie Ye"
  - "Yuda Qiu"
  - "Jing Shao"
  - "Xiaoyang Guo"
  - "Jiaqing Zhou"
  - "Tianlei Hu"
  - "Kun Zhou"
  - "Xiaoguang Han"
category: "Neural & Generative"
track: "Conference"
source: "arxiv"
institution:
  - "The Chinese University of Hong Kong, Shenzhen"
  - "ByteDance"
  - "Shenzhen University"
tags:
  - "Texture Enhancement"
  - "Texture Generation"
  - "Diffusion Transformer"
  - "Flow Matching"
  - "VAE"
  - "Latent Representation"
links:
  paper: "https://doi.org/10.1145/3829340.3842181"
  project: "https://texlet-arch.github.io/TexSpot-page"
  code: "https://github.com/texlet-arch/TexSpot"
---

## 一句话总结
TexSpot 把网格表面切成数千个小而平的纹理块，每块用 2D 编码器提特征、再由 3D 编码器结合空间位置压成一个"点上挂潜向量"的 Texlet 表示，然后在这个潜空间里训练条件流匹配 DiT，对多视角扩散等管线产出的粗糙 3D 纹理做增强（超分、去伪影）。

## 研究背景
- 领域现状：主流 3D 纹理生成依赖 2D 扩散先验，先生成多视角图像再反投影到网格上（如 Hunyuan3D、MVPaint、SeqTex）。这些方法在不断改进跨视角一致性。
- 核心痛点：投影式管线天然存在视角不一致和自遮挡问题，结果常有接缝、错位和缺失区域。做后处理增强时，表示方式是关键：UV 贴图紧凑高效，但展开时有 3D 到 2D 的畸变，复杂几何上很难得到好的参数化；点表示（Point-UV Diffusion、TexGaussian）空间上下文好，但纹理精度和点密度绑定，高分辨率代价很高。通用 2D 超分（DiffBIR 等）直接作用在 UV 图上缺乏 3D 感知；PBR-SR 逐渲染视图超分再优化，全局一致性难保证。
- 本文 idea：设计一种兼顾两者的表示 Texlet。用数量固定、空间上较均匀分布的"锚点"承载潜向量，每个锚点对应一块局部纹理 patch；patch 内部的细节由 2D 图像编码器表达，patch 之间的全局关系由 3D 编码器建模。这样纹理精度不再受点密度限制，表示又规整到适合扩散模型学习。

## 方法
**整体框架**：三步。先把网格重网格化并按几何属性聚成约 $$N$$ 个小而平、近凸的面片簇（纹理 patch）；再用两级的 TexSpot VAE 把所有 patch 编码成 $$X \in \mathbb{R}^{N\times d}$$ 的 Texlet 潜表示；最后训练一个以输入（低质量）纹理的 Texlet 为条件的流匹配 DiT，生成增强后的 Texlet，并用冻结的解码器解回纹理块贴回网格。

```mermaid
flowchart LR
  A["输入网格 + 粗糙纹理"] --> B["重网格化 + 面片聚类"]
  B --> C["每个 patch 展开为 R×R 小图"]
  C --> D["2D 编码器 (SD-VAE)"]
  D --> E["3D 编码器 + 位置编码"]
  E --> F["条件 Texlet X'"]
  F --> G["流匹配 DiT"]
  G --> H["增强后 Texlet"]
  H --> I["3D 解码器 → 2D 解码器"]
  I --> J["纹理块贴回网格"]
```

**关键设计**：

1. **纹理 patch 划分**。借鉴 Meshlet 的思路，好的簇应当小（畸变小）、平（避免背面）、近凸且饱满（编码效率高）、投影后无自重叠。做法是在细分后的网格的面对偶图上反复收缩合并代价最小的边，代价为 $$C = w_1 E_{\text{fit}} + w_2 E_{\text{dir}} + w_3 E_{\text{shape}} + w_4 E_{\text{count}}$$。四项分别衡量平面拟合误差的变化、平均法向偏差、边界的细长或凹陷程度，以及面数与预设容量 $$N_{\max}$$ 的差距。最终得到数量接近 $$N_{\max}$$ 的 patch。由于每块足够平，展开成小方图几乎无损。

2. **局部-全局两级 VAE**。第一级用预训练的 SD-1.5 图像 VAE 编码每个 patch 小图，得到 $$\phi_i \in \mathbb{R}^{r\times r\times d_\phi}$$。第二级把 $$\phi_i$$ 与 patch 中心坐标 $$p_i$$（及法向）的位置编码一起送入 8 层 3D 编码器，压缩成低维 Texlet $$X$$。这一步让图案相似、相互连贯的 patch 之间共享信息，因此潜维度 $$d$$ 可以远小于 $$d_\phi$$。解码用 16 层 3D 解码器还原 patch 特征，再由 2D 解码器还原纹理块。损失为 $$\mathcal{L} = \alpha \mathcal{L}_{\text{patch}} + \beta \mathcal{L}_{\text{render}} + \gamma \mathcal{L}_{\text{kl}}$$，即 patch 特征 MSE、整网格渲染损失和 KL 正则。SD-VAE 会被联合微调。

3. **Texlet 上的条件流匹配增强**。DiT 采用 rectified flow，$$X_t = (1-t)X_0 + t\epsilon$$。输入纹理按同一几何划分编码为 $$X'$$ 作为条件，优化条件流匹配目标 $$\lVert v_\theta(X_t, t \mid X') - (\epsilon - X_0) \rVert_2^2$$。为了让模型多关注"坏" patch，损失按 patch 加权：权重 $$\alpha_i$$ 为 $$\lVert x_i - x'_i \rVert_2^2$$ 的 softmax，即与高质量目标差距越大的 patch 权重越高。训练时以一定概率丢弃条件以支持 classifier-free guidance。

## 实验结果
数据：自建 10 万个带 4096×4096 贴图的高质量网格。低质量输入仿照 Real-ESRGAN 程序化合成，退化手段包括降采样、模糊、噪声、JPEG 压缩以及 Trellis 生成的失真。指标在环绕物体的 150 张渲染视图上计算。主实验为 3D 纹理超分对比（PBR-SR* 和 hy2.1* 为作者复现或改造的版本）：

| 方法 | PSNR↑ | SSIM↑ | LPIPS↓ | FID↓ |
|------|-------|-------|--------|------|
| CAMixerSR（UV 图上 2D 超分） | 28.36 | 0.8157 | 0.0488 | 54.95 |
| DiffBIR（UV 图上 2D 修复） | 25.13 | 0.6279 | 0.0750 | 72.78 |
| hy2.1*（Hunyuan3D-2.1 多视角增强） | 28.12 | 0.7934 | 0.0624 | 76.58 |
| hy2.1* w/ CAMixerSR | 28.79 | 0.8258 | 0.0446 | 56.14 |
| PBR-SR* | 27.31 | 0.8097 | 0.0541 | 65.04 |
| **TexSpot** | **30.04** | **0.8386** | **0.0324** | **44.02** |

其余结论：
- 定性上，直接在 UV 图上做 2D 超分会在眼睛、花纹等处产生畸变；多视角增强的全局一致性更好，但细节恢复不足；PBR-SR 局部更锐利，但在 patch 边界处有伪影。
- VAE 重建消融：patch 数从 2048、4096 增至 8192 时，PSNR 依次为 26.04、30.50、34.21。到 8192 时重建已接近真值，再增加收益不明显。把 SD-VAE 换成专门训练的卷积模块 NFNet，PSNR 降到 25.73，说明 2D 图像先验对泛化很重要。
- 在扫描物体、扫描场景以及 Meshy-6、Tripo3D-3.0 等商业模型生成的纹理上也有定性增强展示。

## 亮点与局限
- 亮点：
  - Texlet 表示把纹理精度从点密度中解耦。点的数量固定，保证结构规整、便于做扩散；细节交给 2D patch 和 SD-VAE 先验承载。
  - 划分过程的四项代价设计清楚，直接服务于"展开无损"和"编码高效"两个目标。
  - 按 patch 误差加权的流匹配损失简单直观，有助于把模型容量集中到差的区域。
- 局限：
  - 作者承认：几何感知聚类在噪声大或质量很差的网格上不稳定；作为事后增强，严重缺失或幻觉的内容无法完全纠正。
  - 实验部分开头说要评估超分和补全（inpainting）两项任务，但正文只给出超分的定量与定性结果。
  - 训练对和测试集都由合成退化构造，与真实生成管线的误差分布是否一致只靠定性案例支撑。基线中 PBR-SR 是作者自己复现的。
  - 消融只覆盖 VAE 重建（patch 数和 2D 编码器），没有针对 DiT 的加权损失、CFG 等增强阶段设计做消融。

## 延伸思考
- Texlet 与 TRELLIS 等结构化 3D 潜表示思路相近，区别在于以 2D patch 为单元，更容易直接复用 2D 图像 VAE 和扩散先验。它能否作为原生 3D 纹理生成（而非增强）的潜空间值得关注，作者也把这列为未来工作。
- 目前只处理 RGB 颜色。扩展到 PBR 材质（albedo、roughness、metallic）时，多通道如何共享 patch 划分和潜空间，是一个自然的追问。
- patch 划分依赖几何，可微或可学习的划分方式也许能缓解在低质量网格上的不稳定问题。
