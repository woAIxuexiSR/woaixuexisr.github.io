---
title: "HarmoHOI: Harmonizing Appearance and 3D Motion for Multi-view Hand-Object Interaction Synthesis"
authors:
  - "Lingwei Dang"
  - "Juntong Li"
  - "Zonghan Li"
  - "Hongwen Zhang"
  - "Liang An"
  - "Wei Min"
  - "Yebin Liu"
  - "Qingyao Wu"
category: "Neural & Generative"
track: "Conference"
source: "arxiv"
institution:
  - "South China University of Technology"
  - "Beijing Normal University"
  - "Tsinghua University"
  - "Shadow AI"
tags:
  - "Hand-Object Interaction"
  - "Video Diffusion Model"
  - "Multi-View Video Generation"
  - "Point Tracking"
  - "Diffusion Transformer"
links:
  paper: "https://doi.org/10.1145/3829340.3842156"
  project: "https://droliven.github.io/HarmoHOI_project"
---

## 一句话总结

从单张参考图、多视角目标相机位姿和文本出发，用一个双分支视频扩散 Transformer 同时生成同步的多视角手物交互视频和 3D 点轨迹，再用一个点云扩散模块把粗糙点轨迹修正为全局对齐的度量尺度 3D 轨迹，两者在去噪过程中闭环互相增强。

## 研究背景

- 领域现状：大规模视频基础模型（Wan、HunyuanVideo 等）已具备较强的视觉先验和一定的 3D/物理一致性。把它们改造成新视角或多视角视频生成器的工作大致分三类：相机控制的单轨迹新视角渲染（DaS、Uni3C）、从单目视频做多视角生成式重建（SV4D 2.0、MV-Performer）、直接同步多视角视频生成（SynCamMaster、CAT4D）。
- 核心痛点：手物交互（HOI）有精细的手部动作、严重的自遮挡和互遮挡、复杂的局部形变。单轨迹方法不检验同一时刻其他视角下的几何一致性；生成式重建依赖源视频；同步多视角方法只做数据驱动的外观同步，缺少显式 3D 几何与运动建模，难以处理 HOI 的细粒度运动和遮挡。已有的视频-运动联合生成工作（VideoJAM 用 2D 光流，SViMo 用稀疏关键点，TesserAct 用逐像素深度）要么缺 3D 感知，要么精度或帧间平滑性不足，而且都是单视角。
- 本文 idea：作者认为 2D 视频只是 3D 世界的投影快照，多视角一致的关键在于全局对齐的 3D 几何与运动。因此把 3D 点轨迹编码成"运动伪视频"，和 RGB 视频在同一个视频扩散框架里联合去噪，再用专门的点云扩散模块恢复度量尺度、对齐多视角轨迹，并通过闭环反馈让外观和运动在去噪中共同演化。

## 方法

**整体框架**：输入单张参考图 $$\boldsymbol{I}_{\text{ref}}$$、$$V$$ 个目标相机位姿和文本，输出 $$V$$ 路同步 HOI 视频和度量尺度 3D 点轨迹 $$\boldsymbol{M}\in\mathbb{R}^{V\times T\times K\times 3}$$。核心是两个网络：$$M^2$$DiT（Mixture of Multi-view Diffusion Transformer）联合生成多视角 RGB 视频、运动伪视频和全局尺度；GloMAD（Global Motion Aligning Diffusion）把由伪视频反解出的粗糙点轨迹修正为全局对齐的 3D 轨迹。两者共享同一扩散时间步，构成闭环。训练采用混合数据的渐进式课程学习。

```mermaid
flowchart LR
  A["参考图 + 目标相机位姿 + 文本"] --> B["深度感知极线渲染: 多视角 RGB 条件图 + 深度伪图 + Plücker 射线图"]
  B --> C["M2DiT: RGB 分支 + 运动伪视频分支 + 全局尺度 token"]
  C --> D["颜色反映射 / 反归一化 / 反投影 -> 粗糙多视角 3D 点轨迹"]
  D --> E["GloMAD: 点云扩散修正 -> 全局对齐 3D 点轨迹"]
  E -->|"投影 + 归一化, 反馈给下一步去噪"| C
  C --> F["同步多视角 HOI 视频"]
  E --> G["度量尺度 3D 点轨迹"]
```

关键设计：

1. **把 3D 点轨迹做成"运动伪视频"**。直接从零训练 3D 点轨迹生成模型需要大量 3D 数据；直接用监督学习把视频模型微调成运动生成器又会因 2D-3D 域差而训练崩溃。作者把深度归一化、反转并做颜色映射，变成一段与 RGB 视频形式相同的伪视频，用与原视频 VAE 同结构的运动 VAE 编码到与 RGB 对齐的潜空间。这样运动分支从训练一开始就能复用预训练视频模型的先验。点轨迹相比光流或关键点，同时保留了跨帧对应和 3D 几何。条件侧，用 Depth Anything 3 估计的参考深度把参考图按目标位姿重投影，得到多视角的 RGB 条件图和深度伪图，再加上相对位姿的 Plücker 射线图作为相机 token。

2. **双分支多视角 DiT 块**。在 Wan 2.1 的单视角 DiT 块基础上，每块依次做视角内时空注意力、视角间几何注意力（每个时间步内跨视角交互 token）、跨分支双向调制（RGB 分支和运动分支互相调制，保证 2D-3D 一致）、文本交叉注意力和前馈层。由于伪视频经过归一化丢失了尺度，额外引入可学习的尺度 token 回归全局度量尺度 $$\boldsymbol{s}$$。训练目标是 Rectified Flow 下两路速度场加尺度的 MSE：$$\mathcal{L}_{M^2\text{DiT}}=\mathbb{E}\big[\lVert\hat{\boldsymbol{v}}_V-\boldsymbol{v}_V\rVert_2^2+\lVert\hat{\boldsymbol{v}}_{M_{sv}}-\boldsymbol{v}_{M_{sv}}\rVert_2^2+\lVert\hat{\boldsymbol{s}}-\boldsymbol{s}\rVert_2^2\big]$$。

3. **GloMAD 与闭环互增强**。伪视频经 VAE 解码和逐像素优化后反解出的 3D 轨迹往往不准，GloMAD 把它当作条件，做条件生成：堆叠视角内时间注意力、带相机条件的视角间几何注意力和前馈层，主体基于 Point Transformer V3 的稀疏卷积。损失为速度 MSE 加 Chamfer 距离：$$\mathcal{L}_{\text{GloMAD}}=\mathbb{E}\big[\text{MSE}(\hat{\boldsymbol{v}}_M,\boldsymbol{v}_M)+D_{\text{chamfer}}(\hat{\boldsymbol{M}},\boldsymbol{M})\big]$$。推理时借鉴 SViMo 的做法：每个去噪步先用 GloMAD 根据当前伪视频得到对齐点轨迹，再投影、归一化、编码成潜变量注入 $$M^2$$DiT 的运动潜变量作为引导；$$M^2$$DiT 走一步后，再把新的粗轨迹交给 GloMAD 更新，如此交替。

4. **混合数据渐进式课程学习**。同步多视角且带 3D 运动标注的 HOI 数据极少，于是分阶段训练：预热阶段用 10% HOIGen1M 训练 Wan 主干的图生视频；阶段一用全部 HOIGen1M（单视角野外 HOI 视频，深度和位姿用 Depth Anything 3 伪标注）加入双分支，学习外观与几何的对应；阶段二混入 SynCamVideo（Unreal Engine 5 渲染的 10 机位多视角视频），加入视角间几何注意力，学习跨视角外观一致；阶段三加入 TACO（12 视角实验室采集，带精确 3D 标注），学习多视角外观与几何的统一建模。

## 实验结果

模型基于 Wan 2.1-1.3B-T2V，一次生成 6 个视角、49 帧、256×384 分辨率，在 8 张 A100 上训练。测试集是 TACO 中留出的物体和动作。所有基线都用其开源代码在同一数据上微调。主实验为视频质量对比（单视角指标来自 VBench，多视角指标沿用 SynCamMaster 的匹配像素数和跨视角 CLIP 相似度）：

| 方法 | 类型 | 主体一致性↑ | 动态程度↑ | 匹配像素↑ | CLIP-V↑ |
|------|------|------------|----------|----------|---------|
| WAN 2.1 | 单视角逐个生成 | 0.5408 | 0.9785 | 246.3 | 71.84 |
| SViMo | 单视角逐个生成 | 0.8872 | 0.9634 | 383.2 | 82.45 |
| DaS | 新视角 | 0.9151 | 0.9713 | 484.7 | 83.01 |
| SV4D 2.0 | 多视角 | 0.8024 | 0.9931 | 446.8 | 81.33 |
| SynCamMaster | 多视角 | 0.8657 | 0.8592 | 410.4 | 78.97 |
| 本文 | 多视角 | 0.9342 | 0.9846 | 535.8 | 83.18 |

本文的多视角一致性最好。作者也指出，DaS 主体一致性高部分是因为相机控制弱、生成的新视角接近源视频；SV4D 2.0 动态程度最高部分是因为它额外输入了源视角视频。

其余实验：

- **3D 运动**：对比 Geo4D、GeometryCrafter、Depth Anything 3 这类逐视角从视频重建 3D 的方法（多视角结果事后用 ICP 对齐）。本文在单视角 Chamfer 距离（0.0097，对比 DA3 的 0.0241）、多视角 RPE（34.7，对比 61.9）和 PI（34.24，对比 11.05）上明显领先，穿模率（0.0571）和未接触率（0.12）也最低。基线的主要问题是跨视角点云出现"分层偏移"。
- **泛化**：在从 TACO、DexYCB、OakInk2 抽取的 90 个分布外样例上，多视角匹配像素 527.3、多视角 RPE 37.1，与 TACO 测试集上的 535.8 和 34.7 接近。
- **消融**：改为单视角逐个生成时，多视角匹配像素降到 335.1、RPE 升到 73.8；去掉视频-运动联合扩散只剩纯多视角视频模型，匹配像素 438.4；去掉 GloMAD、只靠伪视频反解点轨迹，RPE 升到 47.6；只用 TACO 训练、不做三阶段混合课程，结果为 522.5 / 38.4，退化较轻。

## 亮点与局限

- 亮点：
  - 把 3D 点轨迹编码成伪视频，用与 RGB 相同的 VAE 结构进入视频潜空间，让运动生成直接复用视频基础模型的先验，回避了从零训练 3D 生成模型的数据需求。
  - 单一扩散流程中同时产出多视角视频和全局对齐的度量尺度点轨迹，比"先生成视频再逐视角重建"更一致，也不需要 ICP 后处理。
  - $$M^2$$DiT 与 GloMAD 在去噪过程中闭环交替，几何修正结果可以反过来约束视频生成。
  - 混合数据课程学习用大规模单视角野外数据、合成多视角数据和少量实验室数据分层注入能力。
- 局限：
  - 配对的多视角 HOI 视频与 3D 运动数据仍然稀缺，只有第三阶段的 TACO 提供真值，且只有 12 个视角，分布偏移大时多视角生成会退化。
  - 典型失败是多视角度量尺度估计误差导致的跨视角点轨迹分层偏移。
  - 分辨率（256×384）和视角数（6）偏低，输出是点轨迹而不是可任意视角渲染的 4D 表示。
  - 运动评测的基线是"从视频重建 3D"的方法，与本文"从单图生成 3D"的设定并不完全对等。

## 延伸思考

本文延续了 SViMo 的"视频与运动联合扩散 + 闭环反馈"思路，把运动表示从稀疏关键点升级为稠密 3D 点轨迹，并扩展到同步多视角。"把非 RGB 模态包装成伪视频、复用视频 VAE 和 DiT"的做法与几何生成类工作（GeometryCrafter 等用视频扩散预测点图）是同一趋势，说明视频基础模型可以当作通用的时空生成主干。值得追问的问题有：GloMAD 的闭环反馈在每个去噪步都调用一次点云网络，推理开销有多大；全局尺度只用一个 token 回归，场景尺度变化大时是否够用；作者提出的下一步是用更稠密的多视角数据训练 4D 高斯表示，以实现任意视角渲染，这也可以和 HOI 物理仿真或接触约束结合，进一步降低穿模和悬空。
