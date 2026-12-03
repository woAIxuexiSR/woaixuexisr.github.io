---
title: "PhysReflect: Geometry and Perception Guided Diffusion for Physically-Plausible Mirror Reflections"
authors:
  - "Shuheng Ge"
  - "Hongwei Ren"
  - "Li Zhang"
  - "Xiangqian Wu"
category: "Neural & Generative"
track: "Conference"
source: "arxiv"
institution: "Harbin Institute of Technology"
tags:
  - "Diffusion Model"
  - "Mirror Reflection"
  - "Image Inpainting"
  - "Epipolar Geometry"
  - "Physical Plausibility"
links:
  paper: "https://doi.org/10.1145/3829340.3842250"
---

## 一句话总结
在深度条件 BrushNet 镜面反射补全模型的训练中，把预测的干净 latent 解码回像素空间，施加基于镜面几何（极线对应 + 边界投影）和感知（DINOv2 语义 + 球谐光照）的显式监督，使生成的镜中反射在位置、形状、外观和光照上更符合物理，且推理开销不变。

## 研究背景
- 领域现状：扩散模型画质很高，但在阴影、透视、镜面反射等物理效应上常出错；SD 3.5、Flux 乃至 GPT-5、Gemini 生成的镜中物体都会出现位置偏移、朝向错误、比例失衡和结构变形。MirrorFusion、MirrorVerse 把镜面反射合成表述为"给定镜子 mask 的条件图像补全"，靠大规模合成数据（SynMirror/SynMirrorV2）、镜外深度条件和课程式训练来提升效果。
- 核心痛点：这些方法的训练目标仍是 latent 空间的去噪 MSE，"反射物应在哪、轮廓是否对得上、外观与光照是否一致"只能从配对数据中间接学到，没有被直接约束。
- 本文 idea：训练时把单步预测的 $$\hat{\boldsymbol{z}}_0$$ 用 VAE 解码成图像 $$\hat{X}_0$$，在像素空间上直接度量镜面反射特有的几何与感知约束并反传梯度；所有辅助模型只在训练期使用，推理流程与基线完全一致。

## 方法
**整体框架**：沿用 MirrorFusion/MirrorVerse 的设定，以深度条件 BrushNet（SD v1.5）为骨干，输入为加噪 latent、被遮挡图像、镜子 mask、镜外深度图和文本提示。训练时在标准噪声预测损失之外，对解码图像 $$\hat{X}_0 = \mathcal{D}(\hat{\boldsymbol{z}}_0)$$ 施加几何损失 $$\mathcal{L}_{geo}$$ 与感知损失 $$\mathcal{L}_{perc}$$，并用随时间步变化的权重 $$w(t)$$ 退火：

$$\mathcal{L}_{total} = \mathcal{L}_{MSE} + w(t)\left(\lambda_{geo}\mathcal{L}_{geo} + \lambda_{perc}\mathcal{L}_{perc}\right)$$

```mermaid
flowchart LR
  A["加噪 latent + 掩码图 + 镜子 mask + 镜外深度 + 文本"] --> B["BrushNet 预测干净 latent"]
  B --> C["VAE 解码得到预测图像"]
  B --> L0["噪声预测 MSE"]
  C --> G["几何损失：极线对称 + 边界投影对齐 (TwinTrack)"]
  C --> P["感知损失：DINOv2 语义 + 深度/法线/球谐光照"]
  G --> W["时间步退火加权 w(t)"]
  P --> W
  W --> T["总损失"]
  L0 --> T
```

**关键设计**

1. **镜面几何与极线对称约束**：镜面由单位法向 $$\boldsymbol{n}$$ 和有符号距离 $$d$$ 定义，真实点 $$\boldsymbol{p}$$ 的虚像为 $$\boldsymbol{p}_{virt} = \boldsymbol{p} - 2(\boldsymbol{n}^T\boldsymbol{p} + d)\boldsymbol{n}$$。真实点与其虚像的两条相机射线和法向共面，于是图像坐标满足类似双视图的极线关系 $$\tilde{\boldsymbol{p}}_{in}^T F \tilde{\boldsymbol{p}}_{out} = 0$$，其中 $$F = K^{-T}[\boldsymbol{n}]_\times K^{-1}$$，只依赖法向方向。具体做法：在镜外采样 $$N$$ 个点，在镜内沿对应极线的条带上取候选点，用 DINOv2 ViT-S/14 特征做 softmax 软匹配（温度 $$\tau = 0.05$$）得到可微的期望匹配位置；再经置信度和互逆一致性过滤，惩罚匹配点到极线的距离，以及以镜面法向消失点为参照的方向偏差。选 DINOv2 而非 SIFT/ORB，是因为镜像会削弱手工描述子的效果。
2. **边界投影对齐 + TwinTrack**：极线项只约束稀疏点，管不住反射物的整体范围和轮廓。作者把镜外物体 mask 的像素按深度和内参抬升到 3D，跨镜面反射后重投影回图像，栅格化并软膨胀得到"应有的"反射区域，取其软轮廓作为目标边界 $$B_{proj}$$。预测边界则来自 $$\hat{X}_0$$ 的 Sobel 边缘图。由于训练中生成的反射可能漂移或变形，直接分割不可靠，于是提出 TwinTrack：把 GT 图和预测图当作两帧伪视频，用冻结的 SAM2 把 GT 中的轮廓提示传播到预测帧，得到镜内物体 mask。这个 mask 只作为不回传梯度的空间选择权重，与 Sobel 边缘逐元素相乘得到预测边界；梯度只经边缘图流回图像。最后用 BCE + Soft-Dice 对齐两条边界。
3. **感知损失**：语义一致性用冻结 DINOv2 特征，在镜内局部（主约束）和全图（场景级正则）两个尺度比较；光照一致性用冻结的 Lotus 从 $$\hat{X}_0$$ 估计深度和法线，一项约束深度与法线的几何相容性，另一项在镜面区域拟合二阶球谐，约束低频光照一致。作者强调这些是感知与低频光照先验，不是精确光学约束。
4. **退火监督**：高噪声时间步的 $$\hat{X}_0$$ 结构不稳，匹配、分割、光照估计都不可靠，因此 $$w(t)$$ 压低高噪声步的权重、侧重低噪声步（最终采用按时间步反比的重加权）。训练沿用 MirrorVerse 的三阶段课程：单物体 → 多物体 → 真实场景。

## 实验结果
在合成基准 MirrorBenchV2（源自 SynMirrorV2，含 201,610 个 Blender 渲染样本）的单物体和多物体划分，以及真实数据集 MSD（4,018 张室内镜子图）上评估。训练用 4 张 H100，三个阶段分别为 60k/30k/20k 步，512×512 分辨率。除常规 PSNR/SSIM/LPIPS 与 CLIP/DINO 相似度外，作者增加了衡量物理合理性的 IoU、Boundary F1 和球谐光照误差 SH_Err。

主实验（MirrorBenchV2 单物体划分）：

| 方法 | PSNR↑ | LPIPS↓ | DINO Sim↑ | IoU↑ | Bound. F1↑ | SH_Err↓ |
|------|-------|--------|-----------|------|-----------|---------|
| BrushNet-FT | 18.44 | 0.121 | 0.64 | 0.474 | 0.207 | 107.42 |
| MirrorFusion | 18.38 | 0.122 | 0.63 | 0.409 | 0.182 | 51.48 |
| MirrorVerse | 18.74 | 0.108 | 0.64 | 0.598 | 0.316 | 49.93 |
| PhysReflect | 19.14 | 0.103 | 0.68 | 0.671 | 0.406 | 15.33 |

其他结果：
- 画质指标只小幅提升，几何与光照指标的提升大得多：IoU 从 0.598 升到 0.671，Boundary F1 从 0.316 升到 0.406，SH_Err 从 49.93 降到 15.33。CLIP 相似度与对手基本持平（25.87 vs 最高 25.89）。
- 多物体划分上优势更明显：IoU 0.734（MirrorVerse 0.638），Boundary F1 0.467（0.324），逐物体平均的 m_BF1 为 0.417（0.289）。BrushNet-FT 的 CLIP 分最高，作者据此指出图文对齐分数不能代表反射布局是否正确。
- 真实场景 MSD：未在 MSD 上微调的 PhysReflect，SH_Err 为 75.95，已优于在 MSD 上微调过的 MirrorVerse（96.47）；微调后进一步降到 65.69，DINO 相似度 0.58。CLIP 相似度不是最高。
- 用户研究：9 名评估者对 200 个样本做四选一比较。在形成多数共识的样本中，PhysReflect 在视觉质量、图文语义对齐、物理合理性三项上的偏好占比分别为 82.05%、81.08%、88.10%。
- 消融：各监督项作用互补。几何项主要改善 IoU 和边界，语义项改善 DINO 相似度，光照项显著降低 SH_Err；退火监督和 TwinTrack 都有正向贡献，完整模型的整体平衡最好。
- 效率：DINOv2、SAM2、Lotus 只在训练期使用，DDIM 50 步与 UniPC 15 步下推理延迟和显存与基线基本一致。

## 亮点与局限
- 亮点：
  - 把镜面成像推导成单图内的"极线约束"，再配合 3D 投影边界，形成稀疏点加稠密轮廓两层几何监督，物理依据清楚。
  - TwinTrack 把 SAM2 当作不回传梯度的空间选择器，绕开了"生成结果还没成形就要分割"的不稳定问题，设计巧妙。
  - 所有额外开销都落在训练期，推理图不变，可直接替换现有基线。
  - 补充了 IoU、Boundary F1、SH_Err 等评估物理合理性的指标，弥补了 CLIP/PSNR 对布局错误不敏感的缺陷。
- 局限：
  - 只针对平面镜，并依赖估计出的深度、法线、内参等几何先验；在真实场景中先验出错会削弱监督。
  - 合成到真实的域差仍在；MSD 上没有确定性的渲染 GT，指标只能对照拍摄的参考图计算。
  - 新增的 IoU、Bound. F1、SH_Err 与训练损失直接相关，在这些指标上的大幅领先部分来自"按指标优化"；用户研究的评估者只有 9 人。
  - 训练成本增加（需逐步解码并调用多个冻结大模型），文中没有给出训练时间的具体对比。

## 延伸思考
- 这套方法属于 ReFL、DRaFT、PixelGen 一类的解码输出监督和预训练特征监督，本文把通用奖励换成了任务专用的物理约束。同样思路可以迁移到阴影、透视消失点、折射等其他扩散模型常出错的物理效应上。
- 极线约束只依赖镜面法向。若能从单张图可靠估计镜面平面，或许能把依赖扩展到无深度条件的文生图场景，甚至曲面镜（需分片局部线性化）。
- 训练时提供空间选择的 SAM2 传播依赖 GT 图；在无配对数据的自监督或 RL 微调设定下如何获得类似的选择器，值得追问。
