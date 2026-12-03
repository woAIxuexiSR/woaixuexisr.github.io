---
title: "CanvasComposer: Personalized Group Photo Generation via a Multi-Reference Canvas"
authors:
  - "Gordon Guocheng Qian"
  - "Ruihang Zhang"
  - "Tsai-Shien Chen"
  - "Yusuf Dalva"
  - "Anujraaj Goyal"
  - "Willi Menapace"
  - "Ivan Skorokhodov"
  - "Meng Dong"
  - "Arpit Sahni"
  - "Daniil Ostashev"
  - "Ju Hu"
  - "Mukesh Singhal"
  - "Sergey Tulyakov"
  - "Kuan-Chieh Jackson Wang"
category: "Neural & Generative"
track: "Conference"
source: "arxiv"
institution:
  - "Snap Inc."
  - "University of Toronto"
  - "University of California, Merced"
  - "Virginia Tech"
tags:
  - "Personalized Generation"
  - "Multi-Human Composition"
  - "Text-to-Image"
  - "Diffusion Transformer"
  - "Token Pruning"
  - "LoRA"
links:
  paper: "https://doi.org/10.1145/3829340.3842194"
  project: "https://snap-research.github.io/canvascomposer"
---

## 一句话总结

让用户像在 Photoshop 里一样把多个参考人物（各自是一张 RGBA 抠图）摆放到画布上，再基于 FLUX Kontext 把这些互相独立的参考"融合"成一张身份保真、构图自然的多人合影；通过透明 latent 剪枝控制条件 token 数，通过跨参考训练消除复制粘贴伪影。

## 研究背景

- 领域现状：单人身份定制（Textual Inversion、DreamBooth、IP-Adapter 等）已较成熟；多人定制方法（UniPortrait、ID-Patch、OmniGen2、UNO 等）通常把每个参考人物编码成一组视觉 token，拼接后通过解耦交叉注意力或 in-context 方式注入预训练扩散模型。
- 核心痛点：这种"token 拼接"范式有两个问题。一是人数一多，模型难以判断哪个参考对应画面里哪个人，出现身份互换、混合、重复或遗漏；二是条件序列长度随人数线性增长，计算与显存开销大，四人场景下现有方法普遍失效。若改用一张拼贴图（collage）作为输入，人物重叠处会被遮挡，丢失身份信息。
- 本文 idea：提出"交互式定制"——用户在一张多参考画布上摆放、缩放每个人物，每个人物保留为独立的 RGBA 图像，因此重叠时也不丢像素；用 RoPE 的元素索引区分各参考，只保留不透明区域的 latent token；训练时每个人物从同一场景的不同照片中采样，迫使模型学会协调姿态和光照，而非直接复制。

## 方法

**整体框架**：以冻结的 FLUX Kontext（一个基于 DiT 的 in-context 图像编辑模型）为底座，只训练 LoRA。输入是文本提示 + 多参考画布（一组 RGBA 图像，每个人物或背景一张）。每张 RGBA 图经 VAE 编码，按 alpha 通道剪掉透明区域的 token，配上带元素索引的 3D RoPE 位置编码，所有保留 token 拼接后与噪声 latent 一起送入 DiT 的自注意力，输出一张扁平化的合影。

```mermaid
flowchart LR
  A["用户在画布上摆放/缩放<br/>多个 RGBA 人物 + 可选背景"] --> B["逐元素 VAE 编码"]
  B --> C["按 alpha 剪除透明 token"]
  C --> D["3D RoPE: [元素索引 j, x, y]"]
  D --> E["拼接条件 token"]
  T["文本提示"] --> F
  E --> F["FLUX Kontext DiT + LoRA<br/>与噪声 latent 联合自注意力"]
  F --> G["融合后的多人合影"]
```

关键设计：

1. **多参考画布与元素索引位置编码**。画布表示为 RGBA 图像集合 $$L=\{l_1,\dots,l_N\}$$，RGB 提供外观参考，alpha 标出有效区域；若给了背景，被前景人物覆盖的部分会从背景中挖掉，由模型自行补全。每个 token 的位置编码为 $$\text{pos}_i=[j_i,x,y]$$，其中 $$(x,y)$$ 是 latent 网格坐标，$$j_i$$ 是元素索引：噪声 latent 用 $$j=0$$（与 FLUX Kontext 原设定一致），每个用户放置的元素用 $$j\ge 1$$。这样完全复用底座的 3D RoPE 接口，不加额外的注意力分支或逐人 adapter，注意力层就能区分空间上重叠的不同参考。作者强调这个索引只用于区分身份，按分割器置信度排序，不带深度或前后层级语义。

2. **透明 latent 剪枝**。把每个元素的 alpha 用最近邻下采样到 latent 分辨率，只保留 $$\alpha^{\text{latent}}_i(x,y)>0.5$$ 位置的 token 再拼接。因为所有人物摆在同一张固定大小的画布上，人越多每个人占的面积越小，所以条件序列长度取决于画布上的不透明内容总量，而不是人数，消除了逐人线性增长。训练和推理使用同一套筛选规则；作者表示边界处 VAE token 虽然含少量邻近像素信息，但未观察到边界伪影。

3. **逐主体跨参考训练**。若直接从目标图里抠人放回画布作输入，输入与目标存在像素级对应，模型学会的是"外扩画面"而非重新生成，导致复制粘贴伪影（连表情姿态都照搬）。作者构建"一场景多图"数据集：随机挑一张作目标，对目标中的每个人，从同场景其余照片里随机采样他的一个抠图，缩放到目标中该人的包围盒位置；再加几何抖动、颜色抖动、高斯模糊、灰度等增强。于是不同人物来自不同源图，与目标在姿态、光照上都不一致，模型必须学会按提示和上下文进行协调。

4. **训练目标与配置**。用流匹配损失微调 LoRA：$$\mathcal{L}_{\text{cond}}=\mathbb{E}\left[\lVert v_\theta(z_t,t,z_{\text{cond}},P)-(z_1-z_0)\rVert^2\right]$$，其中 $$z_{\text{cond}}$$ 是剪枝后的画布条件 token，$$P$$ 是文本提示。训练数据为内部的 3200 万张图、600 万个场景，每场景最多 4 人；LoRA 秩 512，作用于所有注意力层，512×512 分辨率训练 20 万步，4 节点 × 8 张 A100 共训练 4 天。

## 实验结果

主实验是四人（4P）定制基准：用 FFHQ-in-the-wild 的 128 张图作身份输入、32 条提示，1024×1024 分辨率评测。指标为 ArcFace 身份相似度、HPSv3 美学分、VQAScore 图文对齐，以及成对用户研究中本文的胜率。

| 方法 | ArcFace↑ | HPSv3↑ | VQAScore↑ | 本文胜率 (%) |
|------|----------|--------|-----------|--------------|
| UniPortrait | 0.309 | 12.4 | 0.786 | 95.6 |
| ID-Patch | 0.082 | 7.13 | 0.785 | 98.0 |
| UNO | 0.077 | 12.2 | 0.840 | 94.3 |
| OmniGen2 | 0.086 | 13.0 | 0.805 | 97.8 |
| FLUX Kontext | 0.217 | 12.8 | 0.869 | 92.2 |
| Qwen-Image-Edit | 0.223 | 13.0 | 0.895 | 68.9 |
| Nano-Banana | 0.434 | 10.4 | 0.826 | 60.6 |
| 本文 | 0.533 | 12.5 | 0.840 | — |

本文的身份保真度明显领先，美学和图文对齐与基线持平，并非全部最优（Qwen-Image-Edit 的 VQAScore 更高）。作者也承认输入不对称：本文和编辑类基线拿到的是编码了布局的画布，而定制类基线只接受独立参考图。

其他实验：
- 两人（2P）基准上本文 ArcFace 0.547 仍为最高，用户研究胜率在 84.7%~98.4% 之间；单人场景下定性展示本文比基线更能摆脱参考图的姿态和表情。
- 效率：4P 基准上平均条件 token 数为 2200，去掉多参考画布（改用单张拼贴）为 5120，去掉透明剪枝为 16384；推理延迟分别为 21.2s、44.3s、91.8s。
- 重叠基准（两个参考放在画布同一区域）：拼贴输入的变体在普通 2P 上 ArcFace 0.525，与本文接近，但在重叠情形下跌到 0.164，本文为 0.416。同数据、同训练的 IP-Adapter 变体在 2P 上 ArcFace 0.485，低于本文。
- 消融：去掉跨参考训练会出现复制粘贴、类似外扩的结果。
- 超过 4 人时性能明显下降，ArcFace 在 5P 为 0.206、6P 为 0.152；底座 FLUX Kontext 本身在提示要求 5 人或 6 人时平均生成 7.75 人。

## 亮点与局限

- 亮点：
  - 用"每人一张 RGBA 图 + RoPE 元素索引"这一很轻的改动，同时解决了身份绑定歧义和输入遮挡丢失问题，几乎不改底座结构；
  - 透明 latent 剪枝让条件长度与人数脱钩，token 数减少 85% 以上，延迟降低约 4 倍；
  - 跨参考训练思路简单有效，针对的是参考式生成中常见的复制粘贴问题；
  - 交互方式直观，用户可以直接摆放人物控制相对位置，还可加背景，甚至放入非人物体（仅有零星示例）。
- 局限：
  - 训练数据为 3200 万张内部图像且无法公开，复现门槛高；
  - 超过 4 人效果明显下降，受数据（训练截断在 4 人）和底座能力双重限制；
  - 元素索引不含深度语义，输出中的遮挡和前后关系仍由底座决定，不可控；
  - 需要理解人与环境交互的场景（如让人自然坐到椅子上）仍会失败；
  - 只输出单张扁平图，不产出分层或透明结果；与定制类基线的比较存在输入信息不对称。

## 延伸思考

这篇工作的核心是把 in-context 编辑模型的位置编码维度改作"参考身份通道"，思路可推广到任意多参考条件生成（多物体、服装与人物组合等），本文在非人物体上的零星示例也说明了这一点。透明 token 剪枝和 LazyDiffusion 的区域剪枝思路互补：前者剪条件 token，后者剪去噪 token，两者结合有望进一步提速。值得追问的是：元素索引按分割器置信度排序，当人数和顺序在训练与推理间分布不同时，模型是否对索引顺序敏感？若想控制输出的遮挡顺序，作者提到可以引入深度条件或 LaRender 一类的免训练遮挡控制。与分层 RGBA 输出方法（如 LayerDiffusion、Latent Transparency）结合，有可能实现"分层输入到分层输出"的可编辑合影。
