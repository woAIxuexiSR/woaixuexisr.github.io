---
title: "PolyFlow: Continuous Topology Embedding Flow Matching for Artist-style Mesh Generation"
authors:
  - "Chunshi Wang"
  - "Haohan Weng"
  - "Junliang Ye"
  - "Biwen Lei"
  - "Yang Li"
  - "Zibo Zhao"
  - "Zeqiang Lai"
  - "Kaiyi Zhang"
  - "Yunhan Yang"
  - "Zhuo Chen"
  - "Chunchao Guo"
  - "Yawei Luo"
category: "Geometry & Modeling"
track: "Conference"
source: "arxiv"
institution:
  - "Zhejiang University"
  - "Tencent"
  - "Tsinghua University"
  - "The Chinese University of Hong Kong"
  - "The Hong Kong University of Science and Technology"
  - "The University of Hong Kong"
tags:
  - "Mesh Generation"
  - "Flow Matching"
  - "Retopology"
  - "Topology Embedding"
  - "Diffusion Transformer"
links:
  paper: "https://doi.org/10.1145/3829340.3842265"
---

## 一句话总结
PolyFlow 先训练一个拓扑嵌入器，把离散的网格连接关系编码成可由时空距离阈值还原的连续逐顶点嵌入，再用 Flow Matching Transformer 并行去噪"位置 + 法线 + 拓扑嵌入"的联合状态，以点云为条件在数秒内生成艺术家风格网格，并能精确指定顶点数。

## 研究背景
- 领域现状：艺术家风格网格生成（自动重拓扑）主流是自回归（AR）方法。PolyGen、MeshGPT、MeshAnything、EdgeRunner、BPT、Meshtron 等把网格序列化成 token，用 Transformer 逐个预测，拓扑质量好。
- 核心痛点：AR 解码天然串行。即便有 BPT 的 75% 压缩率和 XSpecMesh 的投机解码，生成一个网格仍需数十秒到几分钟，而且串行误差累积会导致缺失部件。扩散 / Flow Matching 能并行生成，却处理不了网格连接：一条边要么存在要么不存在，是离散量，无法直接加噪去噪。
- 本文 idea：给离散拓扑找一个连续代理。借鉴 SpaceMesh 的时空距离（spacetime distance），学出逐顶点的连续嵌入，使邻接矩阵可以通过嵌入间距离阈值还原。这样整个网格就变成全连续的逐顶点状态，可以直接套用 Flow Matching。

## 方法
**整体框架**：两阶段。第一阶段训练并冻结拓扑嵌入器，把每个顶点的位置和法线映射成 32 维拓扑嵌入。第二阶段把每个顶点表示为 $$\boldsymbol{z}_i = [\boldsymbol{p}_i, \boldsymbol{n}_i, \boldsymbol{e}_i]$$（3 + 3 + 32 = 38 维），以点云特征为条件训练 Flux 风格 DiT 做 Flow Matching。推理时用户指定顶点数 $$\hat{V}$$，从高斯噪声出发并行去噪，再由拓扑嵌入解码出边和面。

```mermaid
flowchart LR
  A["输入点云"] --> B["冻结的点云 VAE 编码器<br/>Hunyuan3D-Omni"]
  N["高斯噪声<br/>V̂ 个顶点 token"] --> C["Flow Transformer<br/>50 步 Euler ODE"]
  B --> C
  C --> D["位置 p̂"]
  C --> E["法线 n̂"]
  C --> F["拓扑嵌入 ê"]
  F --> G["时空距离阈值 → 边"]
  G --> H["枚举 3-团 → 三角面"]
  D --> H
  E --> I["法线引导的绕序校正"]
  H --> I --> J["输出网格"]
```

**关键设计**

1. **拓扑嵌入器与时空距离**。嵌入器是 12 层 Transformer，输入真值顶点位置和法线，输出 $$\boldsymbol{e}_i \in \mathbb{R}^{d}$$，拆为空间分量 $$\boldsymbol{e}^s_i$$ 和时间分量 $$\boldsymbol{e}^t_i$$（各 16 维）。两点距离定义为 $$d^{\text{st}}(\boldsymbol{e}_i, \boldsymbol{e}_j) = \lVert \boldsymbol{e}^s_i - \boldsymbol{e}^s_j \rVert^2 - \lVert \boldsymbol{e}^t_i - \boldsymbol{e}^t_j \rVert^2$$，当 $$d^{\text{st}} < \tau$$（$$\tau$$ 可学习）时判为有边。这种伪黎曼度量来自 SpaceMesh，比欧氏距离在图边重建上收敛快得多。训练用采样的二元交叉熵，负样本按随机 25%、空间近邻 25%、多跳拓扑近邻 50% 混合采样，让嵌入学会区分"离得近但不相连"的顶点。

2. **联合几何-拓扑 Flow 状态**。一个 $$V$$ 顶点的网格就是 $$\boldsymbol{Z} \in \mathbb{R}^{V \times 38}$$ 的矩阵，用线性插值路径 $$\boldsymbol{z}_t = t\boldsymbol{x} + (1-t)\boldsymbol{\epsilon}$$ 做速度预测。损失按通道组加权：$$w_{\text{xyz}}=2.0$$、$$w_{\text{normal}}=0.5$$、$$w_{\text{topo}}=1.0$$。去噪器是 12 个 double-stream 块加 24 个 single-stream 块的 Flux 式 DiT，关闭位置编码（NoPE），因此顶点 token 是无序集合，token 数量就是输出顶点数，这就是精确顶点数控制的来源。

3. **无网络的网格解码**。推理后对所有 $$\hat{V}$$ 选 2 的顶点对分批计算时空距离并阈值化得到边集；面通过枚举 3-团（边两端点的公共邻居）得到，不需要单独的面预测网络。生成的法线还有第二个用途：比较几何面法线与三顶点平均法线的点积，若为负则交换顶点顺序，得到全局一致的朝外绕序。可选地用耳切法补 ≤8 条边的小孔。

## 实验结果
训练数据约 500 万个网格（公开库 + 授权资产），在训练中未见过的 Toys4K 上评测，条件为表面均匀采样的点云。CD / HD 在生成网格与真值网格表面各采 1024 点计算。

| 方法 | CD↓ | HD↓ | CD Std | HD Std |
|------|-----|-----|--------|--------|
| MeshAnythingV2 | 0.132 | 0.280 | 0.042 | 0.0548 |
| FastMesh | 0.130 | 0.271 | 0.037 | 0.0161 |
| DeepMesh | 0.016 | 0.039 | 0.012 | 0.0196 |
| BPT | 0.014 | 0.035 | 0.008 | 0.0277 |
| PolyFlow | **0.008** | **0.021** | **0.001** | **0.0118** |

相对最强的 AR 基线 BPT，CD 降低 43%，HD 降低 40%。

其他实验：
- **速度**（单张 A100）：4000 顶点时 PolyFlow 共 5.88 s，FastMesh 36.72 s，BPT 估算 554.5 s。PolyFlow 比 FastMesh 快 6.2 倍，比 BPT 快数十倍。后处理（距离解码 + 提面）始终低于 70 ms。注意 BPT 的时间是按"总时间 / 总顶点数 × 目标顶点数"线性估算的，并非实测。
- **嵌入维度消融**：d=8 时边重建精度只有 0.43，网格塌缩；d=16 精度 0.94，仍有虚假长边；d=32 时 F1 达 0.9991；d=64 的 F1 仅再提升 0.0005，端到端 HD 反而从 0.021 变差到 0.025，作者认为是状态维度变大增加了去噪难度。最终取 d=32。
- **定性结果**：与 FastMesh 相比，PolyFlow 生成的顶点分布更均匀，更接近真值重拓扑。同一点云条件下指定 250 到 3000 个顶点，形状保持一致，细节随顶点数逐步增加。去噪轨迹呈现先整体轮廓、后局部细节与连接的由粗到细过程。

## 亮点与局限
- 亮点：
  - 把"拓扑是离散的、无法加噪"这个障碍转化为学一个可逆的连续嵌入，思路清晰，让网格生成可以直接沿用图像领域成熟的 Flow Matching / DiT 方案。
  - 顶点数由 token 数直接指定，天然支持多级 LOD，这是 AR 方法做不到的。
  - 解码阶段完全是距离阈值加组合枚举，后处理开销可忽略，生成时间随顶点数增长很平缓。
- 局限：
  - 定量评测只有 Toys4K 一个数据集，指标只有 CD / HD 这类几何距离，没有直接衡量"艺术家风格拓扑"质量（如面片规整度、流形性、非流形边比例）的指标，拓扑质量的结论主要靠定性图。
  - 拓扑嵌入器是用真值位置和法线训练的，生成时位置、法线、嵌入都来自去噪器，误差会否耦合放大（如位置偏一点导致边判错）没有分析。
  - 边由阈值独立判断、面由 3-团枚举得到，不保证流形性，可能出现多余三角形或孔洞，作者也需要补孔步骤。SpaceMesh 用半边循环构造保证边流形，本文没有沿用这一点。
  - 只做三角网格、只以点云为条件；成对距离计算是 $$O(\hat{V}^2)$$，更大规模网格下的可扩展性没有展示（实验最多 4000 顶点）。
  - 训练依赖约 500 万网格和 64 卡，基线中部分方法的训练数据规模不同，比较公平性无法完全判断。

## 延伸思考
- 这一框架和 SpaceMesh 的关系值得细看：SpaceMesh 也用时空嵌入预测连接，但作为几何给定后的单独步骤；PolyFlow 把嵌入并入生成状态，与几何联合去噪。若再引入 SpaceMesh 的半边结构约束，或许能同时得到流形保证。
- 拓扑嵌入是一个可冻结的"拓扑 tokenizer"，可以迁移到四边形网格（类似 QuadGPT 的方向）、网格编辑或 inpainting 场景，例如固定部分顶点 token 只去噪其余部分。
- 关闭位置编码、把顶点当无序集合处理，与点云扩散一脉相承。顶点数一旦指定就不可变，能否让模型自适应地决定顶点数（或按局部曲率分配预算），是一个自然的追问。
- 条件编码器直接复用 Hunyuan3D-Omni 的点云 VAE，接到图像 / 文本到 3D 的上游生成管线中，就能端到端地输出可用资产。
