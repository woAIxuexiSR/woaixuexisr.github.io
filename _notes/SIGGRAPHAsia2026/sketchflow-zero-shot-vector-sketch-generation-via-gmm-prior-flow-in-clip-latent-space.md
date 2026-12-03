---
title: "SketchFlow: Zero-Shot Vector Sketch Generation via GMM Prior Flow in CLIP Latent Space"
authors:
  - "Jin Zhou"
  - "Hongliang Yang"
  - "Pengfei Xu"
  - "Hui Huang"
category: "Neural & Generative"
track: "Conference"
source: "arxiv"
institution: "Shenzhen University"
tags:
  - "Vector Sketch Generation"
  - "Flow Matching"
  - "Optimal Transport"
  - "CLIP"
  - "Diffusion Model"
  - "Zero-Shot Generation"
links:
  paper: "https://doi.org/10.1145/3829340.3842307"
  code: "https://github.com/doudin404/SketchFlow"
---
## 一句话总结
只用带 345 个类别标签的 QuickDraw 草图训练，SketchFlow 在 CLIP 隐空间里用"以文本嵌入为中心的 GMM 先验 + OT 条件流匹配"把文本嵌入搬运到"渲染草图的 CLIP 特征"分布，再用 1D U-Net + Transformer 混合扩散解码器生成笔画序列，从而对训练词表之外的提示词做零样本矢量草图生成。

## 研究背景
- 领域现状：文本驱动的矢量草图生成主要有三条路线。优化式方法（CLIPDraw / CLIPasso、DiffSketcher、SVGDreamer、NeuralSVG 等）借 CLIP 或扩散先验逐张优化贝塞尔曲线；栅格方法（Scale-Adaptive Diffusion）直接生成图像；LLM 方法（SketchAgent，以及 IconShop、StarVector 等）直接输出 SVG 序列。另有 SketchRNN、StrokeFusion 等在 QuickDraw 上训练的轨迹生成模型。
- 核心痛点：优化式方法慢、不稳定、易出噪点，也不像人画的；栅格方法缺少笔画拓扑约束，会出现粗细不一、半透明、意外分叉；LLM 方法的笔画逻辑偏离人类习惯，显得僵硬。端到端训练又缺少成对的细粒度"文本–矢量草图"数据：最大的人类手绘数据集 QuickDraw 只有 345 个离散类别名。所以，在只有类别标签的条件下，模型很难泛化到词表外的概念。
- 本文 idea：借预训练 CLIP 的共享语义空间绕开逐张文本标注，把跨模态对齐看成 CLIP 隐空间里的分布搬运问题。先给每个类别的文本嵌入加噪声，构成连续的 GMM 先验，再用 OT 条件流匹配学一条确定性的、走直线的向量场，把它搬到渲染草图的 CLIP 特征分布上。词表外的文本嵌入也能顺着周围学到的流场落到合理的草图特征区域。

## 方法
**整体框架**：推理时，提示词经 CLIP 文本编码器得到嵌入，作为 ODE 起点；OT 流匹配网络把它积分到"渲染草图 CLIP 嵌入" $$z_{\text{target}}$$；混合扩散解码器以 $$z_{\text{target}}$$ 为条件，从纯噪声去噪出等距点序列形式的笔画轨迹。

```mermaid
flowchart LR
  A["文本提示 / 参考图像"] --> B["CLIP 编码器"]
  B --> C["起点 z0：文本嵌入加噪 (尺度 γ)"]
  C --> D["OT-CFM 向量场 vθ<br/>Heun 积分 60 步"]
  D --> E["目标草图 CLIP 嵌入 z_target"]
  E --> F["混合扩散解码器<br/>1D U-Net + Transformer, DDPM 60 步"]
  F --> G["笔画序列 (x, y, p)"]
```

**关键设计**：

1. **草图表示与混合扩散解码器**。草图重采样为 $$L=256$$ 个等距点 $$S=\{(x_i,y_i,p_i)\}_{i=1}^{L}$$，其中 $$p_i$$ 是表示是否与前一个点相连的落笔状态。作者没有把 $$p_i$$ 当作二值，而是视为连续量并缩放到 $$\{-0.1, 0.1\}$$。这样在高噪声阶段它不会过早锁定离散状态，也不干扰全局几何的生成。骨干网络交替堆叠 1D U-Net 卷积块和 Transformer 块：卷积负责局部几何和多分辨率上下采样，Transformer 负责各尺度上的长程依赖。扩散时间步 $$t$$ 和 $$z_{\text{target}}$$ 各自编码后相加，通过 AdaLN 注入每个块，训练目标是标准的去噪损失 $$\mathcal{L}_{\text{Diff}} = \mathbb{E}\,\lVert \epsilon - \epsilon_\theta(x_t, t, z_{\text{target}}) \rVert^2$$。训练时的条件来自把真实草图渲染成黑白图、再用 CLIP ViT-B-32 编码得到的嵌入。条件是连续的 CLIP 嵌入而非类别标签，所以解码器面对新概念的嵌入也能画出连贯笔画。剩下的问题就是如何从文本得到这个嵌入。

2. **CLIP 空间中的 GMM 先验**。CLIP 文本嵌入和渲染草图嵌入之间有模态差距，直接拿文本嵌入当解码条件会生成杂乱、无法辨认的笔画。孤立的文本嵌入点也不提供连续邻域，词表外的提示词无处"落脚"。作者因此以每个类别的文本嵌入 $$z^k_{\text{text}}$$ 为中心加各向同性高斯噪声，得到 $$p_0(z) = \frac{1}{K}\sum_{k=1}^{K}\mathcal{N}(z; z^k_{\text{text}}, \sigma^2 I)$$，把稀疏的概念锚点扩展成连续的密度场，作为流匹配的源分布。

3. **OT 条件流匹配做跨模态搬运**。unCLIP 式做法以标准正态为先验、把文本嵌入当条件。作者认为，当训练数据只是离散类别簇时，这种做法遇到模糊查询会随机吸附到某个已知模式，做不到语义插值。本文改为直接以 GMM 为源分布，并按类别做条件耦合：对类别 $$k$$ 采样 $$z_0 \sim \mathcal{N}(z^k_{\text{text}}, \sigma^2 I)$$ 和 $$z_1 \sim p_1(z \mid k)$$，令 $$z_t = (1-t)z_0 + t z_1$$，回归直线速度 $$\mathcal{L}_{\text{CFM}} = \mathbb{E}\,\lVert v_\theta(z_t, t, c, \sigma) - (z_1 - z_0) \rVert^2$$。作者给出的理由是：直线路径保留了 CLIP 空间中的语义方向，ODE 轨迹互不相交，保留了语义区域的相对布局，于是新查询可以跟着周围的流场走到语义相关的草图区域。流匹配网络是带 FiLM 的残差 MLP。

4. **自适应先验方差**。作者发现单一固定的 $$\sigma$$ 不适合所有类别。为此把 $$\log\sigma$$ 也作为条件，与 $$t$$ 和文本嵌入 $$c$$ 一起编码后经 FiLM 注入；训练时随机采样 $$\sigma$$。推理时用缩放系数 $$\gamma$$ 控制查询点相对条件的采样标准差，用户可按提示词调节多样性与保真度的平衡。

训练细节：两部分在 QuickDraw 全部 345 类（约 2415 万训练样本）上联合训练约 122 万步，batch 256，8 张 RTX 3090 训练约三天。

## 实验结果
主实验是在 QuickDraw 四个结构较复杂的已知类别上做类内生成对比，每类生成 10,000 个样本，基础先验 $$\sigma=0.025$$。指标有三个：FID（256×256 栅格化）、CLIP Score（提示词为 "a sketch of [category]"），以及 RDP 点数。RDP 点数是先把轨迹按包围盒最长边归一化到 1000，再用 Ramer-Douglas-Peucker 算法以容差 2.0 简化后剩下的点数，越少表示越抽象。下表摘取 Bus 和 Cat 两类：

| 方法 | Bus FID↓ | Bus CLIP↑ | Bus RDP | Cat FID↓ | Cat CLIP↑ | Cat RDP |
|------|---------|----------|---------|---------|----------|---------|
| SketchRNN | 66.103 | 0.266 | 79.571 | 70.704 | 0.210 | 68.591 |
| StrokeFusion | 59.329 | 0.278 | 86.690 | 52.940 | 0.260 | 85.730 |
| SketchAgent | – | 0.258 | 124.429 | – | 0.214 | 93.684 |
| NeuralSVG | – | 0.224 | 278.446 | – | 0.261 | 267.091 |
| Gaussian-Prior 基线 | 9.556 | 0.265 | 98.53 | 24.568 | 0.148 | 97.15 |
| 本文 (γ=0.8) | 9.004 | 0.284 | 92.12 | 17.899 | 0.261 | 86.33 |
| 本文 (γ=1.0) | 5.810 | 0.276 | 100.35 | 14.423 | 0.254 | 95.75 |
| 真实数据集 | 0 | 0.284 | 91.88 | 0 | 0.259 | 77.83 |

SketchAgent 和 NeuralSVG 不在该数据分布上训练，因此不报 FID。本文的 FID 在四类上都远低于 SketchRNN 和 StrokeFusion。CLIP Score 与 NeuralSVG、SketchAgent 相当，RDP 点数接近真实数据。NeuralSVG 的 RDP 点数高达 200 多，说明笔画杂乱。$$\gamma$$ 增大时 FID 下降、CLIP Score 略降，体现多样性与语义贴合度之间的取舍。Gaussian-Prior 基线即 unCLIP 式的标准正态先验加文本条件，它的 FID 有时不差，但 CLIP Score 明显偏低（Cat 类 0.148），作者解释为扰动后的条件容易漂到别的类别。

其余实验：
- **词表外零样本**：对 44 个完整标签不在训练词表中的提示词，每个生成 32 个样本，不挑样本，计算平均 CLIP Score。本文得 0.2480，Gaussian-Prior 基线为 0.2024，Interp CLIP 基线为 0.2034；Interp CLIP 先在 8 个最近的 QuickDraw 文本锚点上拟合仿射权重，再把权重套到对应的草图隐向量上。本文在 44 个提示词上全部胜过 Interp CLIP。定性结果覆盖 Pikachu、Goblin、"Sun & cloud"、"Two eyes" 等，"a running cat" 这类动作修饰也能体现不同姿态。
- **用户研究**：42 名参与者，与 NeuralSVG、SketchAgent 对比，每个提示词取 10 个样本中 CLIP 分最高的一张。五项指标本文都占多数偏好，例如抽象保真度 72.85%、像人画的程度 70.73%、审美 51.71%。
- **消融**：把解码条件从原始文本嵌入线性插值到流映射后的嵌入。纯文本嵌入只产生无结构的笔画，越接近流映射结果，草图越成形，说明流映射是必需的。Gaussian-Prior 基线在概念间插值时出现结构突变、在训练模式之间跳变，本文的插值过渡平滑。
- **图像条件**：把文本嵌入换成参考图像的 CLIP 嵌入，不改结构就能做零样本的草图抽象和风格迁移。

## 亮点与局限
- 亮点：
  - 训练只用类别名作文本监督，借 CLIP 的语义结构把生成扩展到词表外的概念和修饰语。这个设定很实际：人类手绘矢量数据普遍只有类别标签。
  - "文本嵌入加噪构成 GMM 先验，再用 OT 流匹配搬到草图嵌入"这一做法简单，与 unCLIP 式基线的对比也直接支持了设计动机。
  - 生成是前向采样（ODE 60 步加 DDPM 60 步），比逐张优化的 SDS 类方法快、稳定；笔画风格来自真实人类轨迹，抽象程度接近数据集。
- 局限：
  - 作者承认文本到草图的映射仍不完美：部分词表外提示词会缺结构，或画成像提示词本身字母的笔画；部分类别要调大 $$\gamma$$ 才行，结果也不稳定。作者推测原因是文本锚点周围的各向同性高斯假设过于简单。
  - 零样本能力的定量证据主要是 44 个提示词上的 CLIP Score，而 CLIP Score 本身来自同一个 CLIP 空间，存在自评偏差。作者也把泛化范围限定为"局部"零样本。
  - 用户研究对每种方法都取 10 选 1 的最优样本，可以比较各方法的上限，但不反映平均质量。
  - 序列固定为 256 点，复杂、长笔画的草图能否表达还没有专门验证。

## 延伸思考
- 这项工作和 CLIP-Flow、unCLIP 的 prior 属于同一思路：在 CLIP 空间里学一个从文本到目标模态嵌入的映射。本文的区别在于用 GMM 源分布加 OT 直线路径代替"标准正态加条件"。同样的套路可以迁移到其他"只有类别标签"的小模态，如 3D 线稿、图标、手写字体。
- 先验目前是各向同性高斯。若换成按类别学到的协方差或流形感知的先验（作者在未来工作中也提到非高斯结构），也许能缓解对 $$\gamma$$ 的敏感。
- 解码器的条件是"渲染草图的 CLIP 嵌入"。如果换成草图专用的编码器，或者对 CLIP 做草图域微调，有可能减少"画成文字"这类失败。
- 与 SketchAgent 等 LLM 方法结合也值得一试：由 LLM 负责组合式语义与布局，SketchFlow 负责生成像人画的局部笔画。
