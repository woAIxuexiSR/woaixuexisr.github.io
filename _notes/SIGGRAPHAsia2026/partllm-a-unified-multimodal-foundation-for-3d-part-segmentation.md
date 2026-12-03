---
title: "PartLLM: A Unified Multimodal Foundation for 3D Part Segmentation"
authors:
  - "Zhe Zhu"
  - "Yiheng Zhang"
  - "Peng Li"
  - "Zixing Zhao"
  - "Honghua Chen"
  - "Yaqing Zhang"
  - "Le Wan"
  - "Zhiyang Dou"
  - "Cheng Lin"
  - "Yuan Liu"
  - "Mingqiang Wei"
  - "Wenping Wang"
category: "Geometry & Modeling"
track: "Journal"
source: "arxiv"
institution:
  - "Taiyuan University of Technology"
  - "Tencent"
  - "HKUST"
  - "Lingnan University"
  - "MIT"
  - "Macau University of Science and Technology"
  - "Texas A&M University"
tags:
  - "3D Part Segmentation"
  - "Multimodal Large Language Model"
  - "Open-Vocabulary Segmentation"
  - "Shape Decomposition"
  - "Point Cloud"
links:
  paper: "https://doi.org/10.1145/3842577"
  project: "https://czvvd.github.io/PartLLMPage/"
  code: "https://github.com/czvvd/PartLLM"
---

## 一句话总结

把 3D 部件分割重新表述为"按用户意图条件化的自回归语义分解"：用一个 3D 感知的多模态大模型逐个生成带名称和包围盒的部件假设，再由分解感知的解码器把所有点用一次 softmax 联合分配给这些假设或背景，从而在单个模型里同时支持文本引导分割、点击交互分割和可控粒度的带语义整体分解。

## 研究背景

- 领域现状：开放世界 3D 部件分割大致分两条线。一条是类别无关的分解，如 PartField（特征场聚类）、PartSAM、P3-SAM、S2AM3D（SAM 式可提示分割）以及把生成模型改造成"给形状上色"的 SegviGen，能把整个形状切开，但切出来的区域没有语义名字。另一条是文本落地，如 FIND3D、PatchAlign3D、CoSMo3D，能按给定部件名定位，但前提是用户已经知道要分哪些部件，模型不会自己决定整个物体该怎么拆。
- 核心痛点：各方法只覆盖部分任务，不同任务和数据集的标注互不相通，无法互相受益。部件分割本身又有内在歧义：部件数量随物体变化，同一物体在不同语义视角、不同粒度下有多种合理拆法。确定性的聚类或分类模型容易给出"平均化"的模糊结果。另外，SAM 式解码器对每个查询独立预测二值 mask，部件之间缺乏交互，常出现重叠和边界不一致。
- 本文 idea：把各种部件分割任务统一成"给定形状和意图，生成一个部件分解"的条件生成问题。借用 LLM 的语言接口自回归地输出部件序列，每个部件同时带开放词汇名称和粗略 3D 位置，并以前面已生成的部件为上下文；再把所有部件假设与一个"补集"查询放在一起做互斥的逐点分类，得到全局一致的 mask。

## 方法

整体框架是"先生成、后落地"两段式：输入点云和用户提示（如"请分割所有部件"），3D 感知 MLLM 自回归输出一串部件假设 $$Y=(y_1,\dots,y_S)$$，每个 $$y_s=(l_s,b_s)$$ 含语义标签和轴对齐包围盒，以特殊的 `PART` token 结尾，整段回复以 `BG` token 收尾；这些特殊 token 的隐状态作为动态查询送入分解感知解码器，对每个点做 $$(S+1)$$ 类的 softmax 分配，得到互斥的部件 mask。

```mermaid
flowchart LR
  A["点云 P"] --> B["PointTransformerV3 编码器: 全分辨率逐点特征"]
  B --> C["FPS 下采样到 4096 点 + 线性投影为 3D token"]
  U["用户意图: 整体 / 文本 / 点击"] --> D
  C --> D["Qwen3-VL-4B 自回归生成: label + bbox + PART ... BG"]
  D --> E["取 PART 与 BG token 隐状态作为查询集 H"]
  B --> F["双向 Transformer 联合更新查询与点特征"]
  E --> F
  F --> G["超网络生成每个查询的分类器, 逐点 softmax 分配"]
  G --> H["互斥且带名称的部件 mask"]
```

关键设计：

1. **语言形式的部件假设**。点云编码器（PointTransformerV3，用 Utonia 预训练权重初始化，输入 81,920 点）提取全分辨率逐点特征；最远点采样选出 4,096 个中心点，其特征经线性层投影后插入 MLLM 的 `<point_cloud>` 位置作为 3D 视觉 token。模型按 `label=Backrest, bbox=[...]` 加一个 `PART` token 的格式逐个输出部件。`PART` token 被设计成"一次部件决策的终止符"而非普通分隔符：经过注意力，它的隐状态汇总了该部件的名称、位置、用户意图、输入形状以及之前已生成的部件，于是成为一个依赖上下文的部件表示。`BG` token 不对应任何部件，它的隐状态表示"已生成部件的补集"。训练时部件按包围盒中心坐标沿 $$x,y,z$$ 升序排列。这样每个形状、每次提示都得到一个动态的开放词汇标签集。

2. **分解感知解码器**。把查询集记为 $$H=[h_1,\dots,h_S,h_{bg}]$$，与全分辨率点特征 $$X$$ 一起送入两层的双向 Transformer（SAM 中的 two-way transformer），得到更新后的查询 $$\tilde{h}_s$$ 和逐点特征 $$\phi_i$$。一个 MLP 超网络为每个查询生成分类器 $$w_s=\rho_\theta(\tilde{h}_s)$$，点与查询的兼容度为 $$z_{i,s}=w_s^\top\phi_i$$，再对 $$S+1$$ 个查询做 softmax，得到每个点归属的类别分布。与 SAM 式"每个查询独立 sigmoid 出一个二值 mask"相比，这里所有部件和背景在同一个分布里竞争同一批点，结果天然互斥。作者的论点是：要分什么的歧义已经由 MLLM 在生成阶段解决，解码器只需把这个已知标签集落地成稠密 mask，因此可以用多类分配代替独立二值预测。

3. **训练目标与统一任务接口**。语言部分用标准的下一 token 交叉熵 $$\mathcal{L}_{lm}$$，mask 部分在动态标签空间上做逐点交叉熵 $$\mathcal{L}_{mask}$$（目标顺序与回复顺序一致，目标部件外的点归到第 $$S+1$$ 类），总损失 $$\mathcal{L}=\mathcal{L}_{lm}+\lambda_{mask}\mathcal{L}_{mask}$$，其中 $$\lambda_{mask}=1$$。任务差异全部放进提示：整体分割有 general / coarse / fine / "约 n 个部件"四种模板控制粒度，`BG` token 吸收未覆盖区域；文本引导只生成被点名的部件，`BG` token 吸收其余部件；交互分割首轮给一个 3D 点坐标，后续轮次把上一轮 mask 编码成点云颜色并给出 include/exclude 修正点。无论哪种任务，解码逻辑完全相同。

4. **异构数据的统一训练**。由于任务只由提示和回复格式区分，不同来源的标注都能转成同一种监督。带语义标签的数据来自 PartNeXt、3DCoMPaT200、PartVerse，以及用 MLLM 为 75K 个授权 3D 资产标注的部件名；没有语义名的几何分解数据来自 HY3D-Bench 的训练子集，回复格式不变，只是标签统一写成 part。同一个形状通过变换粒度提示、抽取部件子集、采样点击点（以及扰动 mask 构造修正轮）派生出多种任务样本，最终从 323K 个形状得到 110 万训练样本。粒度按部件数划分：不超过 6 个为 coarse，7~12 个为 medium，13 个及以上为 fine（层级数据集另按层级深浅取最粗/最细层）。整个模型在 48 张 H20 上端到端训练 5 个 epoch，并对每个样本做随机 3D 旋转增强。

## 实验结果

主实验选类别无关的整体分割：每个方法在多个候选粒度下输出分解，每个真值部件取与之 IoU 最高的预测，报告平均值（mask-only mIoU）。PartLLM 只用 general、coarse、fine 三种提示，不提供真值部件数；PartField 取 1~20 个聚类；PartSAM 和 P3-SAM 调后处理参数得到三组粒度；SegviGen 用三个随机种子采样。

| 方法 | PartNeXt | 3DCoMPaT200 Coarse | 3DCoMPaT200 Fine | HY3D-Bench | PartObjaverse-Tiny |
|------|----------|--------------------|------------------|------------|--------------------|
| PartField | 42.7 | 45.8 | 35.0 | 33.6 | 51.5 |
| SAMPart3D | 40.8 | 51.6 | 41.1 | 36.9 | 53.5 |
| PartSAM | 37.2 | 42.6 | 42.2 | 40.5 | 69.5 |
| P3-SAM | 40.3 | 41.4 | 40.3 | 38.7 | 59.9 |
| SegviGen | 34.2 | 43.8 | 37.2 | 35.4 | 50.6 |
| 本文 | 56.7 | 86.1 | 74.2 | 68.3 | 78.8 |

在 3DCoMPaT200 上领先最强基线 34.5（coarse）和 32.0（fine）个点。需要注意，3DCoMPaT200 和 PartNeXt 的训练集也在 PartLLM 的训练数据里（评测形状严格留出），基线大多没有在这些数据上训练，这部分差距有一定的分布内优势成分。

其余实验：

- **带语义的整体分割**：基线为 PartSAM/P3-SAM 的 mask 加上用 MLLM 给高亮区域命名。指标是语义感知 mIoU（SA-mIoU），只有名称被 LLM 判定匹配时 IoU 才计分。PartLLM 在 PartNeXt、3DCoMPaT200 coarse/fine 上的 SA-mIoU 分别为 43.2 / 71.9 / 63.1，基线最高只有 18.3 / 25.1 / 20.8。从 mask mIoU 换到 SA-mIoU，两阶段基线掉 17.5~23.6 个点，PartLLM 只掉 11.1~14.2 个点。
- **文本引导分割**：一次输入全部真值部件名。PartLLM 在 PartNet-E、PartNeXt、3DCoMPaT200 coarse/fine 上分别为 50.1 / 78.7 / 86.1 / 80.0，对 CoSMo3D 在 PartNeXt 上高 40.8，在 3DCoMPaT200 fine 上高 53.9。只查询单个部件名时性能基本不变。
- **交互分割**：在所有数据集、所有点击轮次上最好，首次点击最多领先 10.1，7 次点击后最多领先 18.5（在支持多轮的方法中比较）。
- **真实扫描泛化**：FAUST 上类别无关整体分割 72.2（PartSAM 55.3）；文本引导在 FAUST / AKBSeg 上为 87.6 / 54.8，高于 SATR、PatchAlign3D 等。
- **消融**：把解码器换成 SAM 式独立二值预测，对文本和交互任务影响不大，但整体分割 mask mIoU（3DCoMPaT200 fine 从 74.2 降到 62.9）和 SA-mIoU 明显下降；去掉粗略 3D 位置损失最大，去掉语义标签则文本引导下降最多。数据组成上，从只用整体分割数据开始逐步加入文本、交互、几何数据，整体分割 mIoU 从 56.2 升到 74.2，说明不同任务的数据能相互促进。
- **稳健性与效率**：随机旋转下性能几乎不变；10 个随机种子下 PartObjaverse-Tiny 为 78.5±2.2；改写提示措辞得到 76.2（默认 78.8）。单张 H20 上推理时间随部件数增长，5 / 10 / 20 / 30 个部件分别约 4.8 / 7.1 / 11.7 / 16.3 秒，基线约 10~12 秒。

## 亮点与局限

- 亮点：
  - 用"条件生成"而非"判别分类"来看待部件分割，直接承认了部件数量和粒度的歧义，并用同一个提示-回复接口覆盖三类任务和多种粒度；
  - 名称在生成阶段与 mask 一起产生，部件天然带开放词汇语义，避免了"先切再命名"两阶段方法的语义错配；
  - 把 mask 预测从独立二值判断改成对动态标签集的 softmax 联合分配，换来互斥 mask 和更清晰的相邻部件边界，消融也显示这一点主要在整体分割中起作用；
  - 无语义标签的几何分解数据也能以 part 标签并入训练，并对所有任务都有增益，给出了一条"靠多种数据扩展"的路线。

- 局限：
  - 物体类别仅从几何难以判断时，模型可能按错误的类别先验生成一套自洽但错误的分解，例如把路由器当成床、幻觉出床相关部件；在提示里补上物体类别可以纠正；
  - 推理时间随部件数线性增长，30 个部件约 16 秒，对极细粒度的分解成本会继续上升；
  - SA-mIoU 用 GPT-5.5 判断名称是否等价，这个评测本身带有 LLM 判断的不确定性；
  - 生成依赖随机采样，虽然多种子方差不大，但同一输入每次的分解并不完全确定。

## 延伸思考

PartLLM 的做法与 2D 中 LISA 一类"用特殊 token 的隐状态当 mask 句柄"的推理分割一脉相承，区别在于这里每个 token 是一次整体分解中的一个部件，并且所有 token 一起在解码器中竞争点，这一点更接近 Mask2Former 式的集合预测。值得追问的是包围盒在其中的作用：消融中去掉粗略位置的损失最大，说明 LLM 生成的"粗定位"承担了大量空间消歧工作，那么换成更细的空间提示（如若干关键点或体素占据）会不会进一步提升细小部件的分割？作者提出的未来方向是加入渲染图或多视图特征来增强类别证据，以及在出 mask 之前用 chain-of-thought 稳定高层语义决策。对下游而言，这类带名字的部件分解可以直接作为部件级编辑、绑定或可动部件建模的输入，与近期按部件生成 3D 资产的工作结合也很自然。
