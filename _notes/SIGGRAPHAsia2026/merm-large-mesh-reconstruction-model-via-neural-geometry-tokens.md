---
title: "MeRM: Large Mesh Reconstruction Model via Neural Geometry Tokens"
authors:
  - "Kai Ye"
  - "Haoru Wang"
  - "Zhongyu Shi"
  - "Ding Liang"
  - "Yan-Pei Cao"
  - "Wenzheng Chen"
  - "Baoquan Chen"
category: "Reconstruction"
track: "Journal"
source: "arxiv"
institution:
  - "Peking University"
  - "VAST AI"
tags:
  - "Surface Reconstruction"
  - "Feed-Forward Reconstruction"
  - "Large Reconstruction Model"
  - "Sparse-View Reconstruction"
  - "Transformer"
  - "Mesh"
links:
  paper: "https://doi.org/10.1145/3842581"
  project: "https://illusive-chase.github.io/MeRM-Homepage"
---

## 一句话总结
MeRM 先用多视角 Transformer 在稠密的逐像素深度/法线/掩码上做几何预训练，把它的中间 token（Neural Geometry Token，NGT）作为"预聚合"的几何条件，再用 NGTFormer 读出到 3D 隐空间并交给冻结的 3D 生成模型解码器出网格，从 4~8 张 RGB 图前馈重建出高保真网格。

## 研究背景
- 领域现状：前馈式重建（DUSt3R、VGGT、LVSM 一类）直接回归逐像素的点图、深度或 3D Gaussian，在稀疏视角下已经能达到很高的几何精度。把这一范式迁移到网格重建的工作（MeshLRM、PRM、DiMeR、MeshFormer 等）虽然用了大数据和大模型，结果要么是缺细节的"糊团"表面，要么得额外输入法线图。
- 核心痛点：作者把原因归结为"结构瓶颈"。现有前馈网格回归器都是 PerceiverIO 式的交叉查询结构：一组可学习的 3D query 去 cross-attend 2D 视觉 token，监督只加在 3D query 上，真正携带信息的 2D token 只能通过 cross-attention 间接拿到梯度。query 一旦对不准几何对应的 token，网络很难纠正，注意力就退化成弥散、无信息的模式。相比之下，逐像素回归里每个视觉 token 既是 query 又是信息源，梯度稠密且直接。
- 本文 idea：网格输出终究需要 3D query，但跨视角聚合这件事不必由 3D 损失来承担。先用稠密的 2D 对齐几何监督训练一个多视角 Transformer，让它的中间 token 已经编码好跨视角一致的几何信息；下游 3D query 只需"读出"这些 token，而不必从原始 RGB 里自己摸索对应关系。

## 方法
**整体框架**：两阶段前馈。第一阶段几何预训练：多视角 Transformer 从带位姿的 RGB 预测每个视角的深度、法线和掩码，训练完冻结，导出中间层 token 作为 NGT。第二阶段 NGTFormer：把 NGT 和可训练的输入重编码拼成上下文流，与 3D query 流交替做自注意力和交叉注意力，输出 3D 隐变量 $$\boldsymbol{z}_k$$，再由冻结的预训练 3D 自编码器解码器（TRELLIS2 稀疏体素或 3DShape2VecSet）解码成网格。

```mermaid
flowchart LR
  A["多视角 RGB + Plücker 射线"] --> B["几何预训练 Transformer<br/>24 层，冻结"]
  B --> C["深度/法线/掩码预测<br/>仅预训练用"]
  B --> D["中间层 token = NGT"]
  A --> E["可训练重编码 Linear"]
  D --> F["拼接 + LayerNorm<br/>按掩码剪枝背景 patch"]
  E --> F
  F --> G["NGTFormer 12 层<br/>交替 self / cross attention"]
  Q["3D query<br/>体素位置编码 / VecSet query"] --> G
  G --> H["3D 隐变量 z_k"]
  H --> I["冻结解码器<br/>TRELLIS2 SpVox 或 VecSet"]
  I --> J["三角网格"]
```

**关键设计**：

1. **几何预训练与 NGT 提取**。每个像素的 RGB 与 6 维 Plücker 射线 $$\boldsymbol{P}_{ij} = (\boldsymbol{o}_i \times \boldsymbol{d}_{ij}, \boldsymbol{d}_{ij})$$ 拼成 9 通道，按 patch 线性编码成 token，经过类似 VGGT 的帧内/帧间交替注意力，最后反 token 化回每像素 5 通道（深度、法线、掩码）。损失是深度 L2、法线 L1 加感知损失、掩码 L1。NGT 不取最后一层，而是取最后一个帧间注意力层的输出。逐层探针实验也说明了原因：编码器中段（第 14 层附近）最能直接解码出 3D 位置，最深几层会偏向预训练任务本身。作者强调要用高维 token，而不是把预测的深度/法线图直接喂给下游：显式图把信息压缩回 5 维，会丢掉下游可以利用的几何信息。

2. **NGTFormer：交替式 self-cross 注意力读出**。上下文流 $$\boldsymbol{c}_{ij}$$ 由冻结的 NGT 和一个可训练的原始输入重编码拼接而成，后者补充冻结 token 无法适配的相机信息。每层先对上下文流和 query 流分别做自注意力，再让 query 对更新后的上下文做交叉注意力。上下文在每一层都会被重新聚合，所以预训练留下的静态布局不会死板地决定 2D 到 3D 的对应关系。

3. **基于掩码的视觉 token 剪枝**。预训练顺带得到了前景掩码，patch 内只要有像素的掩码概率超过 $$\tau = 0.05$$ 就保留，其余背景 patch 丢掉。cross-attention 的计算量因此按保留下来的 token 数 $$N^*$$ 计，而不是 $$V \cdot N_p$$。消融显示这主要是效率收益：训练吞吐接近翻倍，质量基本不变。

4. **复用冻结的 3D 生成解码器，在隐空间监督**。网格是非结构化的，作者没有自己设计解码器，而是直接借用在百万级 3D 资产上训练好的自编码器：稀疏体素后端用 TRELLIS2（每个活跃体素存 7 维对偶网格参数，用 Dual Contouring 提取），VecSet 后端用 3DShape2VecSet（隐式 token 集，查询 SDF 后用 Marching Cubes 提取）。真值网格过一遍编码器得到伪真值隐变量，训练就变成隐空间回归：SpVox 隐变量有序，直接用 MSE；VecSet 隐变量无序，用 Sinkhorn 最优传输损失做匹配监督。这样 NGTFormer 与具体解码器解耦。训练数据是按 TRELLIS2 流程筛出的 16 万个 Objaverse 网格，训练时 $$V = 8$$，8 张 RTX Pro6000 上两阶段分别约 2 天和 5 天。

## 实验结果
主实验在 GSO 上进行（Objaverse 训练、GSO 测试，4 视角输入）。MeshLRM 没有开源，所以在它项目页给出的 6 物体子集上与各类基线对比，下表摘自这一子集（CD 乘了 1e-3）：

| 方法 | 类别 | 视角数 | Depth AbsRel (%)↓ | Normal MAE (°)↓ | F1↑ | CD↓ |
|------|------|--------|------|------|------|------|
| Ours (SpVox) | 前馈 | 4 | 0.338 | 6.763 | 0.99858 | 0.160 |
| Ours (VecSet) | 前馈 | 4 | 0.292 | 6.019 | 0.99995 | 0.066 |
| MeshLRM | 前馈 | 4 | 0.289 | 7.241 | 0.99387 | 0.233 |
| PRM | 前馈 | 6 | 2.769 | 24.514 | 0.93485 | 2.867 |
| GOF | 优化 | 24 | 0.624 | 15.180 | 0.99421 | 1.072 |
| TRELLIS | 生成 | 4 | 2.166 | 19.101 | 0.95949 | 1.971 |
| Hunyuan3D 3.1 | 生成 | 4 | 3.528 | 25.660 | 0.88221 | 4.382 |

MeshLRM 的深度 AbsRel 与本文相当，但法线误差和 CD 明显更差。在完整的 GSO 基准（1030 个物体）上，VecSet 版 CD 为 0.110，PRM 为 10.081，MeshFormer 为 2.559。速度方面，SpVox 版约 3.4 个物体/秒，VecSet 版约 0.15 个物体/秒。

其他实验：
- **稀疏与稠密视角**：2DGS/GOF 在 8 视角下直接崩溃（CD 超过 100）。到 128 视角时，GOF 的 CD 为 0.309，仍不如 MeRM 用 8 视角得到的 0.069，而 MeRM 快约三个数量级。测试时把输入加到 24 视角，不重新训练，CD 进一步降到 0.048。
- **与"保真型"生成方法对比**：ReconViaGen、Pixal3D 的 CD（0.295、0.178）比后处理重网格化的 Unique3D（1.527）好一个数量级，但仍不及 MeRM VecSet 的 0.066。在逐面"幻觉掩码"诊断中（面在某视角可见、但与所有视角的深度和法线都不一致），仙人掌物体上 MeRM 被标记 7.3%，两种保真型生成方法分别是 75.3% 和 77.5%。
- **真实数据 Stanford-ORB**：只用合成数据训练，8 视角下 CD 为 1.50，PRM 为 24.55，2DGS/GOF 在 24 视角下分别是 55.59 和 70.61。但 64 视角的 2DGS/GOF（0.90/0.57）在 CD 上优于 MeRM。
- **瓶颈诊断与消融**：主干和数据相同，只换监督路径。交叉查询基线（从零训练或冻结 DINOv2）的深度 AbsRel 约 1.26~1.35%，2D 对齐模型为 0.306%，完整管线为 0.369%，而且网格 CD 从 0.235 降到 0.129。去掉预训练后所有指标崩溃；把 NGT 换成显式深度/法线图，各指标恶化 1.5~1.9 倍；去掉剪枝质量几乎不变，但训练吞吐从 4.71 降到 2.42 iter/s。注意力可视化显示，2D 对齐监督下模型能隐式学到跨视角对应，交叉查询设置下注意力则分散在外观相似但几何无关的区域。

## 亮点与局限
- 亮点：
  - 问题诊断清楚：把前馈网格重建效果差归因于交叉查询结构中梯度到达视觉 token 的路径不对称，并用"同主干同数据、只换监督路径"的对照实验和注意力分析支撑这一论断。冻结 DINOv2 也救不回来，说明问题出在损失能否到达编码器，而不在编码器的表征能力。
  - 设计务实：几何先验交给 2D 预训练，网格解码借用现成的 3D 生成自编码器，中间只学一个读出模块，并且同时适配稀疏体素和 VecSet 两种后端。
  - 评测比较全面：覆盖前馈、优化、生成、保真型生成四类基线，还用轮廓叠加、幻觉掩码、镜面渲染这类诊断，把重建和生成的保真度差距直观地展示出来。
- 局限：
  - 作者承认的问题：细薄结构、严重自遮挡、透明或反光表面仍然困难；测试相机分布远离训练分布时质量会下降。
  - 需要已标定的相机位姿和较干净的前景，这是"重建"设定，没有涉及无位姿输入。
  - 和 MeshLRM、MeshFormer 的对比受限于对方未开源，只能用 6 物体子集或项目页结果，样本量很小。
  - 输出网格的质量上限受冻结的 TRELLIS2 / VecSet 解码器限制；VecSet 版质量最好，但速度比 SpVox 版慢一个数量级以上。
  - 真实数据上，MeRM 的 CD 仍不及 64 视角的优化方法，"超越稠密视角优化"的结论主要在合成的 GSO 上成立。

## 延伸思考
- NGT 的思路可以概括为"先用容易学的稠密 2D 目标把跨视角对应学出来，再把中间表征交给难学的 3D 目标"。这与用 VGGT/DUSt3R 特征做下游 3D 任务的趋势一致。一个值得追问的问题是：直接用现成的 VGGT 中间层作 NGT，效果是否接近自己预训练的几何模型？
- 借用 3D 生成模型的自编码器作为"网格解码器"，让重建和生成共享隐空间。因此可以考虑在同一隐空间里把 MeRM 的确定性回归结果作为观测区域的硬约束，只对不可见区域用生成模型补全。
- 逐层探针显示编码器负责"在单视角内定位表面"、聚合器负责"把多视角证据融成一个 3D 结构"。这种分工能否指导更省算力的结构设计，例如更浅的编码器配更强的聚合器，值得进一步验证。
- 方法目前面向单个物体。扩展到场景级或无位姿输入时，掩码剪枝和固定的体素范围都需要重新设计。
