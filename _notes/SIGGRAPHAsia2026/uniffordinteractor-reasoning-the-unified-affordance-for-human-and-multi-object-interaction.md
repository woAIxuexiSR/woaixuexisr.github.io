---
title: "UniffordInteractor: Reasoning the Unified Affordance for Human and Multi-Object Interaction"
authors:
  - "Chen Su"
  - "Xingqun Qi"
  - "Xurui Hu"
  - "Bingkun Yang"
  - "Muyi Sun"
  - "Man Zhang"
  - "Zhenan Sun"
category: "Animation & Simulation"
track: "Journal"
source: "arxiv"
institution:
  - "Beijing University of Posts and Telecommunications"
  - "Hong Kong University of Science and Technology"
  - "Chinese Academy of Sciences"
tags:
  - "Human-Object Interaction"
  - "Affordance"
  - "Motion Synthesis"
  - "Multimodal Large Language Model"
  - "Autoregressive Model"
links:
  paper: "https://doi.org/10.1145/3842530"
---

## 一句话总结

先用微调过的 3D 多模态大模型推理出同时覆盖"人-物"和"物-物"接触区域的统一可供性（Unifford），再以它为条件，用按 root→body→hand→objects 分层的自回归 Transformer 生成文本驱动的人与多物体交互动作。

## 研究背景

- 领域现状：人-物交互（HOI）生成已能在文本或物体轨迹条件下合成人与单个物体的交互，不少工作引入接触信息约束来提升物理合理性。少数工作开始处理多物体场景，例如 HIMO 用双分支条件扩散，SyncDiff 用同步约束联合建模多体运动。
- 核心痛点：多物体方法主要在运动学层面建模实体关系（几何距离、轨迹同步），没有利用交互语义所蕴含的显式接触约束。以"拿起水壶往杯子里倒水"为例，既要手握壶柄（人-物），又要壶嘴对准杯子（物-物）。分别预测这两类可供性只能保证局部合理，保证不了多个实体之间的全局对齐。已有 3D 可供性方法（LASO、3D AffordanceLLM）基本只针对孤立物体，SeqAfford 虽涉及多物体，但仍是逐个独立预测。
- 本文 idea：把"人-物"和"物-物"交互统一成一种以物体为中心的表示：源物体上对应各个交互对象的接触区域集合，即 Unifford。采用"先推理、再交互"（Reasoning-then-Interacting）两阶段：先由 3D-MLLM 推理出交互对象及配对的可供性区域，再把它作为几何先验注入分层自回归生成器。

## 方法

整体框架：输入是文本指令和若干物体的点云（每个物体采样 2048 个点）。推理阶段的 Unified Affordance Reasoner（UAR）输出"交互对象身份 + 可供性图"的交错序列。交互阶段的 Hierarchical Interaction Generator（HIG）先把人和物体的运动分层离散成 token，再以文本和可供性为条件，在每帧内按 root→body→hand→objects 的顺序自回归生成。人体用 SMPL-X（52 个关节）表示；物体状态包括 6D 旋转、3D 平移，以及铰接物体额外的 2D 铰接参数。

```mermaid
flowchart LR
  A["文本指令 + 物体点云"] --> B["UAR: 3D-MLLM 推理"]
  B --> C["交错序列: 交互对象 ID + AFF token"]
  C --> D["Object-Aware Fusion + Affordance Decoder"]
  D --> E["统一可供性图 Unifford"]
  E --> F["OCIA: 几何 + 可供性 + 关系编码为前缀条件"]
  F --> G["分层自回归 Transformer: root→body→hand→objects"]
  G --> H["FSQ 解码: 人体运动 + 多物体运动"]
```

关键设计：

1. **统一可供性推理器（UAR）**。Unifford 定义为源物体上、对应某个交互任务中各交互对象的空间交互区域集合。人-物交互中物体永远是源；物-物交互中发起交互的一方是源，例如"苹果放进碗"里苹果是源、碗是目标。实现上以 ShapeLLM（ReCon++ 3D 编码器 + LLaMA 系大模型，7B）为骨干，在词表中加入新 token `<AFF>`，训练模型输出交错序列 $$Y=\langle I_1, \text{AFF}_1, I_2, \text{AFF}_2, \dots \rangle$$，每个 `<AFF>` 解码出对应交互对象 $$I_k$$ 的可供性区域 $$A_k$$。`<AFF>` 的隐状态作为查询，先经 Object-Aware Fusion 与源物体几何做交叉注意力，再对上下文物体特征算注意力加权聚合 $$f_{agg}=\sum_j \mathrm{Softmax}(\mathrm{score}(q, f^j_{ctx}))\,f^j_{ctx}$$，最后由 Affordance Decoder 输出逐点可供性图。这样同一个物体会因交互对象不同而得到不同的接触区域。训练采用两阶段课程：先在大规模单物体可供性数据上微调，学好"语言到空间掩码"的映射，再在多物体交互数据上微调关系推理。损失为序列交叉熵加可供性的 BCE 与 Dice 损失。微调用 LoRA（rank 8、alpha 16），视觉编码器冻结。

2. **InterAfford 数据集**。数据集基于 HIMO 和 ParaHome 的交互序列构建，共 13,719 个交互对。对接触型交互，逐顶点计算人与物体的距离，距离小于 2 cm 记为接触，在交互区间内累加后按有效帧数归一化，得到逐顶点接触频率图。对倒水这类非接触交互，先用 LASO 生成伪可供性，再由人工在点云标注工具中修正。文本侧用 LLM 解析交互描述，抽取可供性标签和源/目标关系，经人工核验后，每条描述再改写出 5 个变体以增加语言多样性。

3. **分层解耦量化**。人体和物体分成两个流分别编码。人体再拆为 Root、Body、Hand 三层，各用独立码本，避免大尺度的全局运动淹没手部细节。物体按实例编码，用 PointNet++ 提取几何关键点，对坐标加高频位置编码后与刚体运动特征融合。离散化采用 FSQ（Finite Scalar Quantization）：对隐向量做有界变换后逐维取整，$$\hat z=\mathrm{round}(f(z)(L-1))$$。逐维标量量化形成指数级大小的隐式码本，可缓解码本坍缩。tokenizer 的损失除重建项外，还加入物体间相对顶点距离对齐、手-物距离矩阵匹配和穿透惩罚 $$\sum_p \max(0, \tau-d_p)^2$$。

4. **分层自回归建模与 OCIA**。每帧组织成固定容量的 token 块 $$[z^{root}_t, z^{body}_t, z^{hand}_t, z^{obj_1}_t, \dots, z^{obj_K}_t]$$，其中 $$K=3$$，空槽用 PAD 填充；每个槽位注入 Entity ID，用来区分身体部位和不同物体实例。Object-Centric Interaction Adapter（OCIA）把每个物体的点云连同可供性一起编码，并用 MLP 融合有序的源-目标嵌入得到关系向量 $$r_{i,j}=\mathrm{MLP}(\mathrm{Concat}(e^{(i)}_{src}, e^{(i,j)}_{tgt}))$$。这些槽位序列由一组可学习查询经交叉注意力聚合成前缀条件 token；训练和推理时都使用 UAR 的预测结果。生成时把帧内联合分布分解为先 root、再 body、再 hand、最后 objects 的因果链，让全身运动先行、驱动后续的手-物细节，用负对数似然训练。自回归主干是约 775M 参数的 LLaMA 式 Transformer，文本编码器为冻结的 T5-XL。训练中用余弦调度的 token 级 scheduled sampling，把预测 token 替换真值 token 的概率从 0 退火到 1，以缓解曝光偏差。超过 3 个物体的长场景被拆成按时间排序的子序列，逐段自回归生成。

## 实验结果

主实验在 HIMO 和 ParaHome 两个数据集上，对比 CHOIS、HIMO-Gen、HOI-Diff、ROG、HOIDiNi 五个方法。单物体方法被改造成支持多物体输入，HIMO-Gen 被改成单一统一网络。下表为 HIMO 上的结果（C% 为有人-物接触的帧比例，Coll% 为发生碰撞的帧比例，Diversity 越接近真实值越好）：

| 方法 | FID↓ | R-Prec Top3↑ | Diversity→ | MM-Dist↓ | C%↑ | Coll%↓ |
|------|------|--------------|------------|----------|-----|--------|
| Real | 0.001 | 0.841 | 12.759 | 3.749 | 0.503 | 0.171 |
| CHOIS | 3.626 | 0.522 | 10.685 | 6.757 | 0.346 | 0.223 |
| HIMO-Gen | 7.642 | 0.511 | 12.036 | 6.681 | 0.284 | 0.184 |
| HOI-Diff | 12.746 | 0.402 | 10.744 | 7.993 | 0.238 | 0.203 |
| ROG | 10.321 | 0.481 | 10.807 | 7.748 | 0.289 | 0.192 |
| HOIDiNi | 1.790 | 0.650 | 12.176 | 4.303 | 0.306 | 0.192 |
| 本文 | 1.199 | 0.789 | 12.604 | 4.015 | 0.348 | 0.181 |

本文在 FID、R-Precision、MM-Dist 上都是最优；C% 与 CHOIS 基本持平，但 Coll% 更低，在接触与穿透之间取得较好的平衡。ParaHome 上本文 FID 最低（0.536 对 HOIDiNi 的 0.612），R-Precision Top3 最高（0.866），C% 略低于 HOIDiNi，Coll% 高于 HOI-Diff。

其余实验：
- 与 HIMO-Gen 针对 2 物体、3 物体分别训练的专用模型相比，本文单一模型仍全面占优；3 物体设定下 FID 从 4.706 降到 2.422。
- 物-物交互质量上，本文 OO-C% 最高（0.238），OO-Coll% 为 0.133。部分基线碰撞更低，但物-物接触率也明显更低。
- 可供性预测在 InterAfford 上与 SeqAfford、3D-AffordanceLLM 对比：UAR 的 AUC（0.8223）和 SIM（0.5170）最好，IoU（0.2036）略低于 3D-AffordanceLLM（0.2078）。
- 在 42 个物体上训练、11 个未见物体上测试时，FID 从 1.316 升到 4.587，接触率只从 0.346 降到 0.314。
- 消融：
  - 去掉分层自回归改为平铺的 next-token 预测，FID 升到 11.860；先生成完整身体序列再生成手、再生成物体的级联方案也更差（FID 3.380）。
  - 去掉 OCIA 后 R-Precision 明显下降；只去掉物-物可供性时接触率反而升高（0.366），但碰撞也增加（0.201），说明模型在盲目追求接触。
  - UAR 只做单阶段微调时 IoU ≤ 0.1134，两阶段课程训练必要。
- 18 人参与的用户研究中，本文在运动质量、交互质量、文本对齐三个维度上都更受偏好，偏好率在 57.8% 到 84.4% 之间。
- 完整推理流程每个样本约 8.27 秒。

## 亮点与局限

- 亮点：
  - 把人-物与物-物接触统一成"源物体上、按交互对象区分的可供性区域"，用一种格式同时约束多实体的全局对齐，思路清晰。
  - 用 3D-MLLM 的 `<AFF>` token 在一次生成中联合给出交互对象和配对区域，而不是逐物体独立分割；同一物体能随交互对象给出不同区域。
  - 帧内 root→body→hand→objects 的分层自回归配合实体 ID，处理可变数量物体的方式简单，消融表明这种帧内分层比跨序列级联更有效。
  - 构建了 13.7k 对的 InterAfford 数据集，覆盖接触与非接触（倒水）两类交互。

- 局限：
  - 论文没有专门讨论局限。从实验看，固定 3 个物体槽，更多物体只能拆成子序列串行生成；未见物体上 FID 从 1.316 升到 4.587，几何泛化有限。
  - 接触与碰撞指标都是帧比例这种较粗的统计。ParaHome 上本文的 Coll% 也不是最低，"更好的物理合理性"主要体现为权衡，而非全面领先。
  - 非接触可供性依赖 LASO 伪标签加人工修正，标注质量与覆盖范围难以评估；可供性 IoU 只有约 0.2，绝对精度不高。
  - 方法纯属运动学生成，没有物理仿真，穿透、漂浮等问题只靠损失和先验缓解。
  - 推理需要 7B 级 3D-MLLM 加 775M 自回归模型，每个样本约 8 秒，难以实时。

## 延伸思考

这项工作是"大模型做语义/空间推理，专用生成器做运动"这一两阶段范式在 HOI 上的又一实例，和用 LLM 做接触规划、再用扩散模型生成动作的路线思路相近。区别在于本文把中间表示落在稠密的逐点可供性图上，而不是关键点或文本计划。值得追问的有几点。第一，UAR 的错误会直接传给生成器，而训练时也使用 UAR 的预测，这种做法在多大程度上缓解了训练与推理的不一致，需要更细的误差分析。第二，Unifford 目前是静态的逐物体区域，对倒水、搅拌这类接触区域随时间变化的长程任务，能否扩展成时变可供性。第三，作者把复杂人-场景交互列为未来方向，若与物理仿真或强化学习跟踪控制器结合，可以把生成的运动学轨迹变成物理上可执行的交互，这对机器人模仿学习也有直接价值。
