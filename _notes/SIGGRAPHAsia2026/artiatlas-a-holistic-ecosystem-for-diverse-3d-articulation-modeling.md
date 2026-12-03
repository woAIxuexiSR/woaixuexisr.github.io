---
title: "ArtiAtlas: A Holistic Ecosystem for Diverse 3D Articulation Modeling"
authors:
  - "Junzhe Lu"
  - "Jing Lin"
  - "Ziang Cao"
  - "Haoqian Wang"
  - "Ziwei Liu"
  - "Jianfeng Zhang"
category: "Geometry & Modeling"
track: "Conference"
source: "author-page"
institution:
  - "Tsinghua University"
  - "ByteDance"
  - "Nanyang Technological University"
tags:
  - "Articulated Object"
  - "URDF"
  - "Dataset"
  - "Benchmark"
  - "Part Segmentation"
  - "Vision-Language Model"
links:
  paper: "https://doi.org/10.1145/3829340.3842377"
  project: "https://moonbow721.github.io/ArtiAtlas/"
  code: "https://github.com/Seed3D/ArtiAtlas"
---
## 一句话总结
本文为 3D 铰接物体建模搭了一整套基础设施：14,556 个、覆盖 173 类的带运动学标注数据集 ArtiAtlas（由半自动标注流水线 ArtiPipe 产出），统一评测协议 ArtiBench（含经人类校准的 VLM 评审），以及一个从整张静态网格直接预测 URDF 的模型 Artisan，把严格逐关节成功率从基线的不足 10% 提到约 30%。

## 研究背景
- 领域现状：静态 3D 几何生成已经很强（Hunyuan3D、TRELLIS 等），但要让资产"能动"，还需要知道它由哪些刚性部件组成、部件之间怎么连（运动学树）、每个关节是什么类型、轴在哪、能转/滑多大范围。这些信息通常写成 URDF（机器人领域通用的描述格式）。
- 核心痛点：
  - 数据窄：主流训练数据 PartNet-Mobility 只有 2,347 个物体、46 类，以家具家电为主；语义部件数据集（PartNet、PartVerse 等）规模大但没有关节标注，人工标关节又贵。
  - 评测偏：常用的 77 物体评测集只有 7 类，其中 55 个是储物柜，分数基本由"长方体柜门"决定；各家指标协议还不统一，难以横向比较。
  - 方法脆：现有从网格/点云推关节的方法（Particulate、URDF-Anything）受点采样预算和固定输出上限约束，遇到部件多、部件小、运动链深的物体就明显退化。
- 本文 idea：数据、评测、模型三件事一起做。用"VLM 推断 + 几何候选 + 人工审核"的流水线低成本扩数据；用统一的输出契约和三维度指标评所有方法，没有 3D 真值时用校准过的 VLM 打分；模型侧用 DETR 式集合预测处理"每个物体部件数不定"的问题。

## 方法
**整体框架**：分三块。ArtiPipe 把带语义部件的网格自动标成 URDF，经人工复核后组成 ArtiAtlas；Artisan 在 ArtiAtlas 上训练，输入一张整体静态网格，输出部件分割 + 运动学树 + 关节参数；ArtiBench 用统一协议评测部件网格、整体网格、图像三类输入的方法。

```mermaid
flowchart LR
  A["原始资产 / PartNeXt / PartVerse-XL"] --> B["人工合并为功能刚性部件"]
  B --> C["ArtiPipe: VLM 推父节点与关节类型"]
  C --> D["几何原型提候选轴 + VLM 选轴"]
  D --> E["图像编辑生成运动帧 + 可微渲染拟合范围"]
  E --> F["两轮人工审核"]
  F --> G["ArtiAtlas 14,556 个 URDF"]
  G --> H["训练 Artisan: 网格 → URDF"]
  H --> I["ArtiBench 评测"]
```

**关键设计**

1. **ArtiPipe：把 URDF 标注拆成三个子预测。** 每个物体表示为 $$O = (L, T, \Phi)$$：刚性部件集合、有根运动学树、关节参数（类型、轴向 $$\boldsymbol{u}$$、轴心 $$\boldsymbol{q}$$、范围 $$[r_{min}, r_{max}]$$），支持 fixed / revolute / prismatic / continuous / screw 五种关节。
   - 结构：渲染部件着色视图，让 VLM（Gemini-3-Flash）按常识判断每个部件的父节点和关节类型（抽屉滑、柜门转）。在 PartNet-Mobility 上父节点准确率 96.9%、关节类型 96.0%。
   - 轴：先用一组预定义的"几何原型"（如门的接触缝、托盘的子网格边沿、旋钮的接触环）从部件自身形状或父子接触区生成候选轴，再让第二个 VLM 挑最合理的。严格标准下轴准确率 80.5%，换成理想选择器可到 86.1%，说明候选覆盖够广，误差主要来自选择。
   - 范围：用图像编辑模型把静止状态的渲染图改成"接近极限位置"的目标帧（用图像编辑而非视频生成，是为了保持相机参数不变），再用轮廓和深度损失做可微渲染，拟合出标量关节状态；失败时退回 VLM 判断。
   - 最后两轮 Blender 人工审核，46.1% 的关节无需修正轴，这部分审核时间约快 2.4 倍。
   数据来源包括十个公开数据集和一家商业合作方的 11,008 个原始资产，以及 PartNeXt（1,827）和 PartVerse-XL（1,721）；原始资产按网格连通性切得过细、语义部件数据集又把"门和门把手"分开，所以都要先人工合并成运动意义上的刚性部件。

2. **Artisan 的集合预测接口：解决部件数量不定。** Particulate 用固定数量的部件 query，但把点到部件的分配在所有 query 上做 softmax，没用到的 query 也会参与竞争。Artisan 改用 DETR 式集合预测：每个 query 独立预测自己的点掩码，并有显式的"无物体"类别，没匹配上的 query 被监督为"不存在"。输入是网格表面采样点（坐标、法向、冻结的 PartField 特征），64 个部件 query。训练时用匈牙利匹配把真值部件分配给 query，匹配代价为 $$C_{jp} = \lambda_{cls} C^{present}_{jp} + \lambda_{bce} C^{bce}_{jp} + \lambda_{dice} C^{dice}_{jp}$$。

3. **掩码感知的双向解码器。** 每层同时更新 query 和点 token：query 做自注意力并读取点特征，点 token 也反过来读取所有 query。query→点的交叉注意力只看上一层预测掩码内（$$\sigma(\hat{s}) \ge 0.5$$）的点，掩码外置 $$-\infty$$，让每个候选部件专注于自己的区域；反方向不加掩码，让边界点和暂时分错的点仍能收到所有候选部件的信息。

4. **几何锚定的轴心监督与轴符号规范化。** 旋转关节的轴心由该部件每个点预测的"轴上一点"取中位数得到；由于逐点目标只是局部的，额外加了一个 query 级的轴心头，用同一中位数直接监督，给部件级的定位梯度。另外，轴向与范围存在符号二义：$$(\boldsymbol{u}, [r_{min}, r_{max}]) \equiv (-\boldsymbol{u}, [-r_{max}, -r_{min}])$$，训练前统一选一个确定符号，避免回归目标出现双峰。推理时保留存在分数过阈值的 query，把点分配回网格面，用最大生成树形图（maximum spanning arborescence）把父子分数转成有根树，拼出 URDF。

**ArtiBench** 包括两个评测集：Category-Rich Suite（200 个留出的 ArtiAtlas 物体，覆盖 136 类，有完整 3D 真值）和 In-the-Wild Suite（50 类真实照片各 2 张，网格由 Seed3D 2.0 从照片生成，无 3D 真值）。指标分三维：物体几何（Chamfer 距离、CLIP/ULIP-2/Uni3D 对齐）、部件分解（逐部件 CD、gIoU、自相交）、关节（j-succ. 要求类型正确、轴误差不超过 0.25 rad、轴心误差不超过局部包围盒对角线的 3%，三者同时满足）。VLM 评审（Gemini-3.1-Pro）对分解、完整度、运动、关节类型、关节轴五项打 1–5 分，和人类评分的样本级 Spearman 相关在每项上都不低于 0.80，方法排行榜层面不低于 0.93。

## 实验结果
主实验：Category-Rich Suite 上的整体网格→URDF 方法对比（部分代表性指标，† 表示加了连通性后处理）。

| 方法 | R-part CD↓ | R-part gIoU↑ | j-succ.↑ | A-part gIoU↑ | VLM j-axis↑ | VLM motion↑ |
|------|-----------|--------------|----------|--------------|-------------|-------------|
| Particulate | 0.270 | 0.226 | 0.0824 | 0.0713 | 2.65 | 1.49 |
| Particulate（ArtiAtlas 训练） | 0.225 | 0.362 | 0.184 | 0.175 | 3.31 | 1.93 |
| URDF-Anything | 0.376 | 0.0444 | 0.0307 | -0.110 | 1.64 | 1.04 |
| Artisan | 0.201 | 0.427 | 0.297 | 0.252 | 3.65 | 2.35 |
| Artisan† | 0.208 | 0.470 | 0.291 | 0.270 | 3.59 | 2.54 |

- 数据和架构各贡献一部分：同样 20 万步、同样 ArtiAtlas 数据重训 Particulate，j-succ. 从 0.082 升到 0.184；剩下到 0.297 的差距来自 Artisan 的架构。
- 理想分解下的上限参考：给定真值部件网格时，ArtiPipe 的 j-succ. 为 0.611，说明即便去掉分割歧义，关节结构与运动参数估计仍然难。
- 图像输入方法（PAct、PhysX-3D、PhysX-Anything、SINGAPO、URDFormer、Articulate-Anything）j-succ. 都不到 0.08。PhysX-3D 图像-形状对齐分数最高、PAct 整体 CD 最低，但关节质量都很弱，说明"形状像"不等于"能正确动"。先用图像生成网格再接 Artisan，j-succ. 为 0.142，好于这些图像方法，但不如直接用真值网格。
- In-the-Wild Suite 上结论一致：在整体网格方法中，Artisan 的完整度（4.09）、关节类型（3.57）、运动（2.08）VLM 分最高，Artisan† 的分解（3.05）和轴分（3.65）最高；ArtiAtlas 训练的 Particulate 各项都有提升但仍落后。
- 消融（10 万步）：Particulate 式基线 0.168 → 本文 query 接口与双向骨干 0.179 → 加掩码感知解码 0.227（单项增益最大）→ 再加轴心损失 0.234 → 再加轴符号规范化 0.266。

## 亮点与局限
- 亮点：
  - 数据规模和多样性明显超过已有铰接数据集：173 类、最多 209 个部件、运动链最深 12 层，且包含锁、机械臂、手办、键盘、模型武器等长尾类别。
  - 标注流水线把"常识推结构、几何定轴、生成+拟合定范围"分开处理，每一步都给了量化准确率，人工只做审核。
  - 评测协议统一了三种输入设定，j-succ. 的轴心阈值按部件尺度归一化；VLM 评审做了人类校准，让无 3D 真值的真实照片也能评。
  - 作者对结果的表述克制：明确承认包括自己方法在内都离可靠的细粒度关节预测很远。
- 局限（多为作者自述）：
  - 数据可能有残留标注噪声，VLM 和图像生成参与的环节可能引入偏差；计划公开的只是其中 10,005 个物体的子集。
  - 两个评测集都重类别广度，每类样本很少（Category-Rich 平均每类 1.47 个），无法给出可靠的分类别估计。
  - 指标评的是单个关节和抽样状态下的自相交，不评多关节联动的功能；VLM 看的是诊断渲染图而非物理仿真，预测的 URDF 也不保证能在仿真器里正确执行。
  - Artisan 只覆盖整体网格→URDF 设定；64 个 query 的上限使约 1.5% 部件过多的训练样本被排除。
  - In-the-Wild 的网格来自作者所在机构的商业模型 Seed3D 2.0，其他方法若换用别的图像转 3D 模型，结论是否一致没有验证。

## 延伸思考
- 0.297 的 j-succ. 与 ArtiPipe 在真值部件下的 0.611 之间差距很大，说明部件分割仍是主要瓶颈。把 Artisan 与更强的 3D 部件分割模型结合，或让分割与关节估计迭代互相修正，是自然的下一步。
- ArtiPipe 用图像编辑加可微渲染来估运动范围，本质上是从 2D 生成模型里"蒸馏"物理常识。这个思路可以推广到质量、摩擦等物理属性的标注。
- 评测目前停在几何和单关节层面。接入物理仿真器做可执行性检验（如抽屉拉出时是否穿模、多关节连杆能否联动）会让 benchmark 更贴近机器人和交互应用的需求。
- 图像→网格→Artisan 的两段式流程已经优于端到端图像方法，这说明在静态 3D 生成已经很强的前提下，"先生成形状、再推关节"可能比让单个模型同时做两件事更划算。
