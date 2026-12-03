---
title: "TempFit: Panoptic Symbol Spotting via Template Fitting"
authors:
  - "Honghao Xu"
  - "Hao Wang"
  - "Xiang Liu"
  - "Juzhan Xu"
  - "Manfred Lau"
  - "Kai Xu"
  - "Ruizhen Hu"
category: "Geometry & Modeling"
track: "Journal"
source: "arxiv"
institution:
  - "Shenzhen University"
  - "SpeedBot Robotics"
  - "Lakehead University"
  - "Chinese Academy of Sciences"
tags:
  - "Panoptic Symbol Spotting"
  - "CAD Drawing"
  - "Template Fitting"
  - "Autoregressive Model"
  - "Transformer"
links:
  paper: "https://doi.org/10.1145/3842584"
  project: "https://tempfit-project.github.io/"
---

## 一句话总结
把 CAD 图纸上的全景符号识别（Panoptic Symbol Spotting）重新表述为"从模板库检索模板 + 预测 2D 位姿"的模板拟合问题，用一个以模板库为显式几何记忆的自回归 Transformer 端到端完成检索与对齐，每个预测实例天然结构完整。

## 研究背景
- 领域现状：全景符号识别要求在 2D CAD 图纸中同时检测并分割可数的前景实例（家具、门窗、设备）和不可数的背景区域（墙等），是 BIM 与数字孪生重建的基础。现有方法分两派：逐图元分类后启发式聚类的 primitive-wise 方法（PanCADNet、GAT-CADNet、CADTransformer），以及 DETR 式查询输出实例掩码的 instance-wise 方法（SymPoint、SymPointV2、CADSpotting、VecFormer）。
- 核心痛点：两派都把任务当作逐图元分类或掩码预测，没有约束"同一实例的图元在空间上连成一组"，于是会把相距很远的图元并进一个实例，或把一个完整符号拆成多个预测。相邻领域里的模板拟合方法也不能直接用：3D 形状抽象（如 PrimitiveAnything）把少量模板几何隐式记在网络权重里，无法扩展到大而复杂的模板库；场景 CAD 重组（Scan2CAD、Mask2CAD 等）走"先检测再拟合"的分阶段流程，检测框一错，后续检索和位姿拟合无法挽回。
- 本文 idea：仿照设计师"检索模板再变换摆放"的作图方式，每个前景实例都表示为某个库模板在 2D 平移、旋转、各向异性缩放下的实例化。模板库被编码成 token 作为前缀输入，模型在自回归生成每个实例时直接注意到模板几何，把检索和位姿预测合并为一个端到端过程。

## 方法
**整体框架**：输入图纸和模板库里的所有图元都离散成线段，经共享的 PointTransformerV3 骨干编码，分别得到图元级的图纸 token 和每个模板一个的模板 token。序列按 [模板 token, 背景 token, 实例 token] 组织：背景 token 并行预测各背景类别的掩码，实例 token 逐属性自回归地"检索模板 → 预测平移/旋转/缩放"，直到输出停止符。最后把背景掩码和拟合好的模板反投影回原始图元，得到每个图元的类别和实例号。

```mermaid
flowchart LR
  A["CAD 图纸图元"] --> C["线段离散 + PointTransformerV3"]
  B["模板库"] --> C
  C --> D["图纸 token"]
  C --> E["模板 token（显式几何记忆）"]
  E --> F["前缀注意力 Transformer"]
  D --> F
  F --> G["背景 token 并行输出类别掩码"]
  F --> H["实例自回归：检索模板 → 平移/旋转/缩放"]
  G --> I["反投影到图元"]
  H --> I
  I --> J["全景识别结果"]
```

**关键设计**：

1. **模板库作为显式几何记忆 + 前缀注意力**。每个模板的线段 token 均值池化成一个 token，作为前缀拼到序列前面，思路借鉴语言模型里的 prefix-tuning，只是把可学习的虚拟 prompt 换成了编码后的模板。注意力掩码在前缀 [模板, 背景] 内部双向，在实例序列上因果，实例 token 可以看到全部前缀。这样模型无需把模板几何记在权重里，模板库也可以扩展或替换。

2. **检索用度量匹配，检索结果注入位姿预测**。类别预测不使用固定分类头，而是把归一化的输出嵌入与所有归一化模板 token 做余弦相似度再 Softmax，即 $$P(c_i \mid \boldsymbol{f}_{cls}, \boldsymbol{T}_{tpl}) = \mathrm{Softmax}(\boldsymbol{f}_{cls} \cdot \boldsymbol{T}_{tpl}^\top)$$ 。选中的模板 token 被直接作为下一个属性的输入，让后续的平移 $$\boldsymbol{t}_i$$ 、旋转 $$\theta_i$$ 、缩放 $$\boldsymbol{s}_i$$ 的预测以该模板的几何为条件。每个位姿属性离散成 128 个等宽 bin，按分类分布预测，再辅以对期望值的 Huber 回归和变换后模板与真值实例之间的 Chamfer 重建损失。模板分类使用层级感知的交叉熵，同大类内部混淆的惩罚小于跨类错误。

3. **类别专属背景 token，先于前景并行预测**。每个背景类别绑定一个固定的可学习 token，经交叉注意力读取图纸 token 后输出存在概率和逐图元掩码。与 DETR 式靠二分匹配动态分配的查询不同，这些 token 的语义在不同图纸间保持不变。背景先预测出来，墙和空地的布局就成为后续放置门和家具时的上下文。

4. **鲁棒的图元-实例反投影**。先把高置信度的背景掩码图元分配给背景类别，其余图元在每个预测实例的膨胀有向包围盒内找候选。分配代价为 $$E = \lambda_{ang}E_{ang} + \lambda_{dist}E_{dist} + \lambda_{sub}E_{sub}$$ ，三项分别惩罚方向不一致、垂直距离和投影越界。越界项用来防止把一条长墙线分给一个短窗户。实例重叠处按最小代价归属。

## 实验结果
作者在 FloorPlanCAD 和自建的 IndustryCAD 上评测。IndustryCAD 来自 71 个真实工厂，含 23 类设备、34,091 个实例，模板库是 76 个从 3D 资产投影得到的原型。与 FloorPlanCAD 相比，它的单实例平均图元数为 2,233（FloorPlanCAD 为 20.3），包围盒重叠的实例对占 7.85%（FloorPlanCAD 为 0.46%），尺度跨度也更大。FloorPlanCAD 没有现成模板库，作者用形状上下文描述子对训练实例做贪心覆盖聚类，得到 462 个原型。

作者指出以往工作用的 GT 中心贪心匹配允许多个冗余预测重复匹配同一个真值，会高估 PQ，所以同时报告 Hungarian 一对一匹配下的 PQ。下面的主实验表取 Hungarian 协议下的全景质量 PQ：

| 方法 | 范式 | FloorPlanCAD PQ | IndustryCAD PQ |
|------|------|------|------|
| SymPoint | 符号识别 | 61.7 | 20.3 |
| SymPointV2 | 符号识别 | 77.0 | 28.5 |
| VecFormer | 符号识别 | 48.9 | 44.4 |
| PrimitiveAnything（复现） | 形状抽象 | 71.4 | 53.0 |
| DEIM+ICP（复现） | 先检测再拟合 | 74.4 | 56.6 |
| 本文 | 端到端模板拟合 | **80.1** | **67.0** |

其余结论：
- 在 FloorPlanCAD 的贪心协议下，本文 PQ 为 86.2，低于 VecFormer 的 91.1 和 SymPointV2 的 90.1。VecFormer 换到 Hungarian 协议后从 91.1 掉到 48.9，作者认为这说明它产生了大量重复预测。本文在 Hungarian 协议下的前景 PQ 为 81.7，背景 PQ 为 65.4，两项都是最好。
- 从 FloorPlanCAD 换到 IndustryCAD 时，符号识别方法大幅下滑（SymPointV2 从 77.0 跌到 28.5），三种模板拟合方法都保持在 53~67，本文降幅最小。按实例重叠程度分组后，本文在每一组都优于 DEIM+ICP，重叠最重的一组差距最大（54.4 对 26.9）。
- 消融（FloorPlanCAD，Hungarian PQ）：去掉模板记忆、改用线性分类头，PQ 降到 71.4。把背景 token 换成 DETR 式查询，PQ 降到 74.7，背景 PQ 降 6.1。反投影改成按欧氏距离就近分配，PQ 降到 75.9。实例顺序改用 Hilbert 曲线，PQ 只降到 79.2，说明对空间连贯的排序方式不敏感。
- 自回归误差传播：第一个错误预测之后，下一个位置的正确率为 78.6%，到第 4 个位置回升到 87.6%，错误影响逐渐减弱。推理时随机删掉模板库一部分，保留 25% 时 PQ 仍有 65.2，性能平滑下降。在 SESYD 上零样本测试，本文 PQ 为 24.67，SymPointV2 为 16.23。
- 代价：参数量 108.3M，单张 RTX 4090 上单样本推理 279.0 ms，而 VecFormer 为 32.9 ms。

## 亮点与局限
- 亮点：
  - 问题重述贴合 CAD 图纸实际的作图方式。每个实例都是一个有效模板，从构造上排除了合并和碎片化错误，输出的（模板, 变换）对还能直接提升到 3D 做数字孪生场景组装。
  - 把模板库作为前缀 token 输入，同时解决了"隐式记忆无法扩展"和"分阶段流程误差累积"两个问题，消融和不同重叠程度的对比都支持这一点。
  - 指出贪心匹配会高估 PQ，并补充了 Hungarian 协议下的评测。另外贡献了更难的 IndustryCAD 数据集。
- 局限：
  - 依赖模板库的覆盖范围。实例到最近模板的 Chamfer 距离超过约 0.07 后，IoU 急剧下降，库外符号无法正确恢复。
  - 实例数特别多的图纸（如 80 个实例，训练数据中不到 1%）会出现尺度分布外的问题：首步 IoU 只有约 0.28，之后沿解码链持续下降。逐 token 生成也让大图推理慢，速度约为 VecFormer 的 8.5 倍时长。
  - 在常用的贪心协议下本文并不领先，SOTA 结论主要建立在作者提出的 Hungarian 协议上。PrimitiveAnything 和 DEIM+ICP 都是作者自己按其范式复现的基线，与原论文实现存在差异。
  - FloorPlanCAD 的模板库由训练集聚类得到，只覆盖约 95% 的实例，库的构造方式本身会影响上限。

## 延伸思考
- 这套"显式模板记忆 + 自回归检索拟合"的框架可以推广到其他带重复部件的结构化输入，例如电路原理图、机械装配图，甚至 3D 扫描中的家具重组。论文的思路可以看作把 Scan2CAD 这类工作改成单阶段、生成式的形式。
- 作者提到的未来方向包括开放词汇的模板适配，以及一次性联合预测实例的全部属性以缩短解码链。另一个值得试的方向是在检索到的模板基础上允许局部形变，以缓解库外实例导致的 IoU 断崖。
- 背景 token 固定绑定类别带来了明显收益，这对其他"类别数固定且每类只有一个掩码"的 stuff 分割任务也有参考价值：动态二分匹配不一定是最优选择。
