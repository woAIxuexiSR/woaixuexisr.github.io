---
title: "InterMASH: A Unified Geometric Representation for Grasp Synthesis"
authors:
  - "Xuanze Yang"
  - "Yumeng Liu"
  - "Haiyang Xin"
  - "Changhao Li"
  - "Haowei Shen"
  - "Kai Xu"
  - "Ligang Liu"
  - "Ruizhen Hu"
category: "Animation & Simulation"
track: "Conference"
source: "arxiv"
institution:
  - "University of Science and Technology of China"
  - "Chinese Academy of Sciences"
  - "Shenzhen University"
tags:
  - "Grasp Synthesis"
  - "Hand-Object Interaction"
  - "Spherical Harmonics"
  - "Diffusion Model"
  - "Cross-Embodiment"
  - "Dexterous Manipulation"
links:
  paper: "https://doi.org/10.1145/3829340.3842336"
  project: "https://inter-mash.github.io/"
---

## 一句话总结
InterMASH 在物体周围的球面上布置一组固定锚点，每个锚点用低阶球谐系数同时编码局部手部几何、物体几何和接触，形成跨人手与机械手共享的 token 空间，再用条件 Diffusion Transformer 在这个空间里直接生成抓取。

## 研究背景
- 领域现状：抓取合成要为给定物体生成稳定、物理合理的手-物交互，人手（MANO）和机械手（ShadowHand、Barrett、Allegro 等）两条线各自发展，数据、表示和模型都按手型定制。
- 核心痛点：现有交互表示要么是物体侧接触图，只说"哪里接触"而不描述手的几何；要么是点对点距离、SDF 这类稠密表示，维度高、冗余多，生成出的手点云噪声大。手型之间也缺少统一表示，人手抓取数据要先做代价高的重定向（retargeting）才能用于机械手。
- 本文 idea：结合 BPS（固定基点做共享索引）和 MASH（锚点 + 球谐系数描述局部曲面）。锚点固定在以物体为中心的球面上，提供与手型无关的参考系；每个锚点存几组低阶球谐系数，而不是 BPS 的单个距离标量。这样既紧凑、又能表达细粒度局部几何，并天然是一个 token 序列，适合 transformer 生成。

## 方法
**整体框架**：把抓取合成建模为条件分布 $$p(H \mid O, H_\tau)$$，即给定物体 $$O$$ 和手型 $$\tau$$ 的模板手 $$H_\tau$$，生成抓取手几何 $$H$$。流程分三步：先把手-物交互编码为 InterMASH token；再由条件 DiT 在 token 空间生成手部几何与接触；最后通过逆运动学（IK）把生成的几何解码为关节姿态。

```mermaid
flowchart LR
  A["物体 + 模板手"] --> B["拟合 InterMASH<br/>球面固定锚点 + SH 系数"]
  B --> C["条件 DiT<br/>邻域增强注意力"]
  C --> D["物理引导采样"]
  D --> E["生成手部 token + 接触 token"]
  E --> F["分块 IK<br/>Umeyama 初始化"]
  F --> G["关节姿态 + 全局位姿"]
```

**关键设计**：

1. **联合锚点表示**。一组锚点用 Fibonacci 采样固定在半径 $$r=0.2$$ 的球面上（足以包住数据中所有手和物体）。每个锚点 $$\mathcal{A}_i$$ 同时存手侧和物侧的局部朝向、SH 系数和视锥掩码参数（沿用 MASH 的 vision mask，让每个锚点只看一个局部角度范围，因此低阶 SH 就够用）。另外每个锚点再挂一个只有 4 个系数（SH 阶数到 1）的接触描述子，接触强度沿用 GraspTTA 的定义 $$K(P) = 1 - 2(\mathrm{Sigmoid}(100 D(P)) - 0.5)$$，$$D$$ 为物体点到手点云的最近距离。接触只在训练时做辅助监督，推理时不需要。

2. **跨手型的锚点语义对齐**。固定锚点本身不保证"同一个编号对应手上同一个部位"。作者先用线性分配问题（LAP）把 MANO 模板的曲面块分配给锚点，得到参考顺序；对每种机械手，在手上定义同源关键点，用"块中心到各关键点沿骨架的距离"组成签名，再用 LAP 求使归一化签名差最小的排列 $$\pi_\tau^*$$，把机械手的块映射到 MANO 的顺序。这个对齐对每种模板只做一次，然后通过重心插值传递到所有抓取实例。拟合 SH 系数时采用由粗到细的策略：从 0 阶开始，损失稳定后逐步升到 2 阶，避免一开始就优化高频项导致不稳定。

3. **条件 DiT 与邻域增强注意力**。待生成的干净状态是每个锚点的手侧 MASH 参数加接触描述子，条件是物体侧和模板手侧的 MASH 参数。锚点位置用 RoPE 编码，DiT block 里自注意力建模生成 token 之间的依赖，交叉注意力注入物体和模板手的先验。为利用几何邻接，作者用模板手和物体曲面块的 $$k$$ 近邻图构造稀疏偏置 $$s_{ij}$$，直接加到注意力 logits 上：$$\alpha_{ij} = \mathrm{softmax}(q_i k_j^\top / \sqrt{d_h} + s_{ij})$$。

4. **物理引导的训练与采样**。参照 DexGrasp Anything，训练时在由 token 重建的点云上加物理惩罚 $$\mathcal{L}_{phys}$$（穿透、自碰撞、接触稳定性）。采样时先用预测噪声估计去噪结果 $$\hat{f}_0$$，在这个较干净的几何上计算物理能量，再把 DDPM 后验均值沿梯度平移：$$\tilde{\mu} = \mu_\phi - s\Sigma_t \nabla_{f_t}\mathcal{L}_{phys}(\hat{f}_0)$$。最后的 IK 按锚点-块对应做分块拟合，比全局曲面拟合歧义更小。在 CMapDataset 的 ShadowHand 生成样本上，IK 平均 $$\ell_1$$ Chamfer 误差为 0.0125 m，成功率 99.5%，每个样本解码约 0.39 秒。

## 实验结果
主实验是 DexGraspNet（ShadowHand）上的单手抓取生成，按 DexGraspNet 标准协议评测。Suc.6 为六个扰动方向都稳定的比例，Suc.1 为至少一个方向稳定的比例，Pen. 为最大穿透深度，Div. 为局部姿态参数的平均标准差。

| 方法 | Suc.6 ↑ | Suc.1 ↑ | Pen. ↓ | Div. ↑ |
|------|--------|--------|--------|--------|
| UniDexGrasp | 33.9 | 70.1 | 31.9 | 0.14 |
| UGG | 46.9 | 79.0 | 25.2 | 0.14 |
| DexGrasp Anything | **53.6** | 90.4 | 21.5 | **0.22** |
| D(R, O) | 46.9 | 89.7 | 17.5 | 0.20 |
| InterMASH（本文） | 53.5 | **91.9** | **16.2** | 0.14 |

本文在 Suc.1 和穿透上最好，Suc.6 与最强基线基本持平，但多样性明显低于 DexGrasp Anything 和 D(R, O)。作者把这解释为表示和物理目标让模型偏向更稳的抓取，以多样性为代价。

其他实验：
- **跨手型**：在过滤后的 CMapDataset 上用一个模型同时训练 ShadowHand 和 Barrett。Barrett 成功率 90.30%，高于 D(R, O) 的 87.30%；ShadowHand 为 64.15%，明显低于 D(R, O) 的 83.00%。加入 Barrett 数据后，ShadowHand 成功率从单独训练的 57.62% 提到 64.15%，多样性从 0.416 小幅降到 0.396。
- **人手先验迁移**：在 DexGRAB 上训练的模型，用 DexGRAB 与 MANO 版 GRAB 1:1 混合数据微调后，Suc.6 从 25.8 升到 29.0，多样性从 0.450 升到 0.500，但穿透从 14.9 mm 升到 18.6 mm。作者认为这是因为 GRAB 本身穿透更大（24.6 mm，DexGRAB 为 11.34 mm）。
- **表示消融**：统一 DiT 和 IK 流程、关闭物理引导和邻域注意力、均为 128 个锚点时，InterMASH 在 Barrett / Allegro / Shadow 上的成功率为 52.70 / 15.90 / 20.00%，BPS 只有约 4~5%，基于 VAE 的块嵌入在 Barrett 上为 24.8~33.2%。
- **组件消融**：物理引导训练把 Barrett / Shadow 成功率从 80.17 / 51.06% 提到 86.10 / 59.50%；物理引导采样继续提升 Shadow；再加邻域增强注意力达到 90.30 / 64.15%，多样性略降。

## 亮点与局限
- 亮点：
  - 用"固定球面锚点 + 每锚点低阶 SH"统一了人手和多种机械手的交互表示，每个锚点就是一个低维 token，可直接交给 transformer，比稠密隐式场更省。
  - 借助 MANO 参考顺序加关键点距离签名的 LAP 对齐，让同一锚点编号在不同手型上对应语义相近的部位，这是混合手型训练能成立的前提。
  - 手部几何和接触在同一表示里联合生成，并配合物理引导训练与采样，穿透指标在 DexGraspNet 上最低。
  - 实验显示人手 GRAB 数据可以在不做显式重定向的情况下用于提升机械手抓取的成功率和多样性。
- 局限：
  - 作者承认表示较通用、手型先验少，对高自由度手在小数据下不够省数据：CMapDataset 上 ShadowHand 成功率 64.15%，与 D(R, O) 的 83.00% 差距明显。
  - DexGraspNet 上多样性只有 0.14，与 UniDexGrasp 等持平，明显低于 DexGrasp Anything（0.22）。
  - 人手先验迁移的提升幅度不大（Suc.6 提高 3.2 个点），同时穿透变差，迁移质量受源数据质量影响。
  - 混合左右手训练时存在手性歧义，正文只在补充材料中讨论。
  - 最终姿态依赖 IK 后处理，生成的几何与可执行关节姿态之间仍有一步优化误差。

## 延伸思考
- InterMASH 的核心是"共享的离散空间索引 + 局部连续描述子"，这个思路可以推广到双手交互、手-物-场景交互，甚至全身与物体接触，只要能定义跨形态的语义对齐。
- 跨手型对齐目前依赖人工定义的同源关键点和骨架距离，对拓扑差异很大的手（如两指夹爪、吸盘）是否适用值得追问，或许可以用学习到的对应替代手工签名。
- 作者提出的未来方向是给高自由度手补充更省数据的先验或预训练目标。一个自然的做法是先在大规模人手数据上预训练 InterMASH token 空间，再在少量机械手数据上微调。
- 物理引导采样只在低噪声步更可靠，若改用 flow matching 或一致性模型等少步采样器，物理引导应该放在哪些步、强度如何调，是工程上需要考虑的问题。
