---
title: "OceanXL: Large-scale Underwater 3D Gaussian Splatting via Block Partitioning and Adaptive Pruning"
authors:
  - "Haoran Wang"
  - "Shaoyu Cai"
  - "Zhuodong Jiang"
  - "Adrian Azzarelli-Bonnardel"
  - "Guoxi Huang"
  - "Eng Tat Khoo"
  - "Brett Seymour"
  - "Fan Zhang"
  - "David Bull"
  - "Nantheera Anantrasirichai"
category: "Reconstruction"
track: "Conference"
source: "arxiv"
institution:
  - "University of Bristol"
  - "National University of Singapore"
  - "National Park Service"
tags:
  - "3D Gaussian Splatting"
  - "Underwater Reconstruction"
  - "Large-Scale Reconstruction"
  - "Scene Partitioning"
  - "Gaussian Pruning"
  - "Difference of Gaussians"
links:
  paper: "https://doi.org/10.1145/3829340.3842316"
  project: "https://wanghaoran16.github.io/OceanXL-Large-scale-Underwater-3D-Gaussian-Splatting/"
---
## 一句话总结

OceanXL 用"按点数均衡的自适应分块 + 轻量的水下深度补偿致密化 + 带选择性 DoG 激活的剪枝"三件套，让大尺度水下场景的 3D Gaussian Splatting 能在单张 RTX 3090 上快速训练，模型体积约为 BlockGaussian 的三分之一（图元数平均只有其 32.3%），画质持平或略好；同时发布了沉船与珊瑚礁的大尺度水下数据集。

## 研究背景

- 领域现状：3DGS 已能实时、高质量地重建场景。水下方向有 UW-GS、WaterSplatting、SeaSplat、RUSplatting 等方法，它们引入水下成像模型（衰减、后向散射）来提升画质；大场景方向有 Hierarchical-GS、CityGaussian、Octree-GS、BlockGaussian 等分块或层级方案；紧凑化方向则有各种基于不透明度、贡献度、梯度的剪枝方法。
- 核心痛点：水下 3DGS 基本只在小场景上做；大场景方法和剪枝方法都假设空气中、观测干净。大尺度水下场景里，能见度和衰减随空间变化，需要大量高斯去表达，显存和训练时间都扛不住；水下观测噪声还会让剪枝误保留错误结构。另外，现有方法用 MLP 估计水体参数来补偿衰减导致的致密化不足，额外网络开销不小。
- 本文 idea：分而治之。先按点云内容做负载均衡的分块，每块独立训练再合并；块内用只有两三个可学习标量的深度分段权重代替 MLP 来补偿衰减，再用渐进剪枝压缩模型，并只对"重建敏感"的图元启用 Difference-of-Gaussians（DoG）来补回细节。

## 方法

**整体框架**：从 COLMAP 得到稀疏点云和相机位姿后，先用 Balanced Scene Partitioning（BSP）把场景切成点数相近的块，并为每块分配可见相机；每块用 Underwater-Pruning Accelerated Gaussian Splatting 独立优化，其中的"水下轻量密度控制"包括水下补偿致密化（UCD）和带选择性 DoG 激活的自适应剪枝（Wise Adaptive Pruning，WAP）；最后把各块合并为全局表示。

```mermaid
flowchart LR
  A["SfM 稀疏点云 + 相机位姿"] --> B["BSP 均衡分块<br/>+ 按可见性分配相机"]
  B --> C["每块初始化高斯"]
  C --> D["前 20K 迭代：<br/>深度分段补偿致密化 UCD"]
  D --> E["随后 10K 迭代：<br/>自适应剪枝至 50%<br/>+ 选择性 DoG 激活"]
  E --> F["训练至 40K 迭代"]
  F --> G["合并各块为全局场景"]
```

**关键设计**：

1. **Balanced Scene Partitioning（均衡分块）**
   - 是什么：一种按点数递归二分的自适应分块。先根据点云三个主轴的长度 $$l_1 \ge l_2 \ge l_3$$ 判断场景是否近似平面：$$l_3/l_2 < \tau_{geo}$$（所有场景都取 0.3）时做 2D 分块，否则做 3D 分块。
   - 为什么：固定网格或从几何中点对半切（BlockGaussian 的做法）会让密集块点数和相机过多、稀疏块几乎没有信息，各块优化成本差距大，也会多出不必要的块。
   - 怎么做：某块点数超过阈值（由 GPU 容量决定，例如 ISRO 上每块 40,000 点）就沿最长轴切开。切分位置不固定在中点，而是在 $$[0.3, 0.7]$$ 范围内离散搜索切分比例 $$r$$，使相对不均衡度 $$\frac{\lvert N_1(r) - N_2(r) \rvert}{\max(N_1(r), N_2(r))}$$ 最小。分块后扩大边界，按 SfM 点重叠率挑选相机（分成 base 和 border 视图），补入这些相机看到的块外点以保证跨边界一致，并丢弃点数或相机数过少的退化块。

2. **Underwater-Compensated Densification（水下补偿致密化）**
   - 是什么：按相机空间深度把高斯分成近、中、远三组，给致密化梯度乘一个分组权重：近处 $$w_i = 1$$，中段 $$w_i = f_{mid}$$，远处 $$w_i = f_{far}$$。
   - 为什么：水下衰减会压低 2D 位置梯度，远处、退化严重的区域高斯分裂不足、欠重建。已有工作用 MLP 估计水体参数来补偿，计算开销大。
   - 怎么做：$$f_{mid}$$、$$f_{far}$$ 是可学习标量，约束 $$f_{far} \ge f_{mid}$$。致密化不可微，所以用无梯度的 SPSA（同时扰动随机逼近）来优化。深度分界固定取 $$z_{near} = \frac{1}{3} z_{max}$$、$$z_{far} = \frac{2}{3} z_{max}$$。

3. **Wise Adaptive Pruning 与选择性 DoG 激活**
   - 是什么：在致密化结束后渐进剪掉低贡献图元，最终只保留原始数量的 50%。为了在图元变少时保住细节，引入 DoG 图元 $$DoG(x) = G(x) - G_p(x)$$，其中伪高斯 $$G_p$$ 与主高斯共享中心和核参数，只有不透明度和尺度不同，可以表达更尖锐的局部结构。
   - 为什么：此前的做法（作者引用的 Wang et al. 2026）先给所有图元启用 DoG，再把不敏感的退化回普通高斯，很多图元其实不负责高频细节，白白增加计算。
   - 怎么做：只有未加权 2D 位置梯度的模长超过阈值 $$\tau$$ 的图元才启用 DoG，即 $$a_i = \mathbb{I}\left(\lVert \partial \mathcal{L} / \partial \mathrm{mean2D}_i \rVert_2 > \tau\right)$$。这里刻意不乘深度权重 $$w_i$$，避免 DoG 激活偏向远处。

## 实验结果

主实验在五个大尺度水下场景上对比大场景 3DGS 基线（另有把 UW-GS 接上 BSP 的水下基线）。下表摘取每个场景的模型体积（GB）和 PSNR，格式为"体积 / PSNR"；OOM 表示单卡显存溢出。

| 方法 | ISRO | KWAJ | Eiffel Tower 2016 | Tabuhan P1 | Komodo |
|------|------|------|-------------------|------------|--------|
| UW-GS + BSP | 0.923 / 20.53 | 1.070 / 21.32 | 1.320 / 19.98 | OOM | 0.891 / 22.56 |
| Hierarchical-GS | 13.310 / 20.28 | 6.280 / 21.42 | 9.110 / 17.30 | 39.530 / 16.28 | 1.590 / 23.98 |
| CityGaussian | 2.050 / 21.42 | 1.090 / 21.90 | 0.450 / 21.91 | 3.800 / 18.31 | 2.440 / 28.09 |
| Octree-GS | 1.420 / 24.14 | 0.373 / 24.20 | 0.184 / 23.20 | OOM | 0.181 / 28.31 |
| BlockGaussian | 3.300 / 24.43 | 0.630 / 27.47 | 2.700 / 23.77 | 17.700 / 20.87 | 0.410 / 26.00 |
| OceanXL | 0.317 / 25.03 | 0.204 / 27.35 | 0.545 / 24.29 | 8.440 / 20.91 | 0.166 / 28.45 |

- 训练时间：OceanXL 在 ISRO 上 32m50s，BlockGaussian 要 269m4s；Komodo 上 19m7s 对 30m39s；Tabuhan P1 上 307m20s 对 646m15s。
- 例外：在 Eiffel Tower 2016 上 Octree-GS 更小更快（0.184 GB、26m22s），但 PSNR 低约 1 dB；在 Tabuhan P1 上 CityGaussian 体积更小，但作者为让它能在单卡上训练限制了其点云增长。LPIPS 方面 OceanXL 并不总是最好，例如 ISRO 上为 0.428，Octree-GS 为 0.377。
- 消融（Abyssal 数据集平均）：以 3DGS + BlockGaussian 分块为基线（PSNR 22.40，0.670 GB）。换成 BSP 后 PSNR 升到 23.05，训练从 43 分钟降到 31 分钟；加 UCD 后 PSNR 跳到 26.36，但体积增至 0.768 GB；加不带 DoG 的剪枝，体积降到 0.242 GB，PSNR 降到 26.04；全量 DoG 恢复到 26.26 但训练回到 37 分钟；选择性 DoG 得到 26.19、28m56s、0.261 GB，在画质、体积、速度之间取得折中。
- 小场景泛化（SeaThru-NeRF）：与水下专用方法相比，OceanXL PSNR 28.75（RUSplatting 29.29、UW-GS 28.82），体积仅 0.125 GB，比对比方法小 82%~97%。

## 亮点与局限

- 亮点：
  - 用只有两个可学习标量的深度分段权重替代 MLP 去补偿水下衰减，消融里这一项带来最大的画质提升（PSNR +3.3 dB），代价很小。
  - 分块按点数均衡切分，在单张 RTX 3090 上就能训练大场景，各块体积通常只有几百 MB，便于在 VR 或实时引擎里按块流式加载。
  - 发布了沉船、飞机残骸和三段珊瑚礁视频组成的大尺度水下数据集，填补了评测空白。
- 局限：
  - 深度分界固定为最大深度的 1/3 和 2/3，DoG 激活阈值也是手设，未必能适应空间变化的水体光学性质。
  - 稀疏视角下，激进剪枝会削弱细节表达，渲染偏模糊。
  - 没有显式处理动态鱼群，持续可见或快速运动的鱼可能产生漂浮物、模糊或重影。
  - LPIPS 等感知指标并非全面领先，选择性 DoG 相比全量 DoG 在画质上略有让步；新数据集的发布写的是"录用后"，以作者实际放出为准。

## 延伸思考

- 深度分段补偿本质上是"致密化梯度随距离衰减"的补救手段，可以迁移到雾天、烟雾等能见度随距离下降的场景，作者也提到了这一点。把固定的三段换成连续的、随空间变化的权重场，是一个直接的改进方向。
- 选择性 DoG 激活不依赖水下先验，只看重建敏感度，可以和其他紧凑化 3DGS 方法组合，值得在空气中场景上单独验证收益。
- 分块合并后的跨块一致性主要靠扩边和补点，块边界处的外观是否连续、能否与 LoD 层级结构结合，文中讨论较少，值得追问。
