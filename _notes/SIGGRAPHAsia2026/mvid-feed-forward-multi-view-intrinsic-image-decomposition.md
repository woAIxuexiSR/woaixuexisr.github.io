---
title: "MVID: Feed-Forward Multi-View Intrinsic Image Decomposition"
authors:
  - "Kang Du"
  - "Duotun Wang"
  - "Wanling Li"
  - "Yirui Guan"
  - "Zeyu Wang"
category: "Image & Video"
track: "Conference"
source: "arxiv"
institution:
  - "Hong Kong University of Science and Technology (Guangzhou)"
  - "Hong Kong University of Science and Technology"
  - "Tencent"
tags:
  - "Intrinsic Decomposition"
  - "Multi-View"
  - "Feed-Forward"
  - "Transformer"
  - "Self-Supervised Learning"
  - "Illumination Editing"
links:
  paper: "https://doi.org/10.1145/3829340.3842210"
  project: "https://github.com/dukang/MVID"
---

## 一句话总结
MVID 是首个基于"残差成像模型" $$I = A \odot S + R$$ 的前馈式多视角本征图像分解方法：用预训练多视角 Transformer 聚合整场景上下文，再用可学习的"因子查询适配器"分别读出 albedo、漫反射 shading 和非漫反射残差，并借助成像模型在无标注真实视频上自监督训练，得到跨视角一致的本征分量。

## 研究背景
- 领域现状：本征图像分解（把图像拆成材质反射率与光照相关分量）近年转向残差成像模型 $$I = A \odot S + R$$（Colorful Diffuse 等）：$$A$$ 是稳定的 albedo，$$S$$ 是彩色漫反射光照与阴影，$$R$$ 吸收高光等非漫反射外观。这种形式能直接解释 RGB 观测，无需显式估计 BRDF、光照或几何。另一路是多视角逆渲染（MAIR/MAIR++、IDArb 等），直接回归 SVBRDF、光照等物理参数。
- 核心痛点：单视角方法缺少场景级上下文，难以判断哪些外观属于材质、哪些属于光照/遮挡/视角相关效应，逐帧独立处理会导致 albedo 颜色漂移、阴影泄漏进 albedo 等跨帧不一致；扩散先验方法还会"幻想"出看似合理但与真实场景不符的细节。多视角逆渲染方法则因几何、可见性、光照估计不确定性太大，基本只能依赖合成数据，难以用真实图像做自监督。
- 本文 idea：同一表面点在不同视角下 albedo 应当一致，光照、阴影变化交给 shading，剩下的视角相关效应交给残差。于是用多视角聚合给分解提供场景上下文，并保持输出在图像域（不估计物理参数），这样重建 $$\hat{A} \odot \hat{S} + \hat{R}$$ 与输入的差异就能直接作为真实数据上的自监督信号。

## 方法
**整体框架**：输入同一静态场景的若干张重叠视图，先用基于 VGGT 的多视角 Transformer 聚合器把所有视图编码成一组共享的多层 token；随后双路解码：一路预测相机、深度、法线等辅助几何，另一路经过多层因子查询适配器，为 albedo / shading / residual 各生成一份因子专属 token，再由各自的 DPT 式稠密预测头输出每个视角的三个本征分量。推理时不维护任何显式 3D 表示，各视角输出因为来自同一共享表示而被隐式耦合。

```mermaid
flowchart LR
  I["多视角 RGB 输入"] --> AGG["多视角 Transformer 聚合器<br/>帧内/跨视角交替注意力"]
  AGG --> T["多层共享 token"]
  T --> GEO["辅助几何头<br/>相机 / 深度 / 法线"]
  T --> ADA["多层因子查询适配器<br/>Read + Write"]
  ADA --> HA["Albedo 头<br/>+ CNN 局部细节融合"]
  ADA --> HS["Shading 头"]
  ADA --> HR["Residual 头"]
  HA --> REC["重建 Î = Â⊙Ŝ + R̂"]
  HS --> REC
  HR --> REC
  REC --> L["与输入 RGB 比较<br/>自监督"]
```

**关键设计**：

1. **共享多视角表示**：直接在 VGGT 式聚合器上构建，每张图切 patch 后通过帧内与跨视角交替注意力融合，得到层级 token $$\mathbf{T}^l \in \mathbb{R}^{V \times P \times C}$$。作者不显式做像素匹配，而是让所有视角从同一表示解码；几何头的初始化与监督让这个表示"带几何"。实验也印证这一点：换成纯 2D 骨干后精度和一致性都下降，输入视图越多收益越大。

2. **多层因子查询适配器（读-写机制）**：三种因子依赖的线索不同（albedo 看材质颜色，shading 看光照/几何/遮挡，residual 看局部高光），从同一 token 直接解码会造成因子间泄漏。做法是为每个因子设置 $$M=8$$ 个可学习查询 $$\mathbf{Q}_k$$：
   - Read：$$\mathbf{Z}_k^l = \mathrm{CrossAttn}(\mathbf{Q}_k, \bar{\mathbf{T}}^l)$$，其中 $$\bar{\mathbf{T}}^l$$ 把视角与 patch 维展平，使查询能从全部视角汇集证据；
   - Write：$$\tilde{\mathbf{T}}_k^l = \mathbf{T}^l + \alpha_k^l\left(\mathrm{CrossAttn}(\mathbf{T}^l, \mathbf{Z}_k^l) - \mathbf{T}^l\right)$$，以 patch token 为 query 把因子摘要写回稠密 token；门控标量 $$\alpha$$ 初始化为 0.1，使适配器起步接近恒等映射。
   该操作施加在与 DPT 头特征尺度对齐的第 4/11/17/23 层。没有任何注意力监督，查询也自发分化：albedo 查询关注材质颜色，shading 与 residual 查询关注阴影与高光。

3. **逐因子稠密预测与 albedo 局部细化**：每个因子用独立的 DPT 头解码。albedo 对纹理最敏感，patch 级 token 分辨率不够，因此通过门控把多尺度 ResNeXt CNN 特征注入 DPT 各层级。CNN 支路负责像素对齐的细节，多视角 token 负责一致性。

4. **合成+真实混合训练目标**：总损失为
   $$\mathcal{L} = \lambda_{\text{intr}}\mathcal{L}_{\text{intr}} + \lambda_{\text{recon}}\mathcal{L}_{\text{recon}} + \lambda_{\text{cv}}\mathcal{L}_{\text{cv}} + \lambda_{\text{ada}}\mathcal{L}_{\text{ada}} + \lambda_R\mathcal{L}_R + \lambda_{\text{aux}}\mathcal{L}_{\text{aux}}$$
   - $$\mathcal{L}_{\text{intr}}$$：合成数据上对 A/S/R 的 L1 监督（Hypersim、InteriorVerse、Structured3D、自建 UAV-Synth）；
   - $$\mathcal{L}_{\text{recon}}$$：$$\lVert \hat{A}_i \odot \hat{S}_i + \hat{R}_i - I_i \rVert_1$$，在无标注真实序列（RealEstate10K、ScanNet++、UAVLight）上是主要监督信号；
   - $$\mathcal{L}_{\text{cv}}$$：用深度和位姿把相邻视角 albedo 变换到当前视角后求 L1，只在几何可靠的合成数据上使用；
   - $$\mathcal{L}_R$$：惩罚大面积低频残差，防止出现 $$A=I, S=1, R=0$$ 这类退化解，让 $$R$$ 保持小而局部；
   - $$\mathcal{L}_{\text{ada}}$$（查询多样性与门控正则）和 $$\mathcal{L}_{\text{aux}}$$（深度/法线监督）作为辅助项。

## 实验结果
主实验在 Hypersim 测试集（15 个未见场景，每场景 5 视角）上评估逐帧分解精度，所有方法都不做逐场景优化。下表摘取 albedo、shading 与重建的 PSNR/LPIPS 及单帧耗时：

| 方法 | Albedo PSNR↑ | Albedo LPIPS↓ | Shading PSNR↑ | Recon PSNR↑ | 耗时 s/帧↓ |
|------|------|------|------|------|------|
| Colorful (单视角) | 18.29 | 0.312 | 16.10 | – | 0.21 |
| RGB-X (单视角) | 20.80 | 0.266 | 12.59 | – | 5.78 |
| DiffR (多帧) | 17.29 | 0.357 | 8.40 | – | 2.03 |
| IDArb (多视角) | 16.09 | 0.403 | – | – | 0.92 |
| MAIR++ (多视角) | 16.98 | 0.388 | – | – | 7.3 |
| MVID-Single | 23.38 | 0.270 | 19.41 | 24.77 | 0.15 |
| **MVID** | **24.72** | **0.246** | **20.11** | **25.58** | 0.19 |

（DiffR 的 shading 由其预测的 diffuse 与 basecolor 推算得到，不完全可比。）

其他实验要点：
- **跨视角一致性**：把预测 albedo 变换到参考视角计算一致性指标 A-CV。MVID 在 Hypersim 上 PSNR 26.68 / MAE 0.020，在真实场景上 PSNR 25.14 / MAE 0.035，均为最优；外部基线中最好的是同样采用残差成像模型的 Colorful（PSNR 25.22 / 24.15），面向 BRDF 的 IDArb 只有约 18 dB。
- **锐度 vs. 忠实度**：RGB-X 等扩散方法 LPIPS 有竞争力但 PSNR 更差，在阴影或弱纹理区会补出锐利但不符合真值、且跨视角漂移的细节；MVID 更忠实也更稳定，代价是这类区域可能偏平滑。
- **消融**：去掉因子查询适配器后 albedo PSNR 从 24.72 降到 22.85；去掉成像重建约束降到 22.80，是逐因子精度下降最大的一项；去掉跨视角一致性损失后逐帧精度变化不大，但真实场景 A-CV 从 25.14 降到 22.95；不用真实数据训练时合成集 PSNR 相近，但真实 A-CV 降至 22.70，albedo 里阴影泄漏更明显；去掉 CNN 局部融合会让 albedo PSNR 降至 24.01，A-CV 基本不变。输入视角数从 1 增加时三项指标单调上升，约在 5 视角处饱和。
- **应用**：固定 albedo、编辑 shading/residual，可做多视角一致的图像域光照编辑（色温、明暗方向等）；$$\hat{A} \odot \hat{S}$$ 可直接作为去高光结果。

## 亮点与局限
- 亮点：
  - 输出留在图像域（A/S/R），使成像重建能直接作为真实无标注多视角视频上的自监督信号，避开了逆渲染方法中物理参数估计不确定、难以用真实数据训练的问题。
  - 因子查询适配器结构轻量、可解释，消融显示它对精度和一致性都有明显贡献，查询分化无需额外监督。
  - 速度快（约 0.19 s/帧），且同一模型在单视角下运行（MVID-Single）就已超过主要基线，多视角聚合进一步带来提升。
- 局限：
  - 受 patch token 分辨率限制，栏杆等细结构会变形；欠约束区域偏平滑。
  - 暗部、透明、强反射及强视角相关区域仍难处理，部分编辑结果带有"合成感"。
  - 残差只是图像域修正项而非物理分量，因此编辑只是图像空间操作，不是基于物理的重光照，且光照编辑仅做了定性验证。
  - 假设静态场景和充分的视角覆盖；受显存限制，单次前向的输入视角数是固定的。
  - 各对比方法的训练数据并不相同，作者在补充材料中讨论了这一点，但跨方法比较仍要打折看。

## 延伸思考
- 这是把 VGGT 这类 3D 基础模型的共享表示迁移到"外观分解"任务的一个例子：几何先验通过初始化与辅助监督进入网络，推理时不需要显式 3D。类似思路也可用于法线、材质或语义等稠密任务。
- 残差 $$R$$ 目前是"杂项桶"。作者提出的方向是把它进一步分解为高光、透明等可编辑分量，并与显式光照估计结合，从而接近物理重光照；与 3DGS 等显式表示联合优化，则可同时得到一致的新视角合成与重光照。
- 跨视角一致性损失只能用在几何可靠的合成数据上。能否用聚合器自身预测的深度和位姿，在真实数据上也加入这一约束，值得追问。
- 去掉真实数据训练后合成指标几乎不变、真实一致性却明显下降，说明仅看合成基准会低估域差距。评测多视角本征分解时，真实场景的一致性指标应当作为必报项。
