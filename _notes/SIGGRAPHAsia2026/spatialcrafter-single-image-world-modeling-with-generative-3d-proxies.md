---
title: "SpatialCrafter: Single-Image World Modeling with Generative 3D Proxies"
authors:
  - "Chuan Fang"
  - "lingteng Qiu"
  - "yixun Liang"
  - "Rui Chen"
  - "Kunming Luo"
  - "Zhaohua Zheng"
  - "tongyuan Bai"
  - "Feipeng Tian"
  - "Zilong Dong"
  - "Zihan Zhou"
  - "Ping Tan"
category: "Neural & Generative"
track: "Conference"
source: "arxiv"
institution:
  - "Hong Kong University of Science and Technology"
  - "Alibaba Group"
  - "ManyCore Tech Inc."
  - "Jilin University"
tags:
  - "World Model"
  - "Video Diffusion Model"
  - "Image-to-Scene Generation"
  - "3D Gaussian Splatting"
  - "Novel View Synthesis"
  - "Flow Matching"
links:
  paper: "https://doi.org/10.1145/3829340.3842158"
  project: "https://fangchuan.github.io/SpatialCrafter/"
  code: "https://github.com/manycore-research/SpatialCrafter"
---
## 一句话总结
从单张图像先用原生 3D 生成器一次性生成与输入视角严格对齐的全局 3D 代理（3D Gaussians），再把视频扩散模型改造成"生成式延迟精修器"，沿用户给定的相机轨迹把代理的粗糙 RGB-D 渲染精修成逼真且 3D 一致的 RGB-D 视频，并配套构建了 115K 场景的混合数据集。

## 研究背景
- 领域现状：基于视频扩散模型（VDM）的世界模型借助互联网视频的生成先验，能从单图生成可探索的场景视频。为保持空间一致性，一类方法用"2D 图像记忆"（复用历史帧作上下文，如 Context-as-Memory、DFoT），另一类用"3D 代理"（单目深度或多视重建得到点云，在新视角渲染后引导 VDM，如 ViewCrafter、GEN3C、Voyager），还有把输入扩成全景再抬升到 3D 的全景代理（如 Matrix-3D）。
- 核心痛点：2D 记忆缺乏 3D 感知，复杂相机运动下出现透视畸变、遮挡错误，且误差累积导致尺度漂移与闭环失败。作者称点云这类代理为"重建式代理"，它们只覆盖输入视角可见部分，未见区域只能靠 VDM 随机幻觉补全。静态变体从不更新代理；增量变体把生成帧回融进点云，结果代理的完整性反过来依赖它本要增强的 VDM 的空间能力。全景代理来自单一光心，大幅平移下没有真正的视差和遮挡推理。
- 本文 idea：换成"生成式代理"。在生成任何视频帧之前，先用原生 3D 生成器从单图预测完整的全局场景，作为稠密、连续、可靠的条件信号交给 VDM。为此要解决两个问题：生成的 3D 代理与输入视角的空间错位，以及缺少带精确几何标注的大规模场景数据。

## 方法
**整体框架**：两阶段。第一阶段基于 TRELLIS 的结构化潜变量（SLAT）框架，用点锚定的稀疏结构流匹配（PaSS Flow）生成与输入图对齐的稀疏体素，再生成体素特征并解码成 3D Gaussian 全局代理。第二阶段沿相机轨迹用 3DGS 渲染代理，得到粗糙的 RGB 与深度序列，作为几何条件输入基于 Wan2.1 的视频 DiT，输出精细的 RGB-D 视频。两阶段都用作者自建的 115K 场景混合数据集训练。

```mermaid
flowchart LR
  A["输入图像 + 预测深度"] --> B["反投影 + 体素化: 条件稀疏体素 V_cond"]
  B --> C["PaSS Flow: 稀疏体素补全"]
  C --> D["SLAT Flow: 体素特征"]
  D --> E["高斯解码器: 全局 3D 代理"]
  E --> F["沿相机轨迹 3DGS 渲染: 粗 RGB-D 视频"]
  F --> G["VAE 编码 + 并行几何注入 (训练时 PAC 扰动)"]
  A --> H["参考图潜变量 z_ref"]
  G --> I["视频 DiT + LoRA"]
  H --> I
  I --> J["精细 RGB-D 视频"]
```

**关键设计**：

1. **点锚定稀疏结构流匹配（PaSS Flow）**。TRELLIS 这类物体级生成器缺少针对视角坐标系的显式监督，生成结果与参考图存在错位，在场景级被明显放大，进而误导下游精修。PaSS 先用输入图和预测深度反投影出局部点云，借已知位姿 $$\boldsymbol{P}_0$$ 变换到目标坐标系并体素化，得到条件稀疏体素 $$V_{\text{cond}}$$，代表输入视角可见的几何。它与带噪稀疏结构 $$V_t$$ 在 DiT 输入端做通道拼接，把"无约束的图像条件 3D 生成"改写成"结构引导的稀疏体素补全"。训练目标是条件流匹配：$$\mathcal{L}_{\text{PaSS}} = \mathbb{E}\,\lVert v_{\phi}(\mathrm{CAT}(V_t, V_{\text{cond}}), t, I_0) - (\epsilon_V - V_0) \rVert_2^2$$。得到对齐的稀疏结构后，再用 SLAT Flow 生成各体素的潜特征，由高斯解码器解码为场景代理。

2. **并行几何注入（Parallel Geometry Injection）**。粗 RGB 与粗深度序列分别经视频 VAE 编码成 $$z_{\text{rgb}}$$、$$z_{\text{depth}}$$，沿宽度方向并排拼成联合几何潜变量 $$z_{\text{geo}}$$。它与带噪视频潜变量 $$z_t$$ 做通道拼接，参考图潜变量 $$z_{\text{ref}}$$ 则按 token 维拼接，用来抑制后续帧的分布漂移。预训练权重全部冻结，只训练 DiT 块内的少量 LoRA 参数，目的是在加入几何引导的同时不破坏 VDM 原有的时空与真实感先验。作者把它类比图形学里的两遍渲染：第一遍由代理给出几何，第二遍由 VDM "重绘"高频纹理并"修补"几何瑕疵。

3. **代理感知扰动（Proxy-Aware Corruption, PAC）**。推理时生成的代理常有纹理过平滑、高频漂浮物、未观测区域的空洞等问题，而训练用的是较干净的数据，精修器容易对代理的特定形态过拟合。PAC 在训练时对每对 $$(I^{\text{cond}}_i, D^{\text{cond}}_i)$$ 随机施加三种退化之一：自适应高斯模糊、块状噪声、局部深度擦除。这样精修器学会判断哪里该贴合物理结构、哪里该自行合成锐利细节，对域外场景也更稳。

4. **混合数据引擎**。数据来自 SpatialGen 合成室内全景 RGB-D（57,431 个房间）、RealEstate10K（65,683 段视频）和 DL3DV（10,510 段视频）。合成数据由全景投影出透视 RGB-D 后反投影成点云；真实视频用 ViPE 配合 Depth Anything v3 估计跨视角一致的深度，再反投影成点云，并过滤不可靠的重建。随后套用 TRELLIS 的数据流程得到 SLAT 并解码成粗 3D Gaussians，沿记录的相机轨迹渲染粗 RGB-D，与干净真值视频配对，并用 Gemini 3 生成文字描述。SpatialGen 原始全景按 0.5m 间隔采样，时间上不够密，作者挑选 2.2K 个场景、每个沿 10 条连续轨迹重渲染，得到 22,421 条视频。最终有 115,295 对用于图像到场景生成，87,115 对用于可控视频生成。

训练细节：第一阶段从 TRELLIS-Image 微调，先在 RealEstate10K/DL3DV 上训练 10K 步，再在 SpatialGen 上训练 10K 步（16 张 H20，batch 128）。第二阶段基于 Wan2.1-Fun-Control，先以 256×256 分辨率训练 12K 步，再以 512×512 训练 4K 步，每段 81 帧（32 张 H20，batch 32）。

## 实验结果
评测设置：从单图和相机轨迹生成 81 帧。合成数据集 SpatialGen-Video 含 104 个场景，均为闭环轨迹；真实数据集为随机抽取的 100 个 RealEstate10K 测试场景和 DL3DV 标准测试集。RPE（重投影误差）和 RVE（回访误差）直接用真值 RGB-D 与轨迹计算，不再经 DROID-SLAM 重新估计。Voyager† 表示作者在自建数据集上复现并微调的 Voyager。下表摘取主实验中 SpatialGen-Video 与 RealEstate10K 的部分指标：

| 方法 | SpatialGen FVD↓ | SpatialGen PSNR↑ | SpatialGen RPE↓ | Re10K FVD↓ | Re10K PSNR↑ | Re10K RPE↓ |
|------|------|------|------|------|------|------|
| DFoT | 771.84 | 12.678 | 0.209 | 277.54 | 15.369 | 0.118 |
| GeometryForcing | 661.71 | 12.722 | 0.197 | 190.41 | 16.46 | 0.093 |
| GEN3C | 525.23 | 13.718 | 0.151 | 199.57 | 15.00 | 0.118 |
| Voyager | 801.04 | 8.204 | 0.278 | 414.72 | 11.605 | 0.144 |
| ViewCrafter | 339.04 | 14.098 | 0.125 | 347.29 | 14.95 | 0.119 |
| Voyager† | 363.39 | 11.412 | 0.192 | 401.91 | 13.840 | 0.116 |
| SpatialCrafter | 193.54 | 14.775 | 0.093 | 148.71 | 17.185 | 0.078 |

- SpatialGen-Video 的 RVE 上，GEN3C 最低（26.60），SpatialCrafter 为 38.69，排第二。DL3DV 上 SpatialCrafter 的 FVD（242.30）、PSNR、SSIM、LPIPS 都最好，RPE 为 0.149，略逊于 ViewCrafter 的 0.147。论文称几何精度在 DL3DV 上"有竞争力"，与这些数字一致。
- 在自建数据上微调的 Voyager† 比原版 Voyager 的 FVD 和 PSNR 都有提升，但 RPE/RVE 仍远差于本文。作者据此认为，收益主要来自一次性生成的全局代理，而非单纯的数据。
- 消融（SpatialGen-Video）：去掉 PaSS 后 FVD 从 193.54 升到 472.07，RVE 从 38.69 升到 153.47。精修器消融用真值粗渲染作条件：只用相机参数条件时 FVD 为 178.47，RGB 条件为 136.27，RGB-D 条件为 114.13，再加 PAC 为 107.03，RPE 依次从 0.107 降到 0.057。
- 定性上，在长轨迹和极端视角变化下，Voyager 出现结构崩塌，GEN3C、ViewCrafter 有明显伪影与几何畸变，DFoT 和 GeometryForcing 在剧烈相机运动下几乎输出静态画面。

## 亮点与局限
- 亮点：
  - 把"重建式代理"换成"生成式全局代理"，在生成视频前就确定整个场景，绕开了增量式方法中代理质量依赖 VDM 的循环问题。
  - PaSS 用可见几何做锚点，把 3D 生成改写成体素补全，直接针对场景级的错位问题，去掉它后各项指标明显变差。
  - 精修阶段只训练 LoRA，并用 PAC 模拟推理时的代理缺陷，思路简单，在消融中逐项有效。
  - 构建了 115K 场景的合成加真实混合数据集，并用 Voyager† 对照实验区分了数据和架构各自的贡献。
- 局限：
  - 论文没有单独讨论局限。以下几点是根据方法推断的。
  - 整个流程依赖第一阶段代理的质量。代理基于 TRELLIS 的稀疏体素网格，分辨率与可覆盖的场景范围受限，超出代理范围的超长轨迹如何处理，文中没有说明。
  - 场景是静态的，没有涉及动态物体或交互。
  - 精修器消融用的是真值粗渲染，没有直接衡量在生成代理上 PAC 带来多少增益。
  - 评测的 RPE/RVE 基于数据引擎给出的位姿和深度，真实数据集上的"真值"本身来自 ViPE + DA3 估计。

## 延伸思考
- 先生成全局 3D、再用视频模型做外观精修，是一种"3D 生成器 + 视频渲染器"的分工，与 DiFix3D+ 等"渲染后用扩散修复"的工作思路相近。区别在于本文的代理来自单图生成，精修对整段视频联合进行，并能外推未见区域。值得追问的是，第二阶段输出的 RGB-D 能否回灌改进代理，形成闭环而不重新引入漂移。
- PaSS 的"可见几何锚点 + 生成补全"思路可以推广到其他需要严格视角对齐的 3D 生成任务，例如从单图生成可编辑的室内场景或机器人仿真环境。
- 可以追问代理质量与最终视频质量的关系：代理只需粗略几何就够了，还是更高分辨率的 3D 生成会带来持续收益？这决定了未来投入应放在 3D 生成端还是视频精修端。
