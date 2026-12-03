---
title: "Generating HDR Video from SDR Video"
authors:
  - "SaiKiran Tedla"
  - "Francesco Banterle"
  - "Trevor Canham"
  - "Karanpreet Raja"
  - "David B. Lindell"
  - "Kiriakos N. Kutulakos"
  - "Jiacheng Li"
  - "Feiran Li"
  - "Daisuke Iso"
category: "Image & Video"
track: "Conference"
source: "arxiv"
institution:
  - "Sony AI"
  - "York University"
  - "ISTI-CNR"
  - "University of Toronto"
tags:
  - "HDR Video"
  - "Inverse Tone Mapping"
  - "Exposure Bracketing"
  - "Video Generation"
  - "Flow Matching"
links:
  paper: "https://doi.org/10.1145/3829340.3842206"
  project: "https://sdr2hdrvideo.github.io/"
---
## 一句话总结

把预训练 SDR 视频生成模型 Wan2.2 微调成"包围曝光生成器"：输入一段普通 SDR 视频，生成时间对齐的 −4/0/+4 EV 三档线性 SDR 视频，再用一个只有约 5K 参数的逐像素融合网络合成 HDR 视频，从而绕开"视频模型的 VAE 无法表示 HDR"这一障碍。

## 研究背景

- 领域现状：HDR 显示器已普及到手机和笔记本，影视行业也在大量产出 HDR 内容，但几十年积累的 SDR 视频需要升格（inverse tone mapping，即把 SDR 映射回高动态范围）。已有方法涵盖经典全局算子、CNN、Transformer、GAN 和图像扩散模型。
- 核心痛点：SDR 视频里有过曝裁切的高光和被压死、被量化的暗部，直接拉伸只会放大这些缺陷，需要"生成"丢失的内容。单图方法逐帧使用会闪烁、曝光漂移；大规模视频生成模型先验很强，但其 VAE 只在 8-bit SDR 数据上训练，直接编码线性或 log 编码的 HDR 帧会出现明显伪影；HDR 视频数据又极少，无法重训。同期的 DiffHDR、LumiVid 把 HDR 重新编码到 Log-Gamma / LogC3 空间再做补全，仍有 VAE 往返伪影。
- 本文 idea：借用摄影里的包围曝光。包围序列里每一帧本身就是 SDR 图像，天然落在 SDR 视频模型的潜空间里。因此不直接生成 HDR，而是让视频模型为每帧生成多档曝光，相当于"N 台同步但曝光不同的相机"，再把问题还原成经典的多曝光融合。

## 方法

**整体框架**：两阶段。多曝光视频模型（MEVM）以任意相机响应曲线（CRF）编码的 SDR 视频为条件，生成线性化的三档曝光视频 $$\{V_0, V_-, V_+\}$$（0、−4、+4 EV）；视频融合模型（VMM）逐帧把三档曝光合成 HDR 帧 $$H$$。

```mermaid
flowchart LR
  A["输入 SDR 视频 V_CRF"] --> B["Wan2.2 VAE 编码"]
  B --> C["时间维拼接: 条件帧 + 三档噪声潜帧"]
  C --> D["Flow-matching DiT<br/>+ 曝光感知 RoPE"]
  D --> E["VAE 分别解码三档曝光<br/>V0 / V- / V+"]
  E --> F["VMM 逐像素 MLP + 跨曝光自注意力<br/>预测融合权重"]
  F --> G["加权合成辐亮度 → HDR 视频"]
```

**关键设计**：

1. **按时间轴堆叠曝光**：基于 Wan2.2-I2V-5B（50 亿参数的 flow-matching Transformer）。把条件 SDR 潜视频和三段噪声初始化的曝光潜视频沿时间维拼接，得到 $$4\tilde{F}$$ 个潜帧送入 Transformer。选时间维而不是通道维，是为了保持预训练 VAE 的潜通道数（48）和模型原本的视频输入格式不变；去噪后对每档曝光分别用 VAE 解码。作者还观察到，原始 Wan2.2 被提示"make brighter / make darker"时已能改变亮度，但这种变化没有标定、帧间不对齐、也不是线性曝光阶梯，微调的目的就是把这种隐含能力变成可用于融合的标定包围曝光。

2. **曝光感知 RoPE**：原始轴向 RoPE 只编码时空位置，模型无从知道一个 token 属于哪档曝光、哪些 token 对应同一时刻。作者为每帧引入三个索引：曝光索引 $$e$$（取该帧 EV 值）、二值 CRF 标记 $$c$$（区分 CRF 编码的输入帧与线性输出帧）、相对帧索引 $$r$$（把不同曝光的同一时刻归为一组）。三者做正弦编码、拼接、线性投影后作为 RoPE 旋转角的偏移：$$\bar{\theta} = \theta + \alpha \odot \mathrm{Linear}(\mathrm{Concat}[\gamma(e), \gamma(c), \gamma(r)])$$，其中门控 $$\alpha$$ 初始化为 0，保证训练开始时不破坏预训练行为。

3. **训练数据与 L1 flow-matching 损失**：从真值 HDR 视频按固定 4 EV 间隔采样线性多曝光序列，中间档曝光在"10% 像素压黑"到"30% 像素过曝"之间随机取；对中间档施加传感器噪声、随机 CRF、裁切和量化，得到 SDR 输入。损失用 L1 而不是常规 L2 的速度误差 $$\lVert \hat{v} - (\tilde{V} - \boldsymbol{\epsilon}) \rVert_1$$，目的是让各档曝光的损失权重更均衡。训练数据只有 Stuttgart 数据集的 26 段 HDR 视频（11,336 个 17 帧片段），先 512×768 再 704×1280 各 15 个 epoch，8 张 H100 约一周。

4. **可学习的逐像素融合 VMM**：经典 Debevec–Malik 融合无法纠正 VAE 往返带来的细小数值偏差，会降低感知质量。VMM 对每档曝光先算辐亮度 $$R_k = V_k / E_k$$，构造 7 维特征 $$[V_k, R_k, E_k]$$，经逐像素 MLP 和跨曝光自注意力后 softmax 得到权重，输出 $$H = \sum_k W_k \odot R_k$$。训练时把真值多曝光序列过一遍 VAE 编解码来模拟失真，用归一化后的 log 空间 L1 损失监督。

## 实验结果

主实验：在 Stuttgart（9 个测试场景）和 UBC（10 个场景）上，从真值 HDR 合成过曝 / 欠曝的 8-bit SDR 输入（17 帧），对比单图方法 SingleHDR、X2HDR、LEDiff 和视频方法 HDRCNN、LumiVid。下表摘取主指标 CVVDP（越高越好）和 M-FID（Mantiuk 色调映射后的 FID，越低越好）：

| 设置 | 方法 | Stuttgart CVVDP↑ | Stuttgart M-FID↓ | UBC CVVDP↑ | UBC M-FID↓ |
|------|------|------|------|------|------|
| 过曝 | SingleHDR | 6.00 | 0.70 | 4.02 | 1.62 |
| 过曝 | LEDiff | 5.74 | 3.72 | 5.85 | 0.45 |
| 过曝 | HDRCNN | 6.11 | 3.51 | 6.64 | 0.88 |
| 过曝 | LumiVid | 6.24 | 0.95 | 5.63 | 1.11 |
| 过曝 | 本文 | 6.56 | 0.79 | 6.59 | 0.20 |
| 欠曝 | SingleHDR | 7.96 | 1.65 | 6.09 | 1.96 |
| 欠曝 | LEDiff | 6.82 | 2.05 | 5.19 | 1.74 |
| 欠曝 | HDRCNN | 6.99 | 2.62 | 6.17 | 2.17 |
| 欠曝 | LumiVid | 7.66 | 1.51 | 7.91 | 0.62 |
| 欠曝 | 本文 | 7.87 | 0.58 | 8.91 | 0.19 |

本文在四种设置下 CVVDP 都是第一或第二（Stuttgart 欠曝略低于 SingleHDR，UBC 过曝略低于 HDRCNN），M-FID 在多数设置下最低。PU-PSNR 并非全胜，作者解释为大面积区域是生成补全的，属于失真与感知质量的权衡。时间稳定性指标 PU-TF 上，本文在四种设置中有三种是生成式方法里最好的。

其他实验：
- **用户研究**：16 名观察者在 HDR 显示器上按 ITU-R BT.500-13 SSCQE 协议打分（1–5 分）。本文过曝 3.24、欠曝 3.50，均显著高于 LEDiff、HDRCNN、LumiVid（Wilcoxon 检验 $$p < 0.005$$）。
- **消融**：去掉曝光感知 RoPE 后，自动曝光和过曝输入的 CVVDP、M-FID 明显变差；用经典融合替代 VMM，CVVDP 略升但 M-FID 一致变差；L1 换成 L2 主要损害欠曝输入，作者认为 L2 让模型偏向高曝光档。
- **融合器对比**：照搬 LEDiff 的潜空间融合在视频模型上无法收敛到可用结果（CVVDP 5.02）；像素空间 CNN 融合 DeepHDR 为 7.18；VMM 只有约 5K 参数，CVVDP 7.67、M-FID 0.40，均为最好。
- **应用**：接在文生视频模型后面形成完整的 HDR 生成流程；也能处理野外拍摄视频和电影片段（Big Buck Bunny、Sintel 等），没有明显闪烁。

## 亮点与局限

- 亮点：
  - 核心思路干净：把"HDR 不在 SDR 潜空间里"这个障碍，转成"生成多张 SDR"这个潜空间原生的任务，不需要重训 VAE，也不需要大规模 HDR 视频。
  - 只用不到 30 段 HDR 视频微调，就能泛化到野外视频和电影素材，说明视频模型确实学到了曝光相关的物理先验。
  - 曝光感知 RoPE 改动小（零初始化门控）且有消融支撑；VMM 极轻量。
- 局限（多为作者自述）：
  - 生成三档曝光使 token 数变为 4 倍，视频长度受限（固定 17 帧），计算开销大；尝试用 diffusion forcing 做长视频时误差会累积。
  - 固定 ±4 EV 三档对极高对比场景不够，会残留裁切；更宽或自适应间隔会引入色彩伪影。
  - 快速运动或镜头切换时，三档曝光之间的错位会导致光晕、重影；VAE 也会带来压缩伪影。
  - 训练用的 SDR 退化模拟不含局部色调映射、调色和压缩伪影，与真实片源有差距；输出是相对辐亮度，评测需要逐场景仿射对齐。
  - 量化评测的 SDR 输入都是从 HDR 合成的固定曝光数据，真实片源上只有定性结果和用户研究，泛化能力的量化证据有限。

## 延伸思考

- 这篇属于"把计算摄影问题改写成视频生成任务"的一类工作（如 Generative Photography 及其重对焦、去模糊、重打光等应用）。关键在于找到一个落在 SDR 潜空间里的中间表示，这个思路也可迁移到 RAW 重建、色域扩展等"目标域不在预训练分布内"的问题。
- 包围档数和间隔是固定的。能否根据输入内容自适应决定需要几档、间隔多大，同时避免作者观察到的色彩伪影，是直接的改进方向。
- 与 LumiVid、DiffHDR 这类"换编码空间"路线相比，本文在 VAE 往返保真度上占优，代价是 4 倍的序列长度。两条路线在长视频和高分辨率下的效率与质量取舍还值得系统比较。
- 作者提到可与自动曝光算法联合设计：如果相机知道后期有强生成先验来恢复 HDR，拍摄端的曝光策略可以重新考虑。
