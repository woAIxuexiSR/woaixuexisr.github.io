---
title: "Mutual Forcing: Dual-Mode Self-Evolution for Fast Autoregressive Audio-Video Character Generation"
authors:
  - "Yupeng Zhou"
  - "Lianghua Huang"
  - "Zhi-Fan Wu"
  - "Jiabao Wang"
  - "Yupeng Shi"
  - "Biao Jiang"
  - "Daquan Zhou"
  - "Yu Liu"
  - "Ming-Ming Cheng"
  - "Qibin Hou"
category: "Neural & Generative"
track: "Conference"
source: "arxiv"
institution:
  - "Nankai University"
  - "Alibaba Group"
  - "Peking University"
tags:
  - "Audio-Video Generation"
  - "Autoregressive Generation"
  - "Diffusion Model"
  - "Flow Matching"
  - "Self-Distillation"
  - "Talking Head"
links:
  paper: "https://doi.org/10.1145/3829340.3842196"
---
## 一句话总结

Mutual Forcing 直接训练一个原生因果（逐帧自回归）的 14B 音视频联合扩散模型，让同一套权重同时具备"多步"和"少步"两种模式：多步模式在少步模式生成的历史上做 flow matching 训练，少步模式再从多步模式自蒸馏。这样不需要外部双向教师，用 4~8 次网络前向就能生成长时音画同步的人物说话视频，单卡 480×768 分辨率可达 12 FPS。

## 研究背景

- 领域现状：视频生成大多是单模态条件生成（文生视频、图生视频、音频驱动视频）。原生的音视频联合生成刚起步，同期工作（Ovi、Universe-1、JoVA 等）多数用 50 步左右的双向扩散一次性生成固定长度（如 5 秒）的片段。
- 核心痛点：其一，从零训练音视频联合模型要同时满足"忠于文本"和"音画精确同步"两个强耦合目标，早期训练信号不稳、收敛慢。其二，流式长时生成要求少步采样，还要克服暴露偏差：训练时看到的是真实历史，推理时看到的是自己生成的历史，误差会逐帧累积。现有的 Self-Forcing、CausVid 等流程先训双向模型，再经 ODE 数据生成、ODE 预训练、因果 DMD 多个蒸馏阶段转成因果学生模型，需要额外的固定时长双向教师，学生上限受教师限制，大模型下维护教师和学生两套网络的训练开销也很大。
- 本文 idea：先分别预训练音频、视频单模态分支，再耦合成联合模型。然后直接从原生因果模型出发，用一个权重共享的双模式模型同时承担"教师"和"学生"：少步模式生成训练用的历史上下文，解决训练和推理不一致；多步模式在真实数据上学习，并作为少步模式的蒸馏教师。两个目标通过共享参数互相促进，作者称之为"自我进化"。

## 方法

**整体框架**：模型是两个结构相同的 7B Transformer 分支（音频、视频各一个），用各自的 VAE 编码到潜空间，文本编码器为 Qwen2.5-VL 8B。三种 token 在同一个自注意力里交互，按逐帧 chunk 做因果自回归生成 $$p_\theta(C_k \mid c, C_{<k})$$。训练分三步：单模态预训练，teacher forcing 联合训练，最后做 Mutual Forcing 微调。

```mermaid
flowchart LR
  A["音频分支预训练 (Emilia)"] --> C["耦合自注意力<br/>teacher forcing 联合训练"]
  B["视频分支预训练 (Panda70M / InternVid)"] --> C
  C --> D["Mutual Forcing 微调"]
  D --> E["Few 模式 rollout<br/>生成历史 KV-Cache"]
  E --> F["Multi 模式在生成历史上<br/>做 flow matching"]
  F --> G["Multi 模式 stop-grad 作教师<br/>蒸馏 Few 模式 (DMD + ShortCut)"]
  G --> E
  G --> H["4/8 NFE 流式推理"]
```

**关键设计**：

1. **双分支联合架构与 3D RoPE**。音频和视频分支结构完全一致，单独预训练后合并，不另加跨模态 adapter，只把两路的自注意力耦合起来，让音频、视频、文本 token 在同一次注意力里互相看到。位置编码采用时间、高度、宽度三维分解的 3D RoPE：音频和文本的高、宽坐标置 0，时间坐标按音频、视频、文本各自的真实时间戳计算，从位置编码层面保证跨模态时间对齐。先分后合的两阶段训练绕开了从零联合训练时两个目标互相拉扯的优化难题。

2. **权重共享的双模式模型**。基于 flow matching，把每一步流式预测看成条件 ODE $$\frac{dx_t}{dt} = v_\theta(x_t, t \mid c)$$。Multi 模式输入 $$(x_t, t, c)$$，输出瞬时速度；Few 模式额外输入终点 $$t_2$$，预测区间平均速度 $$\frac{1}{t_2 - t_1}\int_{t_1}^{t_2} v_\theta(x_t, t \mid c)\, dt$$，从而一步跨越一大段扩散时间：$$x_{t_2} \approx x_{t_1} + (t_2 - t_1) M_\theta(x_{t_1}, t_1, t_2, c; \text{Few})$$。两种模式共享整个主干，只在时间条件上不同：新增一个零初始化的时间嵌入模块，Few 模式用"原嵌入 + 新嵌入"，Multi 模式只用原嵌入，所以初始化时完全保留预训练的多步能力。

3. **两个耦合的训练目标**。
   - Multi 目标（训练和推理一致）：对第 $$k$$ 个流式步，先用同一个模型的 Few 模式（4 或 8 NFE）自回归 rollout 出历史 $$h_k$$。历史及其缓存与计算图断开，只作为条件，然后在真实目标帧上做标准 flow matching 回归 $$\mathcal{L}_{\text{Multi}} = \mathbb{E}_{k,t}\lVert M_\theta(x_t, t, h_k; \text{Multi}) - u_t \rVert_2^2$$。这样模型在训练时就面对自己生成的历史，缓解暴露偏差；监督来自真实配对数据，因此不受固定教师的上限限制。
   - Few 目标（自蒸馏）：以 stop-gradient 的 Multi 模式轨迹为目标训练 Few 模式。作者观察到 ShortCut 式目标稳定但在 4 步时质量下降，DMD 式目标少步效果好但在大规模音视频模型上不稳定，于是取混合损失 $$\mathcal{L}_{\text{Few}} = \lambda \mathcal{L}^{\text{DMD}}_{\text{Few}} + (1-\lambda)\mathcal{L}^{\text{SC}}_{\text{Few}}$$，主实验 $$\lambda = 1/3$$。DMD 的教师就是模型自己的 Multi 模式，不需要外部教师网络。

4. **梯度合并**。两个目标分别反向传播，把 $$\mathcal{L}_{\text{Few}}$$ 的梯度缩放到与 $$\mathcal{L}_{\text{Multi}}$$ 梯度同范数后再相加更新。Multi 目标靠真实数据持续提升共享参数，Few 模式随之变好；更好的 Few 模式又给 Multi 训练提供更接近推理分布的历史，形成正反馈。由于监督只针对当前目标 chunk，训练序列长度可以灵活设置（1.5~10 秒片段），不必像 Self-Forcing 那样固定 5 秒。

## 实验结果

训练数据：音频分支用 Emilia，视频分支用 Panda70M 和 InternVid；联合训练聚焦以人物为中心的片段（Seamless、SpeakerVid-5M，以及经人脸检测和 SyncNet 同步过滤的 InternVid/Panda70M 子集）。训练分辨率 192×384，评测用 50 条覆盖多人、快速运动、镜头运动、非语音声音等场景的 prompt。

主实验与音频驱动和音视频联合生成基线对比（节选部分指标；NFE 为去噪网络前向次数，带 CFG 时每步计两次）：

| 方法 | NFE | 自回归 | LSE-C↑ | WER↓ | FD↓ | PQ↑ | MS↑ | AS↑ | ID↑ |
|------|-----|--------|--------|------|-----|-----|-----|-----|-----|
| Wan-S2V（音频驱动） | 100 | ✗ | 5.20 | – | – | – | 0.54 | 0.40 | 0.85 |
| Universe-1 | 100 | ✗ | 6.01 | 0.26 | 0.48 | 4.06 | 0.38 | 0.41 | 0.85 |
| Ovi | 100 | ✗ | 6.19 | 0.17 | 0.77 | 5.61 | 0.55 | 0.42 | 0.88 |
| Mutual Forcing | 4 | ✓ | 5.26 | 0.23 | 0.28 | 6.44 | 0.59 | 0.45 | 0.84 |
| Mutual Forcing | 8 | ✓ | 6.35 | 0.11 | 0.38 | 6.83 | 0.37 | 0.47 | 0.88 |

8 NFE 版本的音画同步（LSE-C）、语音准确度（WER）和音频美学指标都优于 100 NFE 的 Ovi 和 Universe-1。4 NFE 版本的同步度明显下降，但 FD 和运动分数更好。

其他实验：

- **消融**：只用真实历史训练（不做 Mutual Forcing）时 CE/CU/AS/ID 为 5.36/6.13/0.45/0.79。用昂贵的多步 rollout 构造历史提升到 5.74/6.40/0.45/0.85。完整方法用少步历史得到 5.70/6.42/0.46/0.85，效果相当，rollout 成本降低 12.5~25 倍。
- **长视频外推**：所有方法只在不超过 10 秒的视频上训练，测试生成 25 秒。作者自己实现的三个流式蒸馏基线（DMD、ShortCut、Self-Forcing，均用因果教师）随时间明显退化，例如 DMD 的 ID 从 0.79 降到 0.47。Mutual Forcing 在 15~25 秒窗口的 CE/CU/AS/ID 仍为 5.41/6.38/0.46/0.85，基本不衰减。
- **注意力分析**：权重共享时，Few 和 Multi 两种模式各层注意力图的相似度超过 97%。相比 teacher forcing 模型，Mutual Forcing 在时间维上的注意力分配更均衡，不过度依赖少数历史帧，作者认为这是长时退化减轻的原因。
- **人工评测**：盲测中对 Ovi 在视觉、音频对齐、整体质量三项的胜率为 57%/67%/61%，对 Universe-1 为 92%/93%/93%，每个维度每条 prompt 约 7 名评分者。
- **速度**：同型号 80GB GPU 上，Universe-1 用 4 卡为 0.6 FPS，Ovi 用 8 卡为 1.3 FPS。Mutual Forcing 单卡在 192×336 下 30 FPS（实时），480×768 下 12 FPS，704×1280 下 3.5 FPS。

## 亮点与局限

- 亮点：
  - 用一套共享权重把"少步学生"和"多步教师"合二为一，省掉了 Self-Forcing / CausVid 流程中的双向教师和多阶段蒸馏，对 14B 量级模型来说训练开销的节省很实际。
  - Multi 模式始终用真实配对数据监督，模型可以超越初始能力持续提升，而不是被固定教师封顶。
  - 用少步 rollout 代替多步 rollout 构造历史，以 1/12.5~1/25 的成本取得相当效果，让"在自生成历史上训练"在大模型上变得可行。
  - 长时外推结果有说服力：10 秒内训练，25 秒生成质量基本不衰减。
- 局限：
  - 作者承认训练数据多样性有限，复杂第一人称动作和多人交互仍会出现物体外观、运动或物理交互不一致。高分辨率实时生成也尚未做到（704×1280 只有 3.5 FPS）。
  - 4 NFE 与 8 NFE 两个版本在指标上各有取舍（4 NFE 的 LSE-C 和 WER 明显更差，8 NFE 的运动分数偏低），正文没有深入分析这种波动。
  - 长视频对比的基线是作者自行实现的流式蒸馏版本，不是已发表系统的官方结果；与 Ovi/Universe-1 的比较中分辨率、GPU 数量等设置也不完全一致，速度数字更适合看量级。
  - DMD 和 ShortCut 损失的具体定义及 $$\lambda$$ 敏感性分析放在补充材料，正文无法完整复现细节。
  - 评测集只有 50 条 prompt，人工评测每项约 7 人，统计规模偏小。

## 延伸思考

- Few 模式预测"区间平均速度"的思路与 ShortCut、MeanFlow 一类一步/少步生成方法相通。双模式共享权重的做法可以看作把 consistency/shortcut 训练嵌入自回归流式训练，未来或可推广到纯视频世界模型、交互式游戏生成等同样需要长时稳定的流式场景。
- "用模型自己的快速推理生成训练上下文"是一种低成本的暴露偏差缓解手段，值得追问它在更长的时间尺度（分钟级）是否仍有效，以及是否需要配合作者提到的上下文压缩。
- 逐帧 chunk 加时间戳 ASR token 的流式文本控制，为实时数字人、虚拟主播等应用提供了细粒度控制接口。随之而来的身份和声音滥用风险，作者在伦理部分也做了提示。
