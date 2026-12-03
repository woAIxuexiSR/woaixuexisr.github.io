---
title: "AuraLuxMuse: Adaptive Fusion Modeling for Aesthetic Stage Lighting Design with Music and Expert Guidance"
authors:
  - "Junyu Deng"
  - "Jiale Cao"
  - "Mengtian Li"
  - "Zhongxia Ji"
  - "Ruhua Chen"
  - "Yiyi He"
  - "Guangnan Ye"
  - "Zuo Hu"
category: "HCI & XR"
track: "Conference"
source: "arxiv"
institution:
  - "Fudan University"
  - "Shanghai University"
  - "Shanghai Theatre Academy"
  - "Nanjing University of the Arts"
tags:
  - "Stage Lighting"
  - "Music-Driven Design"
  - "Contrastive Learning"
  - "Mixture of Experts"
  - "Cross-Modal Retrieval"
  - "Dataset"
links:
  paper: "https://doi.org/10.1145/3829340.3842259"
---

## 一句话总结

把音乐和专业灯光 cue 序列对比学习到同一个嵌入空间，再用偏好条件化的混合专家调节检索、用密度预测器决定要取多少条 cue，最后把检索到的灯具指令重定向到目标舞台并下发到灯控台，从音乐直接得到可编辑、可上台执行的舞台灯光方案；同时发布首个音乐—专业灯光配对数据集 Musilux。

## 研究背景

- 领域现状：音乐驱动的生成已在舞蹈动作、音乐生成视频等方向有不少工作；灯光方面的图形学研究主要是交互式灯光设计、物理仿真、室内/建筑照明优化与图像重打光，通常需要设计师指定目标或手动控制。
- 核心痛点：传统舞台灯光设计要设计师人工拆解乐句、找转折、抽节奏，再逐个编程灯具、对齐时间码、录入灯控台，耗时费力、cue 难以复用、跨演出质量不稳定。已有机器学习方法多只控制位置、强度等基础属性，忽略颜色、风格、节奏等表达维度。作者归纳出三个难点：缺乏灯光参数的结构化表示、音乐—灯光的跨模态对齐与个性化困难、缺少兼顾客观与主观的评价指标。
- 本文 idea：不做无约束的端到端生成，而是把灯光设计建模为"偏好条件化的跨模态检索 + 适配"：从专家编写、本身就能在灯控台上合法执行的 cue 语料库里，按音乐语义和设计师偏好检索 cue，再重定向到新舞台。

## 方法

整体框架：输入一段音乐和可选的四维偏好向量 $$s=[s_c,s_b,s_z,s_r]$$（颜色、亮度、区域、节奏），输出一组可编辑的 Cue Sequence 与 Timecode，而不是渲染像素。LAMP 负责音乐与灯光的跨模态对齐，PAMoE 把偏好注入灯光表示，Metadata Predictor 估计该时间窗内需要的灯光事件数 $$K$$，检索器按余弦相似度取 top-$$K$$ 条 cue 序列，再经冲突检查与舞台 patching 后下发到灯控台。

```mermaid
flowchart LR
  A["音乐片段"] --> B["Music Encoder<br/>VGGish + MLP"]
  P["偏好向量 s<br/>Color/Brightness/Zone/Rhythm"] --> D["PAMoE<br/>4 个专家 + 双门控"]
  C["Cue 语料库"] --> E["Cue Sequence Encoder<br/>Transformer"] --> D
  A --> F["Metadata Predictor<br/>非因果 TCN 估计 K"]
  B --> G["余弦相似度检索 top-K"]
  D --> G
  F --> G
  G --> H["冲突检查 + Kuhn–Munkres 舞台重定向"]
  H --> I["Cue + Timecode 下发灯控台"]
```

关键设计：

1. **灯光的结构化表示**。参照工业灯控系统，把舞台灯光拆为 Cue Sequence 和 Timecode：Cue Sequence 由多个 Cue 组成，每个 Cue 含若干 CueData 单元，记录单台灯具的强度、颜色、pan/tilt、gobo 等参数；Timecode 指定每个 Cue Sequence 的触发时刻。目标是生成 $$L=\{(T_i, CS_i)\}_{i=1}^{N}$$，其中 $$T_i$$ 是触发时间码，$$CS_i$$ 是从语料库检索到的 cue 参数。

2. **LAMP（Lighting-Aligned Music Pretraining）**。只用灯具处于活动状态的帧，把时间上对齐的音乐窗口和 cue 片段分别编码为 $$M_i$$、$$L_j$$，在共享空间里做 CLIP 式对比学习。与标准 InfoNCE 不同，它允许多个加权正样本：原始配对为强正样本（权重 1），同一首音乐、同一风格但不同时刻的片段为软正样本（权重 0.3），损失为 $$\mathcal{L}=-\frac{1}{N}\sum_i \log \frac{\sum_{p\in P(i)} w_{i,p}\exp(\mathrm{sim}(M_i,L_p)/\tau)}{\sum_j \exp(\mathrm{sim}(M_i,L_j)/\tau)}$$，温度 $$\tau=0.07$$。这样做是因为同一段音乐可以有多种合理的灯光设计，硬一对一配对太严。音乐编码器用 VGGish + MLP，灯光编码器用 4 头注意力的 Transformer，均由消融选出。

3. **Metadata Predictor：用密度回归估计灯光事件数**。灯光变化的频率与节奏相关，逐帧的事件标签又极其稀疏。作者借鉴人群计数的密度图思路，用带空洞卷积、对称 padding 的非因果 TCN 对长度 $$W=64$$ 帧的音乐窗口输出非负密度 $$\boldsymbol{\lambda}_s=\mathrm{Softplus}(\mathrm{TCN}_\phi(M_{s:s+W-1}))$$，求和取整得到事件数 $$K_s$$。Softplus 保证非负，窗口级监督把稀疏标签变成平滑信号，训练更稳定。

4. **PAMoE（Preference-Adaptive Mixture of Experts）与舞台重定向**。PAMoE 是四个结构对称 MLP 专家的稠密软混合，每个序列都过全部专家。偏好的四个序数值各映射为 32 维嵌入，拼成 128 维 $$\phi(s)$$；灯光门控对序列均值池化后给出 $$\alpha_L$$，偏好门控给出 $$\alpha_s$$，用可学习系数混合为 $$\alpha=\beta\alpha_L+(1-\beta)\alpha_s$$，输出 $$\hat{L}_t=\sum_{k=1}^{4}\alpha_k E_k(L_t)$$。专家并未硬绑定到某个风格维度，与 Color/Brightness/Zone/Rhythm 的对应关系是训练后分析出来的。检索到的 cue 再经 patching：把灯具坐标归一化，用空间距离与硬件能力不匹配构造代价矩阵，作为线性指派问题用 Kuhn–Munkres 算法求解，把指令映射到目标舞台最合适的灯具上，并消解同一灯具属性在同一执行窗内被多条指令赋不同值的冲突。

**数据集 Musilux**：与舞台灯光设计机构合作采集，共 187 分 22 秒音乐、8 万多条灯光指令，覆盖 Concert（4,666 秒，含 Pop/Rock/Dance/Rap/Electronic）、Drama（3,307 秒）、Entertainment（3,269 秒）三类场景和 13 个舞台。音频经 STFT 转 Mel 谱后与时间戳化的 cue 做帧级对齐，最终构成 84,854 条的 Cue Sequence 语料库，涵盖 325 种灯具行为。

## 实验结果

主实验是与人工设计灯光的对比：40 名专家（85% 为灯光设计教师、15% 为有实践经验的学生）和 40 名普通观众对随机化、匿名的完整演出视频按 5 分 Likert 量表打分。主观指标 EGSS 是专家分与非专家分的凸组合 $$\mathrm{EGSS}=\lambda S_{exp}+(1-\lambda)S_{non}$$，取 $$\lambda=0.7$$。FID 在灯光编码器特征空间里衡量与参考 cue 的分布差异，作者明确说它只是诊断量，不代表审美质量。

| 场景 | 来源 | 专家分↑ | 非专家分 | EGSS↑ |
|------|------|---------|----------|-------|
| Concert | 人工 | 2.58 | 4.31 | 3.09 |
| Concert | AuraLuxMuse | 3.65 | 3.69 | 3.66 |
| Drama | 人工 | 3.08 | 4.03 | 3.36 |
| Drama | AuraLuxMuse | 2.71 | 3.27 | 2.88 |
| Entertainment | 人工 | 2.46 | 3.31 | 2.71 |
| Entertainment | AuraLuxMuse | 3.21 | 3.39 | 3.26 |
| 平均 | 人工 | 2.71 | 3.88 | 3.05 |
| 平均 | AuraLuxMuse | 3.19 | 3.45 | 3.27 |

显著性检验显示：专家在 Concert（+1.075，p=0.00071）和 Entertainment（+0.748，p=0.025）上更偏好 AuraLuxMuse；Drama 差异不显著（−0.366，p=0.260）；专家跨场景平均为正但不显著（+0.486，p=0.079）。非专家整体反而更偏好人工设计（−0.431，p=0.0049）。所以结论是"在评测场景中与人工设计有竞争力、且依场景而定"，而不是全面超越。

其余实验：与随机、按位置、按频率、最近邻、基于规则等检索策略相比，相似度检索的 FID 最低（4.89）、Precision@5 为 0.17（其余 0.06–0.08）、mAP 0.10、EGSS 3.27（其余 1.98–2.81）。在训练集未包含的 Funk、Disco、Jazz、Country、Folk、Classical 测试风格上，EGSS 在 2.70–3.51 之间。单次推理平均 7.65 ± 0.98 秒；整套训练在一张 RTX 4090 上约 1–1.5 小时。作者还在 GrandMA2 + MA3D 虚拟环境和真实灯控台、舞台上做了验证。补充材料中的消融比较了编码器骨干、对比学习与生成式（BART、T5 等）基线，作者称检索方案优于测试的序列到序列生成基线，理由是灯光参数的微小扰动就可能导致效果大变，端到端模型难以满足这些约束。

## 亮点与局限

- 亮点：
  - 把舞台灯光这一少有人做的模态形式化为 Cue Sequence + Timecode 的可学习表示，并发布首个音乐—专业灯光配对数据集；
  - 选择检索 + 适配而非无约束生成，输出天然是专家编写、灯控台可执行、设计师可编辑的 cue，工程上更可落地；
  - 带软正样本的多正例对比损失、借鉴人群计数的事件密度估计、用指派问题做跨舞台重定向，几个设计都贴合具体问题；
  - 评测诚实：明确说明 FID 的局限，报告显著性检验，并承认 Drama 场景和非专家评价不占优。

- 局限：
  - 只能从固定语料库检索，无法创造语料库里没有的灯具行为或艺术结构；
  - 律动不明显的音乐、没有音频时间信号的纯剧本素材、风格快速变化的作品仍然困难；
  - 验证/测试集规模有限，不足以证明对所有曲风的泛化；输出画面有时过亮或发白；
  - 追光、叙事焦点切换等高层演出决策仍需人工编排和最终把关；
  - 评测者以灯光设计教师为主，且非专家更偏好人工设计，"专家偏好"能否代表真实观众体验值得存疑。

## 延伸思考

这篇工作和 RAG 的思路一脉相承：在约束很强、参数敏感的领域，从合法样本库里检索再适配，比直接生成更可靠，对其它"可执行指令"类模态（如烟火编排、机械舞美、建筑照明控制）可能同样适用。值得追问的是：检索粒度是整条 cue 序列，多条 top-$$K$$ 序列分别负责舞台不同空间区域，这种"互补"是语料本身带来的还是检索时显式保证的？偏好向量只有四个序数维度，能否扩展到文本描述（如"压抑、冷色、逐渐爆发"），用类似 CLAP 的语言—灯光对齐来驱动？另外，Drama 场景表现较弱，说明叙事驱动的灯光不能只靠音频，引入剧本或表演者位置等信息是自然的下一步。若能在检索结果之上加一层可微的参数微调或生成式补全，或许能缓解"只能复用已有行为"的限制。
