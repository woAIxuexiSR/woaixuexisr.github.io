---
title: "Beyond Pixels: Visual Metaphor Transfer via Schema-Driven Agentic Reasoning"
authors:
  - "Yu Xu"
  - "Yuxin Zhang"
  - "Lin Gao"
  - "Oliver Deussen"
  - "Tong-Yee Lee"
  - "Fan Tang"
category: "Neural & Generative"
track: "Conference"
source: "arxiv"
institution:
  - "University of Chinese Academy of Sciences"
  - "University of Konstanz"
  - "National Cheng Kung University"
  - "University of Science and Technology Beijing"
tags:
  - "Visual Metaphor"
  - "Multi-Agent System"
  - "Conceptual Blending"
  - "Text-to-Image"
  - "Vision-Language Model"
links:
  paper: "https://doi.org/10.1145/3829340.3842174"
  project: "https://yuci-gpt.github.io/Beyond-Pixels/"
---
## 一句话总结

提出"视觉隐喻迁移"（Visual Metaphor Transfer, VMT）任务：从一张参考创意图中抽出隐喻的抽象逻辑，再把它套到用户指定的新主体上；做法是把认知语言学的概念整合理论落成一个 7 元组"Schema Grammar"，再用感知、迁移、生成、诊断四个 VLM/LLM 智能体组成带分层回溯的闭环流水线，无需训练。

## 研究背景

- 领域现状：文生图、图生图模型（FLUX、GPT-Image、Nano Banana Pro 等）在指令对齐和外观保持（风格、纹理、主体）上已经很强；视觉隐喻方向分成两条线，一条是用 MLLM 做隐喻理解（如 MetaCLUE），一条是从文字隐喻出发生成图像（如 I-spy-a-metaphor、Creative Blends）。
- 核心痛点：现有生成模型停留在像素层面的对齐，抓不住"隐喻背后的关系逻辑"；隐喻生成方法又依赖用户把隐喻用文字写清楚，没法从一张参考图里自动拆出可复用的创意，再迁移到别的产品或主体上。直接让模型"理解这张广告并迁移到新产品"，往往退化成物体替换或形状照抄。
- 本文 idea：借用 Fauconnier 与 Turner 的概念整合理论（Conceptual Blending Theory, CBT），把隐喻拆成"实体"和"领域无关的关系不变量"两部分。迁移时保持关系不变量不动，为新主体重新寻找合适的载体（carrier）和"违和点"，并用一个会追溯错误根源的诊断智能体闭环修正。

## 方法

**整体框架**：作者把 VMT 形式化为在 Schema Grammar 空间里的结构化搜索。感知智能体把参考图解析成参考 schema $$\mathrm{SG}_{\text{ref}}$$；迁移智能体在保持通用空间 $$G$$ 不变的前提下，为目标主体 $$S_{\text{tgt}}$$ 合成目标 schema $$\mathrm{SG}_{\text{tgt}}$$；生成智能体把它翻译成文生图提示词并出图；诊断智能体评估结果，并决定回退到提示词、组件还是抽象层面去修。整个系统是现成大模型的编排，不训练任何网络，作者自己也把它定位为系统贡献。

```mermaid
flowchart LR
  A["参考图 I_ref"] --> B["感知智能体<br/>VLM 抽取 SG_ref"]
  T["目标主体 S_tgt"] --> C
  B --> C["迁移智能体<br/>保持 G，选新载体与违和点"]
  C --> D["生成智能体<br/>LLM 写 T2I 提示词"]
  D --> E["T2I 模型出图 I_gen"]
  E --> F{"诊断智能体<br/>四维检查"}
  F -->|"提示词层"| D
  F -->|"组件层"| C
  F -->|"抽象层"| B
  F -->|"通过"| G2["输出 I_final"]
```

**关键设计**：

1. **Schema Grammar：把 CBT 变成可操作的 7 元组。** 隐喻表示为 $$\mathrm{SG}=\{S, C, A_S, A_{es}, G, V, I\}$$。$$S$$（主体）和 $$C$$（载体）对应 CBT 的两个输入空间；$$A_S$$ 是主体在原领域的固有属性，作为判断"违和"的基线；$$A_{es}$$ 是画面层面的表现属性（光照、情绪、构图），用来保留参考图的调性；$$G$$ 是主体与载体共享的领域无关关系（功能、结构、关系或情感上的）；$$V$$ 是违和点，即主体违反载体领域常规的地方，制造认知张力；$$I$$ 是由此产生的涌现含义。以胡萝卜汁广告为例：主体是胡萝卜汁，载体是新鲜胡萝卜，$$G$$ 是"产品像它的天然原料"，违和点是"包装饮料从土里长出来"，含义是"新鲜得像刚拔出来"。迁移到毛巾时，$$G$$ 不变，载体换成棉花，含义变成"纯净得像直接长在棉花上"。任务目标写成 $$\mathcal{M}(\mathrm{SG}_{\text{ref}}, S_{\text{tgt}}) \rightarrow \mathrm{SG}_{\text{tgt}}$$，约束 $$G_{\text{tgt}} \equiv G_{\text{ref}}$$。

2. **感知与迁移分离。** 感知智能体只看参考图，用链式思维按 $$S/C \rightarrow A_S \rightarrow A_{es} \rightarrow G \rightarrow V \rightarrow I$$ 的顺序抽取，不考虑目标。迁移智能体再按 $$G \rightarrow A_S^{\text{tgt}} \rightarrow C_{\text{tgt}} \rightarrow V_{\text{tgt}} \rightarrow I_{\text{tgt}}$$ 推理：先理解关系不变量的性质，再刻画新主体的属性和功能角色，然后搜索共享同一 $$G$$ 的跨领域载体，按参考图的违和逻辑重新设计违和点。这样分离是为了避免直接复用参考 schema 时残留参考图的碎片（例如把"切片"几何原样带到新产品上）。

3. **生成智能体。** LLM 把 $$\mathrm{SG}_{\text{tgt}}$$ 转成提示词 $$P$$：用 $$C_{\text{tgt}}$$ 决定场景布局，用 $$V_{\text{tgt}}$$ 表达概念张力，用 $$I_{\text{tgt}}$$ 和 $$A_{es}^{\text{tgt}}$$ 控制风格与氛围，再交给预训练文生图模型出图。

4. **带分层回溯的诊断智能体。** VLM 从四个维度检查生成图：主体是否可辨认、违和点是否清楚呈现、关系 $$G$$ 是否被看出来、含义是否对齐且没有负面或冒犯性联想（兼做安全检查）。它不打分，而是给出问题描述并把失败归到三个层级：概念结构没问题但视觉细节不到位，就改提示词重画；领域差距太大导致画面难以辨认，就回到迁移智能体换载体或改违和点；组件层反复失败超过阈值 $$\tau$$，说明 $$G$$ 的抽象层级抽错了，回到参考 schema 重新抽取。实现中 $$\tau = 5$$。

实现上全流程用 Gemini-3-pro 做 VLM/LLM，Banana-pro（Nano Banana Pro）出图。在 126 个样本上，各智能体平均调用次数为感知 1.14、迁移 1.25、生成 2.19、诊断 2.19，单样本平均耗时 4 分 11 秒、约 8.3k token。作者还用 Qwen / Qwen-VL + FLUX 的开源组合复跑，绝对分数略降，但相对优势仍在（数字在补充材料中）。

## 实验结果

数据集是作者从网上收集的 126 个视觉隐喻，包括产品广告 32、表情包 33、电影海报 15、漫画 10、其他创意作品 36。对比 BAGEL、Midjourney、GPT-Image、Banana-pro，以及加了"先从参考图抽文字隐喻"前置步骤的 I-spy-a-metaphor。评测用三个外部 VLM（Gemini-3-pro、GPT-5.2、Claude-Sonnet-4.5）按 10 分制打三项分：隐喻一致性 MC、类比恰当性 AA、概念融合 CI；另用基于 SigLIP 的美学预测器给出 Aes.。下表取 Gemini-3-pro 评委的分数和美学分，含主要基线与消融（GPT-5.2、Claude 两位评委的排序趋势一致）：

| 方法 | MC↑ | AA↑ | CI↑ | Aes.↑ |
|------|-----|-----|-----|-------|
| BAGEL | 5.17 | 4.55 | 5.05 | 4.77 |
| Midjourney | 5.33 | 5.57 | 6.09 | 5.22 |
| GPT-Image | 8.08 | 7.59 | 7.47 | 5.63 |
| Banana-pro | 8.75 | 7.68 | 7.33 | 5.57 |
| I-spy-a-metaphor | 8.86 | 8.02 | 7.49 | 5.48 |
| Direct Prompt | 8.79 | 8.03 | 7.63 | 5.59 |
| Strong Prompt（一次性 CBT 提示） | 9.02 | 8.13 | 7.68 | 5.61 |
| w/o CBT | 8.91 | 8.09 | 7.58 | 5.61 |
| w/o Transfer Agent | 8.97 | 8.11 | 7.47 | 5.44 |
| w/o Diagnostic Agent | 9.14 | 8.47 | 8.33 | 5.63 |
| 本文 | **9.31** | **8.97** | **8.76** | **5.68** |

其他结果：

- 人类评测有 100 名参与者，用 5 分 Likert 量表打五个维度。本文在隐喻巧妙度 MI 上得 4.61，违和点恰当性 VA 4.49，视觉融合 VI 4.77，整体画质 VQ 4.79，均为最高。在 GSB 两两偏好对比中，本文相对 GPT-Image、Banana-pro、Midjourney、BAGEL 被评为更好的比例分别为 64.44%、67.11%、72.89%、76.22%，被评为更差的比例均低于 10%。
- 消融的人类评测里，Direct Prompt 在 MI（2.75）和 VA（2.96）上最低；Strong Prompt 和 w/o CBT 在这两项上停在 3.7 左右；最强的消融 w/o Diag. 与完整模型的差距主要在 MI（+0.51）和 VA（+0.53）。作者据此认为，收益来自 schema 驱动的推理和闭环诊断，而非提示词写得更强或画质更好。
- 泛化性方面，作者用 Gemini 和 GPT 两种推理骨干，配 Banana-pro、GPT-Image、FLUX 三种出图模型做定性对比。不同出图模型下隐喻结构保持一致；不同 LLM 会给出不同的叙事诠释，例如同一个"保护森林"隐喻，Gemini 理解为"树报复人类"，GPT 理解为"树展示战利品"的讽刺。
- 失败案例主要来自认知负担过重和象征过于晦涩，例如"用杀虫剂对付蜘蛛侠"迁移成"用创可贴对付阿喀琉斯之踵"。

## 亮点与局限

- 亮点：
  - 任务定义新颖：迁移的对象从外观换成了"创意逻辑"，和主体定制、风格迁移区分开。
  - Schema Grammar 把认知理论落成可执行的中间表示，每个分量都有明确作用；消融里去掉 CBT 词汇或去掉迁移阶段都会掉分，支持这种分解是有效的。
  - 诊断智能体按层级归因失败，而不是只重画，思路可以迁移到其他多智能体生成系统。
  - 用三家不同厂商的 VLM 当评委，并做了 100 人的人类评测，结论相对可信。
- 局限：
  - 主评测依赖 VLM 打分。流水线内部用的也是 Gemini-3-pro，评委里同样有 Gemini-3-pro，虽然作者说两者是独立调用，自家偏好的风险仍不能完全排除。
  - 各方法之间的分数差距不大。例如 Strong Prompt 在 Gemini 评委下 MC 为 9.02，本文为 9.31；美学分整体都在 5.4 到 5.7 之间，提升有限。
  - 数据集只有 126 个样本，且是作者自行收集，没有公开的标准基准。
  - 依赖商用闭源大模型，单样本约 4 分钟，交互式创作场景下偏慢。
  - 失败案例显示，对需要深厚文化背景的晦涩隐喻，系统容易给出难以理解的结果。

## 延伸思考

- Schema Grammar 和 Gentner 的结构映射理论（Structure-Mapping Engine）一脉相承。能否把它从单张图扩展到视频广告或多格漫画，处理随时间展开的隐喻？
- 诊断智能体目前给的是定性描述。如果把它的判断蒸馏成可学习的奖励模型，就有可能直接微调生成模型，减少每张图的多轮调用。
- 迁移智能体选载体本质上是在常识知识里做检索。接入显式知识图谱或检索增强，也许能缓解"象征过于晦涩"的失败模式，同时让载体选择更可控、可解释。
- 隐喻的"恰当性"高度依赖文化语境，值得追问：这套框架面对不同文化的受众时，是否需要把文化背景作为额外条件输入？
