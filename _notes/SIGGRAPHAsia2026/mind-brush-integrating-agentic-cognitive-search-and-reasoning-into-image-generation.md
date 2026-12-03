---
title: "Mind-Brush: Integrating Agentic Cognitive Search and Reasoning into Image Generation"
authors:
  - "Jun He"
  - "Junyan Ye"
  - "Zilong Huang"
  - "Dongzhi Jiang"
  - "Chenjue Zhang"
  - "Leqi Zhu"
  - "Renrui Zhang"
  - "Xiang Zhang"
  - "Weijia Li"
category: "Neural & Generative"
track: "Conference"
source: "arxiv"
institution:
  - "Sun Yat-sen University"
  - "Tsinghua University"
  - "Shanghai Artificial Intelligence Laboratory"
  - "The Chinese University of Hong Kong"
tags:
  - "Text-to-Image"
  - "LLM Agent"
  - "Retrieval-Augmented Generation"
  - "Chain-of-Thought Reasoning"
  - "Benchmark"
links:
  paper: "https://doi.org/10.1145/3829340.3842241"
  code: "https://github.com/PicoTrex/Mind-Brush"
---

## 一句话总结
Mind-Brush 是一个免训练的多智能体图像生成框架：先分析用户意图找出模型"不知道"的部分，再按需调用联网搜索和链式推理补齐知识，最后整合成一条主提示词交给 Qwen-Image 等生成器作图；作者同时提出 Mind-Bench 基准（500 个样本），专门考察需要实时知识和复杂推理的生成任务。

## 研究背景
- 领域现状：文生图模型的画质已经很高，但大多数仍是"静态的文本到像素解码器"，只能照字面把指令画出来。GPT-Image、Bagel 这类理解-生成统一模型（UMM）开始能理解意图、调用世界知识，Nano Banana Pro、FLUX-2 Max 等闭源模型也已具备搜索和推理能力。
- 核心痛点：①模型知识停留在预训练截止日期，画不出新闻事件、新 IP 角色、实时天气等分布外（OOD）概念；②单个模型难以完成数学、地理等需要多步推理的任务；③已有的图像生成智能体（T2I-Copilot、PromptSculptor、Think-Then-Generate 等）主要做提示词扩写，没有外部工具，推理只靠内部知识；检索类方法（World-to-Image、IA-T2I）只把检索图当浅层视觉提示，没有和推理结合；④现有基准（GenEval、WISE、RISEBench）主要考察内部参数化知识，缺少考察主动检索和多模态推理的评测。开源社区缺少能联网、能推理、能规划的生成系统。
- 本文 idea：模仿人类画师"思考-调研-创作"（Think-Research-Create）的流程，把生成拆成意图分析、搜索取证、逻辑推理、概念整合、条件生成几个智能体步骤，由规划器根据"认知缺口"动态决定走哪些分支。

## 方法
**整体框架**：作者把推理过程形式化为分层序列决策过程 $$\mathcal{M} = \langle S, A, \pi, E \rangle$$。状态 $$s_t = \{I, I_{img}, E_t\}$$ 包含用户指令 $$I$$、可选参考图 $$I_{img}$$ 和不断累积的证据缓冲区 $$E_t$$。意图分析智能体充当高层策略，先找出认知缺口 $$Q_{gap}$$，再把执行路由到搜索分支、推理分支或两者组合；证据汇总后由概念审查智能体改写成主提示词 $$P_{master}$$，再交给生成智能体输出图像。整个框架不训练任何模型，所有智能体的 MLLM 默认都用 GPT-5.1。

```mermaid
flowchart LR
  U["用户指令 + 可选图像"] --> IA["意图分析：5W1H 拆解<br/>检测认知缺口 Q_gap"]
  IA -->|事实/OOD 缺口| S["认知搜索：文本检索<br/>→ 校准图像查询 → 检索参考图"]
  IA -->|逻辑缺口| R["CoT 知识推理"]
  S --> R
  S --> CR["概念审查：过滤噪声<br/>改写为主提示词"]
  R --> CR
  CR --> G["生成/编辑：Qwen-Image<br/>或 Qwen-Image-Edit"]
  G --> O["输出图像"]
```

**关键设计**：

1. **认知缺口检测**。意图分析智能体按 5W1H（What、When、Where、Why、Who、How）把文本指令和输入图像映射到结构化语义空间，判断哪些实体或逻辑依赖超出了模型的内部知识，需要外部验证。这些信息被写成一组原子问题 $$Q_{gap}$$。之所以要先做这一步，是为了让后续计算量与任务难度匹配：简单请求不必搜索，事实型缺口走搜索，逻辑型缺口走推理，系统并不按固定流程执行。

2. **外部知识锚定（搜索分支）**。针对 OOD 实体和动态事件，认知搜索智能体先由关键词生成器给出文本查询 $$Q_{txt}$$ 和初始图像查询 $$Q_{img}$$。拿到文本文档 $$T_{ref}$$ 后做双重更新：把检索到的概念注入指令得到 $$I' = \text{Inject}(I, T_{ref})$$，同时用文本事实校准图像查询 $$Q'_{img} = \text{Calibrate}(Q_{img}, T_{ref})$$，再用校准后的查询检索参考图 $$I_{ref}$$。先文本、后图像的两阶段顺序，是为了让检索到的参考图与已核实的事实一致，而不是凭模糊的原始描述去搜图。实现上用 Google Search API，文本结果取 2 条、网页截断到 2000 词，图像结果取 5 张。

3. **内部逻辑推导（推理分支）**。对于需要演绎的任务（例如解输入图里的数学题、从检索数据推断空间关系），CoT 知识推理智能体同时读取指令、输入图像和已累积的搜索证据 $$E_{search} = T_{ref} \cup I_{ref}$$，做多步推理得到显式结论 $$R_{cot}$$。最终证据集为 $$E = E_{search} \cup R_{cot}$$。推理放在搜索之后，因此可以对检索到的内容再做推断，两个分支不是简单并列。

4. **受约束生成**。外部信息可能冗余或无关，所以概念审查智能体先过滤证据，把核实过的事实、推理结论和用户原始创作意图合并成结构化的主提示词 $$P_{master}$$，把原本隐含或未知的视觉属性写明。生成智能体再根据意图在生成和编辑两种模式间切换：视觉条件可以来自检索参考图 $$I_{ref}$$，也可以来自用户图像 $$I_{img}$$。图像引导用 Qwen-Image-Edit-2512，纯文本引导用 Qwen-Image。

**Mind-Bench 与 CSA 指标**：基准含 500 个样本、10 个子类。知识驱动类有特殊事件、天气、角色、物体、世界知识；推理驱动类有生活推理、地理推理、数学、科学与逻辑、诗词意象。样本由 6 名 AI 方向研究生手工构造，并收集新闻报道、权威参考图等证据。之后用 LLM 生成细粒度检查项，再经人工核验。评测指标为 Checklist-based Strict Accuracy（CSA）：MLLM 评审（Gemini-3.0-Pro）逐项判断，只有所有检查项都通过才算正确：

$$\text{Acc}_{CSA} = \frac{1}{N}\sum_{i=1}^{N} \mathbb{I}\left(\prod_{j=1}^{\lvert C_i \rvert} \text{VQA}(I^{(i)}_{gen}, c^{(i)}_j) = 1\right)$$

这种"全对才算对"的判据会惩罚局部正确、逻辑出错的结果，比 CLIP 分数或粗粒度 MLLM 打分更能区分身份级细节。

## 实验结果
主实验是 Mind-Bench 上的 CSA 对比（节选部分子类，数值越高越好）：

| 方法 | 特殊事件 | 角色 | 诗词 | 地理理解 | 数学 | Overall |
|------|---------|------|------|---------|------|---------|
| Qwen-Image（基座） | 0.08 | 0.04 | 0.00 | 0.00 | 0.00 | 0.02 |
| Bagel | 0.02 | 0.00 | 0.02 | 0.00 | 0.08 | 0.02 |
| GPT-Image-1.5 | 0.36 | 0.22 | 0.08 | 0.10 | 0.02 | 0.21 |
| FLUX 2 Max | 0.44 | 0.10 | 0.50 | 0.02 | 0.06 | 0.23 |
| Nano Banana Pro | 0.50 | 0.40 | 0.68 | 0.16 | 0.46 | 0.41 |
| **Mind-Brush** | 0.54 | 0.62 | 0.54 | 0.16 | 0.14 | 0.31 |

- Mind-Brush 把 Qwen-Image 的总体 CSA 从 0.02 提到 0.31，超过除 Nano Banana Pro 以外的所有闭源模型。它在特殊事件、角色这类依赖搜索的子类上最强，地理理解与 Nano Banana Pro 持平；数学和生活推理（0.10）仍明显落后于 Nano Banana Pro。开源文生图模型和 UMM 的总体分数全部在 0.02 及以下，说明这个基准对现有模型确实很难。
- WISE（世界知识）：总体 WiScore 从 Qwen-Image 的 0.62 提到 0.78，与 GPT-Image-1（0.80）接近，高于 BAGEL w/ CoT（0.70）和 GenAgent（0.72），但低于 Nano Banana（0.89）和 Nano Banana Pro（0.87）。RISEBench（推理）：指令推理 61.5，准确率从 Qwen-Image 的 19.4 提到 24.7，但仍低于 GPT-Image-1（28.9）。
- 消融：只加推理智能体时总体为 0.17，只加搜索智能体为 0.25，两者都加为 0.31。搜索对知识驱动类贡献最大（0.02 到 0.30），推理对推理驱动类贡献最大（0.02 到 0.21）。
- 骨干消融：所有智能体改用开源 Qwen3-VL-235B 时总体为 0.24，仍高于 GPT-Image-1.5 的 0.21；换成 GPT-5.1 后升到 0.31，作者据此认为 MLLM 的能力是主导因素。生成器换成 GPT-Image-1 时，CSA 从其单独使用的 0.17 升到 0.34。
- 附录里在 GenEval++ 上总体 0.782（GenAgent 0.725），在 Imagine-Bench 上 7.862（GenAgent 7.794）。

## 亮点与局限
- 亮点：
  - 把"搜索"和"推理"放进同一条按需路由的流程，推理可以基于检索证据继续推断。先文本后图像的检索校准设计简单，也合理。
  - 完全免训练、模块化，MLLM 和生成器都可替换。骨干消融表明这套流程能放大不同生成器的能力。
  - Mind-Bench 填补了"实时知识 + 多模态推理"生成评测的空白，CSA 要求所有检查项全部通过，比整体打分更严格。
- 局限：
  - 默认配置的"大脑"是闭源 GPT-5.1，还依赖 Google Search API。比较对象中的开源模型多是单模型直接生成，"开源模型逼近闭源"这一结论要打折扣；全开源配置只有 0.24。
  - 论文没有报告推理延迟、调用次数或 API 成本。多智能体加联网搜索的开销在实际使用中很关键。
  - 推理驱动类提升有限，数学和生活推理仍远低于 Nano Banana Pro；在 RISEBench 的视觉合理性指标上，Mind-Brush 的 86.5 还低于 Qwen-Image 基座的 91.5。
  - Mind-Bench 依赖实时新闻等时效内容，随着时间推移，样本答案可能进入新模型的训练数据，基准会逐渐失效。评测也依赖单一 MLLM 评审（Gemini-3.0-Pro），评审本身的误差没有分析。

## 延伸思考
- 这项工作和 LLM 领域的 Search-o1、MindSearch 思路一致，可以看作把"检索增强推理"搬到视觉生成上。下一步自然是加入生成后的自检与迭代修正闭环，例如用 CSA 式检查项反过来指导重画。目前流程是单向的，生成之后没有验证。
- 规划器的路由准确率没有单独评估。缺口检测漏判或误判时，系统会怎样失败，值得追问。
- 检索得到的参考图只是作为编辑或参考条件输入。对于身份级一致性要求很高的 IP 角色，这样能否稳定保持细节，还可以与个性化或主体驱动生成方法结合比较。
