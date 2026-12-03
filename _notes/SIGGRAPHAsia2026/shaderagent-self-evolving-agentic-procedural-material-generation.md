---
title: "ShaderAgent: Self-Evolving Agentic Procedural Material Generation"
authors:
  - "Ze Yuan"
  - "Chia-hao Chen"
  - "Yuqing Zhang"
  - "Yan-Pei Cao"
  - "Ding Liang"
  - "Xiaojuan Qi"
category: "Neural & Generative"
track: "Conference"
source: "author-page"
institution:
  - "The University of Hong Kong"
  - "Tsinghua University"
  - "Zhejiang University"
  - "VAST"
tags:
  - "Procedural Material"
  - "Shader Graph"
  - "LLM Agent"
  - "Vision-Language Model"
  - "Blender"
links:
  paper: "https://doi.org/10.1145/3829340.3842164"
  code: "https://github.com/VAST-AI-Research/ShaderAgent"
---

## 一句话总结

ShaderAgent 用一组分工明确的 VLM/LLM 代理，把"参考图 + 提示"变成可在 Blender 里直接打开和编辑的程序化着色节点图：先用一种精简 DSL 生成节点图，执行出错时局部打补丁修复，再用微调过的材质打分器驱动随机参数搜索，最后由 Critic VLM 决定是接受结果还是推翻结构重写，形成一个自我演化的闭环。

## 研究背景

- 领域现状：基于学习的材质生成大多走"贴图"路线，先是生成 Base Color，后来扩展到 Metallic、Roughness、Normal、Alpha 等 PBR 通道。程序化材质图（Blender、Substance Designer 中的节点图）表达力更强、与分辨率无关、可编辑，已有 MatFormer、VLMaterial、MultiMat 等工作尝试用学习模型或 VLM 生成节点图或材质程序。BlenderAlchemy 则让 VLM 反复修改已有材质的 bpy 代码。
- 核心痛点：贴图表示难以表达自发光、次表面散射（SSS，光进入物体内部散射后再射出）、透射、分层反射等着色器层面的效果，这些属性的训练数据也稀少且不一致。程序化生成则需要同时处理离散拓扑、连续参数、能否执行、视觉是否像这四件事，而已有方法多是单次预测或单纯搜索，生成的图可能语法错、能跑但难看、结构不对，或结构对但参数没调好。直接让 VLM 写自由形式的 Blender Python 还容易出现 API 幻觉。VLM 作为内循环的打分器又慢又不稳定。
- 本文 idea：模仿美术师"提出 → 渲染 → 修改 → 调参"的 look-dev 循环。用受约束的 DSL 作为节点图的操作接口，便于校验、检查、局部修复和变异。把局部的外观搜索（交给快速的学习型打分器）和语义层面的结构修订（交给 Critic VLM）分开处理。

## 方法

**整体框架**：Enhancer 先把用户输入统一成材质描述、带包围框的参考图，必要时再生成一张可平铺纹理。Designer VLM 据此写出 DSL 节点图，经两阶段校验，出错由 Repairman 打补丁修复。图能执行后，Inspector 挑出关键参数，用 Material Scorer 排序的随机爬山法在内循环调参。Critic VLM 比较调参前后的渲染与参考图，达到阈值就结束，否则把反馈交给 Designer 整图重写。外循环最多 $$K_{out}$$ 轮。

```mermaid
flowchart LR
  A["输入: 文本 / 参考图 / 包围框"] --> B["Enhancer: 描述 T_desc + 参考图 I_ref + 可选纹理 I_tex"]
  B --> C["Designer VLM: 生成 DSL 节点图"]
  C --> D["两阶段校验: 确定性检查 + Blender 执行"]
  D -->|"出错"| E["Repairman: 局部补丁修复"]
  E --> D
  D -->|"通过"| F["Inspector: 选取关键参数"]
  F --> G["随机扰动 + MatScorer 排序 (内循环 K_in 步)"]
  G --> H["Critic VLM: 比较调参前/后与参考图"]
  H -->|"得分 > 阈值"| I["输出可编辑程序化材质"]
  H -->|"反馈 T_feedback"| C
```

**关键设计**：

1. **输入统一与混合纹理先验（Enhancer）**。用户可以只给文本、只给图，或加上目标区域框。只有文本时，Enhancer 调用 gemini-3.1-flash-image-preview 合成参考图。只有图时，它为材质写描述并定位区域得到包围框 $$B$$，这个框之后也作为打分器的感兴趣区域条件。对壁纸、地毯花纹这类很难用程序噪声表达的离散图案，Enhancer 额外生成一张可平铺的栅格纹理，通过 Image Texture 节点接到 base color 或遮罩上。粗糙度、凹凸、金属度、透射、SSS 等仍由程序节点负责，因此可编辑性不受影响。

2. **DSL 节点图与补丁式修复（Designer + Repairman）**。作者认为自由形式的 BPY 脚本不适合代理工作流：缺少可检查参数和校验拓扑的结构化抓手，样板代码费 token，任意控制流和版本相关调用也很难约束。为此他们设计了一个只有两种语句的声明式 DSL：节点块（`node <id> <NodeType>` 加属性与输入默认值）和连线（`link src.output -> dst.input`），解析成带类型的图 $$G=(\mathcal{V},\mathcal{E},\Theta)$$。在作者的材质库上，DSL 平均比带 try/except 报错的等价 BPY 短 19.0 倍。提示中附带核对过的节点签名表（精确的 socket 名），以减少 API 幻觉，DSL 生成无需微调。校验分两步：先在类型图上确定性地检查语法、重复 ID、断开的连线和悬空节点（Blender 会把重复 ID 悄悄改名为 .001，悬空节点也不报错）；再转成 BPY 在 Blender 里执行，把所有异常汇总成一份诊断 $$T_{err}$$。出错时不整图重来，而是由 Repairman（一个 LLM）定位出问题的最小节点集合，给出替换片段，在内存中的图上删除旧节点、合并新子图并恢复仍然有效的连线。Repairman 只处理正确性错误，外观问题交给 Designer 整图重写。

3. **Scorer 驱动的参数调优与 Critic 外循环**。每组参数 $$\theta$$ 渲染出一个固定的三视图集合 $$\mathcal{R}(\theta)=\{R_{plane},R_{bright},R_{dark}\}$$，分别是平铺平面（看纹理）和亮、暗两种光照下的球（看光学特性）。参考 VLMaterial 的随机爬山法，并做了两处改动：一是由 Inspector VLM 读参考图、当前渲染和 DSL，最多挑出 $$K$$ 个外观关键参数，缩小搜索空间；二是因为参考图可能是野外照片、没有对齐的 SVBRDF，用学习型 Material Scorer 替代 VLMaterial 的风格损失。扰动核按类型区分：数值做对数均匀缩放 $$v'=v\cdot\exp(u),\ u\sim\mathcal{U}(-\lambda,\lambda)$$，其中 $$\lambda=2.3\approx\ln 10$$，即倍率约在 0.1 到 10 倍之间；颜色在 HSV 空间扰动；布尔值随机翻转。每步保留得分最高的候选，较差候选以 $$p_{accept}=0.05$$ 的概率被接受以跳出浅层局部最优，同时记住历史最优 $$\theta^\star$$。每轮外循环中，Critic 同时为调参前和调参后的结果打分，保留得分高的那个；若 $$s^{best}_k>\tau_{pass}$$ 就结束，否则用它的文字反馈触发 Designer 整图重写。这样调参有用就保留，调参变差就回退，两者都不够好时就改结构。

4. **Material Scorer 的数据与训练**。内循环每轮外循环约排序 50 个候选，反复调用商用 VLM 又贵又不确定，因此作者用 LoRA 微调 Qwen3-VL-Reranker-8B，输入参考区域、包围框和候选的三视图，输出标量兼容分 $$r_\theta(I_{ref},B,\mathcal{R}(M))$$，采用列表式 softmax 交叉熵训练，约 4.4 个候选/秒。数据分两阶段。Stage A 是合成列表：在约 13,800 个材质的库（BlenderKit、MatSynth 和约 1K 私有程序材质）上，用 VLM 给 HY3D-Bench 多部件物体的各部件写描述，按多模态嵌入检索最接近的材质贴到部件上，再放进随机场景渲染得到参考图；正样本从嵌入近邻中采样，负样本随机抽取，共 57,826 个训练列表和 6,586 个验证列表，但负样本大多类别差异明显，学习信号很快饱和。Stage B 是人工审核列表：把材质放在立方体、球、圆环等基本体上渲染，以弱化物体语义的影响；对锚点材质施加小扰动得到正样本、大扰动得到负样本，迫使模型区分光泽、半透明等物理效果，人工剔除顺序有歧义的样本后得到 1,007 个训练列表和 248 个评测列表。训练采用先 A 后 B 的课程学习。

## 实验结果

主实验在 45 张参考图上进行，来源包括 AI 生成图、Blender 材质预览、Substance Designer 预览、真实照片裁剪和 CG 渲染，并有意多选玻璃、自发光、半透明等扩展材质类别。对比方法为材质库检索、VLM 直接写 Blender Python、VLMaterial 和 BlenderAlchemy。

| 方法 | 可执行率 (%)↑ | VLM 评分 (0-10)↑ | 人类偏好 (%)↑ | MatScorer↑ |
|------|------|------|------|------|
| Retrieval | 100.0 | 4.80 | 16.3 | 0.128 |
| VLM-generated | 77.8 | 5.11 | 21.1 | 0.142 |
| VLMaterial | 84.4 | 2.61 | 4.1 | 0.064 |
| BlenderAlchemy | 97.8 | 4.59 | 20.7 | 0.141 |
| ShaderAgent | 100.0 | 5.33 | 37.8 | 0.180 |

ShaderAgent 在四项指标上都排第一，人类偏好比第二名高约 17 个百分点。作者对各基线的失败原因分析如下：检索受限于材质库覆盖范围，类别对但细节不对；VLM 直接写代码因 API 幻觉只有 77.8% 能执行，且没有调参，成品粗糙；VLMaterial 的训练分布窄，难以迁移到野外参考图；BlenderAlchemy 最强，但生成一个材质要 60 到 130 次 VLM 调用，单次调用成功率约 70%。ShaderAgent 约需 19 次调用，少 3 到 7 倍。注意 MatScorer 这一列是作者自己训练的打分器，用它评自己的方法有偏向自家的嫌疑，人类偏好和外部 VLM 评分更有说服力。

组件消融（为省算力，换用 gemini-3-flash-preview，$$K_{out}=3$$、$$K_{in}=30$$，因此绝对分数与主实验不可比）：完整模型 VLM 评分 3.79、MatScorer 0.196；去掉 Critic 降幅最大（3.29 / 0.119），去掉参数调优为 3.40 / 0.143，去掉 Inspector 为 3.70 / 0.157，把微调的打分器换成预训练原版为 3.62 / 0.161。Repairman 只影响能否执行和 token 开销，未参与这组消融。

打分器课程消融：在人工评分的跨方法排序集上，先 A 后 B 的成对准确率为 0.7495，预训练原版为 0.6800；细粒度二选一准确率为 0.9271，在五种配置中最高。只用 Stage A 时排序能力提升，但人工集上的损失变差；只用 B 时细粒度提升，但排序几乎不变；把两者混合单阶段训练效果反而更差。只有先 A 后 B 在各项指标上都位列前二。

此外作者展示了两个应用：给白模场景按 GPT-Image-2 生成的参考图逐物体生成材质，以及给 HY3D-Bench 的多部件网格按部件生成材质。两者最后都是人工把材质挂到对应物体或部件上。

## 亮点与局限

- 亮点：
  - 把 DSL 明确定位为"可执行、可检查、可修复、可变异"的操作接口，而不是新的材质表示。这一点很务实，程序长度短 19 倍，执行率达到 100%。
  - 区分正确性修复（局部补丁）和外观修订（整图重写），避免每次出错都从头生成，从而保住已有设计。
  - 用快速的学习型打分器做内循环、昂贵的 VLM 只做外循环评审，把 VLM 调用压到约 19 次，成本切分合理。
  - 打分器的数据构造很巧妙：检索构造的大规模弱标注负责类别区分，基本体加参数扰动的难负样本负责细粒度区分，再用课程学习组合两者。
  - 能生成自发光、透射、SSS、各向异性、分层等贴图路线难以表达的效果，输出是可编辑的 Blender 节点图。
- 局限：
  - 作者列出的失败类型包括：VLM 先验带偏空间结构（砖墙排列不规则）；单张图中光照与材质有歧义（天空反射的蓝色被当成固有色）；依赖语义和几何的外观（蜻蜓翅膀的薄膜和翅脉）用与几何无关的表面着色器无法表达；绒毛等纤维几何只能用 sheen 加 bump 近似。
  - 评测集只有 45 张图，规模较小；MatScorer 指标来自自家模型；消融换了更小的骨干模型。
  - 整个流程依赖多个商用闭源模型（Gemini 系列、GPT），可复现性和成本受外部 API 影响。
  - 应用中材质到物体或部件的绑定仍需人工完成。

## 延伸思考

ShaderAgent 可以看作 VLMaterial（VLM 生成节点代码 + 参数后优化）和 BlenderAlchemy（VLM 迭代编辑）的合流，再借鉴代码代理（如 Aider）的补丁修复思路，把"生成程序 → 执行 → 读报错 → 修补"这套软件工程工作流搬到材质领域。值得追问的有以下几点。内循环用的是无梯度的随机爬山，若对能可微化的子图接入 MATch 或可微代理（Node Graph Optimization Using Differentiable Proxies）一类方法，能否更快收敛？打分器只看三张固定视图，对各向异性、视角相关效果的分辨力是否足够？光照与材质的歧义是单图输入的根本问题，引入多视角参考或先做本征分解或许能缓解。最后，节点签名表和 DSL 绑定在 Blender 上，迁移到 Substance Designer 或 MaterialX 时，需要重做多少工作？
