---
title: "HarmonyText: Harmonious Scene Text Editing via Reverse-to-Refined Pair Synthesis and Region-Decoupled Frequency Learning"
authors:
  - "Ziqi Yi"
  - "Huiguo He"
  - "Guitao Xu"
  - "Peirong Zhang"
  - "Cheng Da"
  - "Xinyao Yu"
  - "Zhanpeng Wang"
  - "Changqian Yu"
  - "Huan Yang"
  - "Kun Gai"
  - "Lianwen Jin"
category: "Image & Video"
track: "Conference"
source: "arxiv"
institution:
  - "South China University of Technology"
  - "KlingAI Research"
tags:
  - "Scene Text Editing"
  - "Image Editing"
  - "Diffusion Model"
  - "Flow Matching"
  - "Wavelet Transform"
  - "Dataset"
links:
  paper: "https://doi.org/10.1145/3829340.3842375"
---

## 一句话总结

HarmonyText 是一个只靠自然语言指令、不需要掩码的场景文字编辑框架：训练时把"改字区域"和"保留区域"分开监督，并在小波域额外约束高频细节；同时用"先反向修复、再正向生成"的方式造出 25K 对高质量训练数据，并提出两个不依赖真值的评测指标（颜色分布散度 CDD 与和谐度评分模型 HAM）。

## 研究背景

- 领域现状：场景文字编辑（Scene Text Editing, STE）指在真实照片里替换文字内容，同时保持背景不变、新文字在颜色/纹理/光照上与场景融合。早期方法依赖显式掩码或预渲染字形作引导；近来指令驱动的通用编辑模型（Qwen-Image-Edit、FireRed-Image-Edit、Nano Banana Pro 等）已能做到无掩码改字。
- 核心痛点：
  - 真实世界没有"同一场景只差文字"的成对真值，训练只能用合成伪真值，而伪真值的背景常带色偏、纹理不一致，全图像素损失会让模型把这些误差当监督学进去；
  - Flow Matching 的 MSE 速度回归偏向低频，导致笔画边缘发糊、局部纹理丢失；
  - 评测上 PSNR/SSIM 需要真值，OCR 类指标只看字对不对，MLLM 打分又被大面积不变的背景主导，难以衡量"新字和场景是否协调"。
- 本文 idea：在 FireRed-Image-Edit 上用 LoRA 微调，训练损失按区域解耦（编辑区对齐伪真值、保留区锚定原图），再加级联小波高频约束；数据侧用"反向修复"先训出一个能把有瑕疵编辑拉回真实分布的模型，再用它正向生成更干净的配对；评测侧补上颜色一致性和感知和谐度两个无真值指标。

## 方法

**整体框架**：分三块。数据侧 RePair 从无配对的真实场景文字图出发，先做反向自精修训练，再正向生成配对并多重过滤得到 STE25K；模型侧 HarmonyText 在 STE25K 上用区域解耦优化（RDO）+ 级联高频纹理引导（CHFTG）训练；评测侧用 CDD 与 HAM 衡量颜色一致性与和谐度。RDO 和 CHFTG 只在训练时起作用，推理时不增加模块或采样步数。

```mermaid
flowchart LR
  A["10万+ 真实场景文字图"] --> B["Qwen3-VL 生成编辑指令"]
  B --> C["基础编辑模型生成有瑕疵结果"]
  C --> D["反向配对: 瑕疵图 -> 原图, 自精修训练"]
  D --> E["精修模型正向生成伪真值"]
  E --> F["VLM 文本校验 + OCR 区域匹配 + PSNR/SSIM/CDD 过滤"]
  F --> G["STE25K"]
  G --> H["HarmonyText 训练: RDO + CHFTG"]
  H --> I["评测: OCR 指标 + CDD + HAM"]
```

**关键设计**：

1. **区域解耦优化（RDO）**。伪真值 $$x_{pseudo}$$ 与原图 $$x_{real}$$ 在背景上总有细微差异，所以不能对全图施加同一个目标。做法是用 VAE 分别编码得到 $$z_s$$、$$z_t$$，沿通道算逐像素 L2 距离得到差异图 $$M_{diff}=\lVert z_t-z_s \rVert_2$$，Min-Max 归一化成软掩码 $$M_{edit}$$，再用指数函数拉大对比：$$w_{edit}=\alpha(\exp(k M_{edit})-1)$$、$$w_{pres}=\alpha(\exp(k(1-M_{edit}))-1)$$，取 $$\alpha=1.6, k=2.0$$。随后编辑区让预测速度 $$\hat v$$ 对齐伪真值对应的速度场 $$v_t$$，保留区对齐原图对应的速度场 $$v_s$$：$$\mathcal{L}_{edit}=\mathbb{E}\lVert w_{edit}\odot(\hat v-v_t)\rVert_2^2$$，$$\mathcal{L}_{pres}=\mathbb{E}\lVert w_{pres}\odot(\hat v-v_s)\rVert_2^2$$。这样伪真值背景里的瑕疵不会作为噪声被学进去，而且掩码是从潜空间差异自动得到的，不需要人工标注。

2. **级联高频纹理引导（CHFTG）**。为了补偿 MSE 的低频偏置，对 $$\hat v$$、$$v_t$$、$$v_s$$ 做两级 Daubechies-4 离散小波变换，每级取 LH/HL/HH 三个高频子带，并沿用 RDO 的区域权重（缩放到对应分辨率）分别约束：编辑区子带对齐 $$v_t$$，保留区子带对齐 $$v_s$$。总损失为 $$\mathcal{L}_{total}=\lambda_1\mathcal{L}_{edit}+\lambda_2\mathcal{L}_{pres}+\lambda_3\mathcal{L}_{f\_edit}+\lambda_4\mathcal{L}_{f\_pres}$$，系数为 1.0 / 1.5 / 0.2 / 0.5。作用是让笔画边缘更锐利、局部纹理更忠实。

3. **RePair 数据合成与 STE25K**。直接把现有模型的有瑕疵编辑当伪真值会引入色偏和不协调。RePair 反过来用：把瑕疵编辑图 $$x_{flawed}$$ 作输入、交换源/目标文字得到反向指令，以真实原图 $$x_{real}$$ 作监督，训练模型学会"把有瑕疵的文字修回真实样子"的先验。之后用这个精修模型对原图做正向编辑得到 $$x_{pseudo}$$。10 万多对候选先经文本校验剩 8 万对，再用 PaddleOCR 匹配编辑前后的文字框得到编辑区；背景区在 VAE 潜空间算 PSNR/SSIM（避开 VAE 重建噪声），编辑区算 CDD，按阈值过滤后得到 2.5 万对 STE25K。自精修用的 LoRA 只用于造数据，之后丢弃；HarmonyText 用新的 LoRA 在 STE25K 上训练。

4. **无真值评测：CDD 与 HAM**。CDD 先用编辑区包围框裁出原图和结果的局部，用 HiSAM 分割出文字像素，转到 CIELAB 后对 L/a/b 三个通道分别统计直方图，取三通道 Jensen-Shannon 散度的平均，越低表示新字颜色越接近原字。HAM 用于衡量纹理贴合、光照一致等更广的感知协调性：作者收集 8 万张图，用三个模型各编辑一次共 24 万样本并人工五分制打分，构造出 5.2 万个区域级成对比较样本；以 Qwen3-VL 为骨干、MLP 头输出高斯分布的分数 $$s\sim\mathcal{N}(\mu,\sigma^2)$$，用概率排序损失 $$-\log P(I_h \succ I_l)$$ 训练，推理时取 $$\mu$$ 作和谐度分数。HAM 的训练对不包含最终 HarmonyText 的输出，也不作为训练目标或数据筛选信号。

## 实验结果

主实验在作者自建的 HarmonyText-Bench（155 张高分辨率图，每张带人工编辑指令和编辑区掩码）上对比 12 个掩码式/无掩码方法。背景区用 PSNR/SSIM/LPIPS，编辑区用 ACC/NED（文字正确性）、CDD 与 Harmony 分数。下表摘取主要基线：

| 方法 | PSNR↑ | SSIM↑ | LPIPS↓ | ACC↑ | NED↑ | CDD↓ | Harm.↑ |
|------|-------|-------|--------|------|------|------|--------|
| AnyText2（需掩码） | 27.226 | 0.783 | 0.190 | 0.548 | 0.711 | 0.385 | -2.967 |
| Qwen-Image-Edit | 20.611 | 0.673 | 0.154 | 0.832 | 0.958 | 0.180 | -2.996 |
| FireRed-Image-Edit-v1.1 | 26.796 | 0.774 | 0.125 | 0.865 | 0.968 | 0.152 | 0.560 |
| Nano Banana Pro | 23.853 | 0.675 | 0.114 | 0.923 | 0.968 | 0.078 | 2.606 |
| GPT Image 2.0 | 18.947 | 0.560 | 0.223 | 0.935 | 0.984 | 0.121 | 1.902 |
| HarmonyText | 28.443 | 0.803 | 0.114 | 0.916 | 0.981 | 0.063 | 2.761 |

HarmonyText 的背景 PSNR/SSIM 最高，比作为初始化的 FireRed-Image-Edit-v1.1 高 1.65 dB；CDD 最低，比次优的 Nano Banana Pro 低 19.2%；Harmony 分数最高。文字正确性上 GPT Image 2.0 的 ACC 略高（0.935），但其背景 PSNR 只有 18.947。

其他实验：
- **泛化集**：从 Total-Text、SCUT-CTW1500、ArT、TextOCR、RCTW-17、ReCTS 六个公开数据集抽取 345 张图，HarmonyText 在 PSNR（33.040）、SSIM、NED、CDD（0.050，比次优低 33.3%）和 Harmony 上第一，LPIPS 和 ACC 第二。
- **HAM 有效性**：在 1,494 对人工偏好标注上，HAM 与人类判断的一致率为 83.07%，GPT-5.4 为 53.88%、Gemini-3.1-Pro 为 55.29%、Qwen3.6-27B 为 48.06%，接近随机的 49.80%。
- **用户研究**：8 名参与者盲测 A/B，每组对比 1,240 次判断；HarmonyText 对多数基线胜率在 82% 以上，对 Nano Banana Pro 为 53.2% 胜 / 42.6% 负，对 GPT Image 2.0 为 61.7% / 37.5%。
- **RDO/CHFTG 消融**：两者都不加时 CDD 0.145、Harmony 0.952；只加 RDO 时 CDD 降到 0.071、Harmony 升到 2.457，但 ACC 从 0.903 略降到 0.890；只加 CHFTG（全图施加）时 ACC 升到 0.923，但 CDD 只降到 0.137；两者都加时 ACC 0.916、CDD 0.063、Harmony 2.761。
- **RePair 消融**：用同样的 STE25K 数据但反向训练（编辑图 → 原图）时，CDD 为 0.121、Harmony 为 1.551；正向训练但不做过滤时 CDD 为 0.067；完整 RePair 为 0.063。

## 亮点与局限

- 亮点：
  - 编辑区掩码由 VAE 潜空间差异自动得到，训练不需要人工掩码；RDO 和 CHFTG 只是损失项，推理零额外开销；
  - RePair 的"反向自精修"思路比较巧：把现有模型的瑕疵输出当作退化输入、真实图当目标，从而学到真实文字外观的先验，再用它造正向配对；
  - 补上了颜色一致性（CDD，无学习参数）和感知和谐度（HAM）两类此前缺失的无真值指标，且 HAM 与人类偏好的一致率远高于通用 VLM；
  - 消融清楚地展示了 RDO 和 CHFTG 的互补关系：RDO 管颜色与背景，CHFTG 管笔画锐度。

- 局限：
  - 数据构建和评测依赖 PaddleOCR-v5、HiSAM、Qwen3-VL 等外部组件，它们的定位/分割错误会传递到数据和指标中；
  - 弯曲、很小或低分辨率的文字仍有困难，评测主要覆盖中英文，作者也承认不能据此推断对其他语言的泛化；
  - 主 benchmark 和两个新指标都由作者提出。CDD 同时被用于 STE25K 的数据过滤，在 CDD 上领先有一部分可能来自这层耦合。作者用公开数据集上的标准指标和用户研究作了旁证，但这种循环影响并未被单独量化；
  - HAM 的训练数据包含作者 RePair 中精修模型的输出，与 HarmonyText 的输出分布可能相近，作者声称 HAM 能泛化到未见模型，但这一点只有间接证据。

## 延伸思考

这篇工作把通用指令编辑模型变成专精场景文字编辑的模型，核心杠杆都在"监督信号的质量"而不在网络结构：区域解耦损失处理伪真值的背景噪声，小波高频损失处理 MSE 的平滑偏置，反向自精修处理配对数据稀缺。区域解耦 + 潜空间差异掩码的做法不局限于文字，理论上可以迁移到任何"伪真值只在局部可信"的编辑任务（如局部换物体、换材质）。小波域高频约束与 FreqEdit、GlyphBanana 等频域方法思路相近，区别在于这里不依赖显式掩码或字形先验。值得追问的点：RePair 的反向训练能否迭代多轮、每轮用更好的模型再造数据，是否会收敛或出现模式坍缩；CDD 只看颜色直方图，对字体风格、笔画粗细、透视变形不敏感，未来可能需要再补一个字体风格一致性的指标；以及该框架能否扩展到视频中的时序一致文字编辑。
