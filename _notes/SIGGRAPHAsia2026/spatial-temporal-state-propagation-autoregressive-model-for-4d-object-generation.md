---
title: "Spatial-Temporal State Propagation Autoregressive Model for 4D Object Generation"
authors:
  - "Liying Yang"
  - "Jialun Liu"
  - "Jiakui Hu"
  - "Chenhao Guan"
  - "Xiao Cao"
  - "Haibin Huang"
  - "Chi Zhang"
  - "Yanyan Liang"
  - "Xuelong Li"
category: "Neural & Generative"
track: "Conference"
source: "arxiv"
institution:
  - "Macau University of Science and Technology"
  - "TeleAI"
  - "Peking University"
tags:
  - "4D Generation"
  - "Autoregressive Model"
  - "VQ-VAE"
  - "3D Gaussian Splatting"
  - "Video-to-4D"
links:
  paper: "https://doi.org/10.1145/3829340.3842185"
---

## 一句话总结

提出 4DSTAR：把 4D 物体生成改写成离散 token 的自回归预测，按时间步分组逐组生成，并用一个基于聚类的"时空容器"把所有历史组的有效时空状态压缩后传给下一组，再由 4D VQ-VAE 把 token 解码成动态 3D 高斯，从而缓解扩散类方法的时空不一致问题。

## 研究背景

- 领域现状：4D 物体生成主要有两条路线。优化类方法（MAV3D、4D-FY、Consistent4D、STAG4D 等）用 SDS 从预训练扩散模型蒸馏先验，速度慢且对 prompt 敏感；前馈类方法（L4GM、SV4D、GVFDiffusion、Diffusion4D 等）直接在 4D 数据集上训练扩散模型。
- 核心痛点：前馈扩散方法在生成当前时间步时无法利用所有之前时间步的输出，只依赖输入视频和有限视角信息，时间跨度一长（例如第 1 帧和第 24 帧之间），外观就容易前后不一致。
- 本文 idea：用自回归模型天然的"以历史为条件"特性来做 4D 生成。把 token 按时间步分组，生成第 $$t$$ 组时以第 $$1$$ 到 $$t-1$$ 组的时空状态为条件；为避免 4 万多个 token 的历史过于冗长且含大量无用信息，设计一个容器把相似 token 合并、只保留有效状态并逐步传播。作者称这是首个用于 4D 物体生成的自回归模型。

## 方法

**整体框架**：4DSTAR 由两部分组成。4D VQ-VAE 负责把 4D 物体（多视角 × 多时间步渲染图组成的"时空矩阵"）编码成离散 token，并能把 token 解码成动态 3D 高斯；STAR 是一个基于 Llama 的自回归 Transformer，以文本和单目视频 token 为前缀条件，按时间步分组预测表示 4D 物体的 token，组间由时空容器（S-T Container）传播历史状态。

```mermaid
flowchart LR
  A["文本 (FLAN-T5) + 单目视频 token"] --> B["STAR 自回归 Transformer"]
  C["相机 Plücker 嵌入 + 时间步嵌入"] --> B
  B --> D["第 t 组 token (t 时刻全部视角)"]
  D --> E["S-T Container: DPC-KNN 聚类 + 加权合并 + 注意力细化"]
  E -->|"作为条件预测第 t+1 组"| B
  D --> F["4D VQ-VAE 解码: 静态 GS 生成 + STOP 偏移预测"]
  F --> G["动态 3D 高斯"]
```

**关键设计**：

1. **4D VQ-VAE 与时空偏移预测器（STOP）**。输入是 $$x\in\mathbb{R}^{T\times V\times H\times W\times 3}$$ 的时空矩阵（$$T$$ 帧、$$V$$ 视角），编码器复用 UniTok 的编码器以兼顾细节与语义，量化成离散 token。为保持时间稳定性，不在时间轴上压缩。解码端不用 UniTok 的 2D 解码器（逐张图独立重建，缺少 4D 几何约束），而是设计时空解码器：先用多头注意力把离散 token 投影为连续 token，再由粗解码器为每个时间步解出一组高斯 $$g_i^t=\{x_i^t,s_i^t,\gamma_i^t,\alpha_i^t,c_i^t\}$$。随后 STOP 以静态高斯特征为 query、同一视角下沿时间轴的连续 token 为 key/value 做交叉注意力，聚合跨帧时序信息得到粗偏移特征，再经 3D U-Net 细化，最后把偏移加到各高斯参数上，把静态高斯校正到每个时间步的规范 4D 空间中，建立跨帧的点级对应。训练损失为渲染损失、判别器损失和光流损失的加权和 $$\mathcal{L}_{VAE}=\alpha\mathcal{L}_R+\beta\mathcal{L}_G+\gamma\mathcal{L}_F$$。

2. **按时间步分组的自回归**。把预测序列 $$Q=\{q_1^1,\dots,q_T^V\}$$ 划分成 $$T$$ 组，第 $$t$$ 组包含该时刻所有视角的 token $$L_t=\{q_t^1,\dots,q_t^V\}$$，直观上相当于"把物体定格在某一时刻，从各个角度看一圈"。条件方面：文本经 FLAN-T5 XL 编码再经 MLP 投影为前缀 token；单目视频经 4D VQ-VAE 编码器转 token 再投影为前缀；组内相机位姿用 Plücker 射线嵌入，组间时间步用专门的时间编码器，二者都以移位位置编码（SPE）注入。训练用按组切块的交叉熵损失。

3. **时空容器（S-T Container）**。作者假设不同历史组里不少 token 特征在纹理和几何上相似，合并后剩下的就是"有效时空状态"。具体做法：对第 $$1$$ 到 $$t-1$$ 组的 token 特征用 DPC-KNN（基于 k 近邻的密度峰值聚类）计算局部密度 $$\rho_i^m=\exp\left(-\frac{1}{K}\sum_{y_j^n\in \mathrm{KNN}(y_i^m)}\lVert y_i^m-y_j^n\rVert_2^2\right)$$，再计算到更高密度点的最小距离 $$\varpi_i^m$$，以 $$\rho\times\varpi$$ 选聚类中心。然后用 MLP 预测每个 token 的权重 $$\sigma$$，按簇加权合并 $$\hat{y}_i=\sum_{j\in C_i}\sigma_j y_j$$，再用多头注意力细化。合并后的特征经 MLP 作为条件注入 STAR 来预测第 $$t$$ 组，并随生成推进不断更新，把时空状态一路传播下去，从而建立覆盖所有时间步的长程依赖。

## 实验结果

训练数据为 Objaverse 与 Objaverse-XL 中的 56K 个 4D 物体，文本先用 Cap3D 的描述，再用 Qwen 补充描述运动的 prompt；4D VQ-VAE 在 8 张 H100、STAR 在 16 张 H100 上训练。主实验是视频到 4D 生成：测试集 100 个物体（7 个来自 Consistent4D，93 个来自 Objaverse-XL），本文统一使用不含外观和运动描述的中性 prompt，在 512×512 渲染上评测。

| 方法 | CLIP↑ | LPIPS↓ | FVD↓ | FID-VID↓ |
|------|-------|--------|------|----------|
| STAG4D | 0.910 | 0.141 | 752.215 | 27.280 |
| L4GM | 0.926 | 0.132 | 515.430 | 20.125 |
| SV4D 2.0 | 0.932 | 0.139 | 497.753 | 19.223 |
| GVFDiffusion | 0.931 | 0.138 | 528.336 | 19.064 |
| 4DSTAR（本文） | 0.952 | 0.131 | 464.709 | 15.312 |

本文四项指标都最好，优势主要在衡量时序质量的 FVD 和 FID-VID 上；LPIPS 与 L4GM 只差 0.001。

其他实验：
- **4D 重建**：在 100 个物体、8 视角输入的重建测试中，4D VQ-VAE 的 FVD 为 133.372，UniTok 为 151.238，LlamaGen 的 VQ-VAE 为 326.570，LPIPS 等其余指标也最好或持平。去掉 STOP 后 FVD 升到 174.757，说明跨帧偏移校正对时间一致性贡献明显。
- **STAR 消融**：朴素自回归基线的 FVD 为 883.946。对历史组做时间平均池化降到 646.558，用可学习的 token 合并降到 579.288，换成 S-T Container 降到 464.709。给 L4GM 加上"只用上一帧结果"的显式状态传播得到 508.192，作者认为只看一帧会遗忘更早的有效信息。
- **聚类可视化**：PCA/t-SNE 显示历史 token 特征原本高度集中，聚类后的中心分得更开，作者以此说明合并保留了多样的时空信息。
- **应用**：同一模型还支持文本 + 视频生成 4D，以及文本 + 单图生成静态 3D 物体。

## 亮点与局限

- 亮点：
  - 把 4D 生成写成按时间步分组的 token 预测，让每个时刻都能显式以全部历史输出为条件，直接针对扩散前馈方法的长时间跨度不一致问题；
  - S-T Container 用密度峰值聚类加加权合并来压缩历史，比简单池化或只传上一帧更有效，消融中各级对比的差距很大；
  - 4D VQ-VAE 不压缩时间轴，并用 STOP 预测每帧高斯偏移，建立跨帧点级对应，重建端的时间一致性也得到提升。
- 局限：
  - 论文没有专门讨论局限，也没有报告推理速度。逐组自回归预测 4 万多个 token，生成耗时很可能高于前馈扩散方法，这一点是推断，正文未验证；
  - 评测集只有 100 个物体，其中 93 个来自与训练数据同源的 Objaverse-XL，泛化到真实视频的能力论证不足；
  - 对比时本文用中性 prompt，基线按各自官方设置运行，条件设定并不完全一致；
  - "相似 token 可合并"是一个假设，主要靠聚类可视化来支撑，缺少对合并比例、聚类数等超参数的分析（可能在补充材料中）。

## 延伸思考

这项工作把多视角自回归图像生成（如同组作者的 MV-AR）沿时间轴扩展到 4D，并借用了 token 合并与密度峰值聚类的思路来控制上下文长度，本质上是在自回归框架里做一种可学习的"历史记忆压缩"。值得追问的点有几个。第一，S-T Container 每生成一组都要对全部历史重新聚类，时间步增多后的计算开销与可扩展性如何？第二，记忆压缩还可以换成状态空间模型或 KV 缓存剪枝等方案，它们与聚类合并相比效果如何？第三，结果仍以多视角渲染指标评测，缺少几何层面的时间一致性度量（如点轨迹误差）。第四，离散 token 的自回归生成天然支持与语言模型统一，往后可以接入多模态大模型做文本驱动的动作编辑，或做更长序列的 4D 生成。
