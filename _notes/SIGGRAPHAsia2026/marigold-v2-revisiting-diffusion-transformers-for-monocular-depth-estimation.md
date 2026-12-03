---
title: "Marigold V2: Revisiting Diffusion Transformers for Monocular Depth Estimation"
authors:
  - "Igor Pavlovic"
  - "Thiemo Wandel"
  - "Anton Obukhov"
  - "Luca Bartolomei"
  - "Andrey Davydov"
  - "Fabio Tosi"
  - "Matteo Poggi"
  - "Sabine Süsstrunk"
  - "Dengxin Dai"
category: "Reconstruction"
track: "Journal"
source: "arxiv"
institution:
  - "Huawei"
  - "EPFL"
  - "University of Bologna"
tags:
  - "Monocular Depth Estimation"
  - "Diffusion Transformer"
  - "Diffusion Model"
  - "QLoRA"
  - "Optimal Transport"
  - "Dense Prediction"
links:
  paper: "https://doi.org/10.1145/3842528"
  project: "https://huggingface.co/spaces/huawei-bayerlab/marigold-v2-web"
  code: "https://github.com/huawei-bayerlab/marigold-v2"
---

## 一句话总结
把开源图像编辑扩散 Transformer（Qwen-Image-Edit-2509）用 4-bit QLoRA 在单张 32GB GPU 上不到一周微调成单步推理的单目深度估计器，并用"在 GT 深度上做表征对齐（iREPA-depth）"和"块内 Sinkhorn 匹配损失（SinkLoss）"两步训练，让深度图既准又能保住毛发、树叶这类细节。

## 研究背景
- 领域现状：单目深度估计分两路。判别式模型（Depth Anything、MoGe、$$\pi^3$$ 等）靠百万级标注数据；生成式路线（Marigold V1、Lotus、GeoWizard 等）把预训练扩散模型改造成深度预测器，只用少量合成数据就有很强的泛化。生成社区已从 U-Net 迁到 DiT（FLUX、SD3、Qwen），但 DiT 改造成本高，例如 DICEPTION 需要 96 GPU-days，Lotus-2 用 8 卡。
- 核心痛点：基于 VAE 的扩散深度估计器普遍丢失细节、边界过平滑，投成点云时出现飞点（flying pixels）；而合成数据里细薄、半透明结构的 GT 本身就是噪声，严格逐像素监督会逼模型去拟合这些随机噪声。
- 本文 idea：①用量化 + LoRA 把大 DiT 的微调压到单卡可承受；②在 DiT 内部特征上对齐"从 GT 深度图提取的 DINOv3 特征"，注入语义与几何结构；③第二阶段用块内最优传输匹配代替逐像素对齐，只要求小块内深度值的"集合"一致，从而容忍 GT 的局部噪声、锐化边界。

## 方法
**整体框架**：RGB 和归一化深度都用同一个 VAE 编码到潜空间，DiT 在固定时间步 $$t=0.5$$ 下一步预测从 RGB 潜变量到深度潜变量的"速度"，推理只需一次 VAE + 一次 DiT 前向。训练分两阶段：Stage 1 只训 QLoRA 适配器，用潜空间 + 像素空间损失 + iREPA-depth；Stage 2 在此基础上加入 SinkLoss 并解冻 VAE 解码器。

```mermaid
flowchart LR
  A["RGB 图像 I"] --> B["VAE 编码 z_I"]
  B --> C["4-bit Qwen-Image-Edit DiT + rank-128 LoRA<br/>t = 0.5 单步"]
  C --> D["ẑ_d = z_I − f(z_I, t)"]
  D --> E["VAE 解码 → 归一化 log 深度"]
  E --> F["Stage 1: L_latent + L_pix + L_grad + iREPA-depth"]
  E --> G["Stage 2: + SinkLoss，解冻 VAE 解码器"]
```

**关键设计**：

1. **单步 rectified-flow 改造 + 对数深度归一化**
   - 是什么：把度量深度 $$D$$ 转成仿射不变的归一化 log 深度：取 $$\log(D+\epsilon)$$ 的 2% / 98% 分位数 $$d_2, d_{98}$$ 做截断并线性映射到 $$[-1,1]$$，复制成三通道灰度图以适配 RGB 编辑骨干。
   - 怎么做：沿用 Lotus-2 的形式，目标速度 $$v = z_I - z_d$$，损失 $$\mathcal{L}_{latent} = \lVert f_\theta(z_I, t) - v \rVert_2^2$$。因为 $$t$$ 固定，这实际退化为一次直接的潜空间回归，没有轨迹需要积分。在此之外额外加像素空间的 L1 重建损失和 L1 梯度损失。
   - 为什么：log 深度的 L1 误差一阶近似于逐像素 AbsRel（$$\log x_{pred} - \log x_{gt} \approx (x_{pred}-x_{gt})/x_{gt}$$），消融中 log 深度在平均 AbsRel / $$\delta_1$$ 上都优于线性深度和视差。

2. **iREPA-depth：对齐 GT 深度的语义特征**
   - 是什么：iREPA 是一种把扩散模型内部表征对齐到预训练视觉编码器特征的正则。以往的 DepthMaster、Pixel-Perfect Depth 都从输入 RGB 提取特征；本文改为把冻结的 DINOv3 用在 **GT 深度图** 上作为对齐目标。
   - 为什么：像素级损失管不到更高层的结构，树丛、重复图案等密集区域仍会丢细节；而直接加 LPIPS 感知损失效果不如 iREPA。深度域特征对几何重建更相关，且推理时不需要额外编码器。
   - 效果：30K 步消融里 iREPA-depth 在五个数据集上整体最好；训到 160K 步后量化差距变小，但作者称视觉上的改进仍在，并起到加速收敛的作用。Stage 1 总损失权重为 $$\lambda_{latent}=1, \lambda_{pix}=1, \lambda_{grad}=5, \lambda_{iREPA}=0.2$$。

3. **SinkLoss：块内 Sinkhorn 匹配的第二阶段精修**
   - 是什么：HyperSim 用 V-Ray 准蒙特卡洛渲染，细薄 / 透明 / 边缘像素被赋前景还是背景深度基本是随机的，逐像素拟合既不可能也不可取。SinkLoss 把图像切成不重叠的 $$K\times K$$ 块，在块内的 $$K^2$$ 个预测深度和 $$K^2$$ 个 GT 深度之间用熵正则最优传输求软的一一匹配，只要求块内深度值集合一致（允许置换），不强求空间严格对齐。
   - 怎么做：代价 $$C_{ij} = \lvert \hat d_i - d_j \rvert$$；涉及无效像素的行列代价替换为极大值 $$B$$，使无效像素彼此匹配、不参与监督。在均匀边缘约束下解 $$\min_M \langle M, \tilde C\rangle - \tau H(M)$$，用对数域 Sinkhorn–Knopp 迭代求解，损失是有效像素对上的加权传输代价。参数 $$K=5, \tau=0.1, B=10^6$$，迭代 5 次。
   - 为什么：减少边界飞点，同时保住细节；Stage 2 同时解冻 VAE 解码器，作者的对比显示只解冻解码器而不加 SinkLoss 时，细薄结构恢复不如加 SinkLoss。

4. **低成本训练配置**：只用 HyperSim（90%）+ vKITTI（10%）约 74K 张合成图，batch size 1，梯度裁剪。最终 Stage 1 训练 160K 步（单卡五天多），Stage 2 再续训 30K 步（约一天）。

## 实验结果
主实验是零样本仿射不变深度估计，遵循 Pixel-Perfect Depth 的评测协议（RANSAC 对齐尺度与偏移），指标为 AbsRel↓（%）/ $$\delta_1$$↑（%）。下表选取训练数据量相近的主要生成式基线：

| 方法 | 训练数据 | NYUv2 | KITTI | ETH3D | ScanNet | DIODE |
|------|---------|-------|-------|-------|---------|-------|
| Marigold Depth V1 | 74K | 5.5 / 96.4 | 9.9 / 91.6 | 6.5 / 96.0 | 6.4 / 95.1 | 10.0 / 90.7 |
| Lotus-2 | 59K | 3.7 / 97.6 | 6.7 / 94.1 | 4.1 / 98.6 | 4.0 / 97.2 | 6.5 / 95.5 |
| PPD (1024) | 125K | 4.1 / 97.7 | 7.0 / 95.5 | 4.3 / 98.0 | 4.6 / 97.2 | 6.8 / 95.9 |
| InfiniDepth | 3.1M | 4.3 / 97.6 | 8.7 / 92.3 | 6.1 / 95.4 | 4.7 / 96.9 | 6.4 / 95.8 |
| FE2E | 71K | 3.8 / 97.6 | 6.5 / 96.0 | 3.8 / 98.7 | 4.3 / 97.1 | 5.6 / 96.4 |
| **Marigold V2** | 74K | **3.6 / 98.0** | **5.4 / 97.4** | **2.8 / 99.2** | **3.7 / 97.9** | **5.2 / 97.1** |

在训练数据量可比的方法中，Marigold V2 在五个数据集上全部最好；KITTI 和 ETH3D 上 AbsRel 比此前最好结果低 16–26%。它还接近甚至在部分数据集上超过用了 900 万以上图像训练的 MoGe-2 / $$\pi^3$$（这些方法论文中仅作参考、不参与排名）。

其他实验要点：
- **边缘质量**：在 HyperSim 上用 Soft Edge Error（边界像素在 $$k\times k$$ 邻域内与任一 GT 视差的最小误差）评测，SEE3 / 5 / 7 为 0.352 / 0.333 / 0.320，优于 PPD（0.404 / 0.385 / 0.371）和 InfiniDepth（0.470 / 0.451 / 0.436）。
- **SinkLoss 的作用与可迁移性**：在 Qwen 骨干上 SinkLoss 让 SEE3 从 0.449 降到 0.352，平均 AbsRel 基本不变（4.10 → 4.12）；换到 Stable Diffusion 1.5 和 FLUX.2 klein，SEE 同样明显下降，说明增益来自训练配方而非 Qwen 本身。
- **效率**：1024² 下 1.9 s / 16.9 GB，比 Lotus-2（8.9 s）和 FE2E（3.9 s）快，但比 InfiniDepth（0.2 s）和不带 sharpener 的 Lotus-2（1.1 s）慢；2048² 下仍能在 32GB 卡上运行（9.6 s / 29.3 GB），PPD、Lotus-2、FE2E 均显存溢出。
- **其他稠密任务**：深度补全用测试时 LoRA（rank-16，挂在 60 个块中的最后 12 个，100 步 Adam）加上高分辨率与分块推理，在 iBims-1 / NYUv2 / KITTI-DC / DDAD 四个基准上 RMSE 全部最低；在 LayeredDepth-Syn 上微调 30K 步得到"透视玻璃深度"，AbsRel 从 13.7 降到 8.2；法线估计在 Sintel 上 MeanErr 28.7 为最好，SinkLoss 改善边缘角度误差（SAEE）但平均误差略升（18.53 → 18.84）；反照率估计 PSNR 20.78、LPIPS 0.195 为最好，SSIM 略低于 IID-in-the-wild。

## 亮点与局限
- 亮点：
  - 训练成本低：单张 32GB GPU、7.4 万张合成图、约一周就把大型图像编辑 DiT 改成 SOTA 深度估计器，个人与小实验室也能复现。
  - SinkLoss 的出发点是"合成 GT 在细薄 / 透明结构上本身是随机的"，用块内置换不变的匹配代替逐像素监督，换骨干后依然有效。
  - iREPA 的对齐目标取自 GT 深度而非 RGB，推理时零额外开销。
  - 同一配方能迁移到深度补全、法线、反照率等任务。
- 局限：
  - 作者自述大骨干无法实时；反射、运动模糊、散焦模糊区域仍然有歧义。
  - 推理不算快，1024² 下比 InfiniDepth 慢约一个数量级，显存也大得多。
  - iREPA 的量化收益在长训练后基本消失（160K 步时部分数据集 AbsRel 甚至略差），"视觉质量更好"主要靠定性图支撑。
  - SinkLoss 对标准指标基本无贡献，法线任务上还使平均误差略升；它的价值依赖 SEE / SAEE 这类边缘指标和定性观察。
  - 法线估计在 NYUv2、iBims-1 的 MeanErr 上并非最好，"各任务 SOTA"的说法要分指标看。

## 延伸思考
- SinkLoss 本质是局部的置换不变监督，能自然推广到任何"GT 在边界处不可靠"的稠密任务，例如抠图 alpha、光流、语义边界，甚至真实传感器数据（LiDAR 投影的边缘错位）。块大小 $$K$$ 与边界宽度的关系、可变大小或重叠块是值得追问的点。
- 用图像编辑模型（而非文生图模型）做初始化的收益到底有多大？骨干迁移消融里 Qwen-Image-Edit 优于 FLUX.2 klein 和 SD1.5，但三者参数量差别很大，难以单独归因到"编辑范式"。
- 测试时 LoRA 做深度补全的思路，可与 CAPA、Marigold-DC 对照，探讨"仿射不变先验 + 稀疏锚点"能否替代原生度量深度模型。
- 作者提到多层 / 不确定性扩展：透视玻璃深度实验已暗示一个模型可输出多层深度，与 LayeredDepth 结合是自然的下一步。
